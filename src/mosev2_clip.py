"""Zero-shot person candidate scoring with a frozen CLIP model on CPU."""

import math

MODEL = "ViT-B-32"
WEIGHTS = "openai"
WEIGHTS_REPOSITORY = "timm/vit_base_patch32_clip_224.openai"
WEIGHTS_REVISION = "a6f597a30f7b82c51704746581f9a4e41421e878"
PERSON_PROMPTS = (
    "a photo of a person",
    "a photo of a human being",
    "a photo of a pedestrian",
    "a photo of a partially visible person",
)
OTHER_PROMPTS = (
    "a photo of an animal",
    "a photo of a vehicle",
    "a photo of an object or piece of equipment",
    "a photo of furniture or a household item",
    "a photo of a toy, doll or mannequin",
    "a photo of a statue or sculpture",
)
CATEGORIES = ("person", "non-person")
DEFAULT_PERSON_THRESHOLD = 0.50


class ClipScorer:
    def __init__(self, cache_dir, threads):
        try:
            import open_clip
            import torch
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise ValueError("Install the CPU model dependencies from docs/MOSEV2_PERSON_FILTER.md") from error
        self.torch = torch
        torch.set_num_threads(threads)
        checkpoint = hf_hub_download(
            WEIGHTS_REPOSITORY, "open_clip_model.safetensors", revision=WEIGHTS_REVISION,
            cache_dir=str(cache_dir),
        )
        self.model, _, self.transform = open_clip.create_model_and_transforms(
            MODEL, pretrained=checkpoint, device="cpu", force_quick_gelu=True,
        )
        self.model.eval()
        tokenizer = open_clip.get_tokenizer(MODEL)
        with torch.inference_mode():
            text = self.model.encode_text(tokenizer(PERSON_PROMPTS + OTHER_PROMPTS), normalize=True)
            self.person = torch.nn.functional.normalize(text[:len(PERSON_PROMPTS)].mean(0), dim=0)
            self.others = text[len(PERSON_PROMPTS):]

    def score(self, crops):
        with self.torch.inference_mode():
            images = self.torch.stack([self.transform(crop) for crop in crops])
            features = self.model.encode_image(images, normalize=True)
            person = features @ self.person
            other = (features @ self.others.T).max(dim=1).values
            logit_scale = self.model.logit_scale.exp().clamp(max=100)
            return ((person - other) * logit_scale).sigmoid().tolist()


def summarize(scores, views, threshold, *, person_threshold=DEFAULT_PERSON_THRESHOLD):
    if len(scores) != len(views) or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("CLIP returned invalid per-frame scores")
    if not scores:
        return {
            "predicted_category": None, "confidence": None, "person_score": None,
            "review_reasons": ["no_visible_mask"], "frame_scores": [],
        }
    person_score = sum(scores) / len(scores)
    person = person_score >= person_threshold
    confidence = person_score if person else 1 - person_score
    reasons = []
    if confidence < threshold:
        reasons.append("low_confidence")
    if min(scores) < person_threshold <= max(scores):
        reasons.append("frame_disagreement")
    if len(scores) < 2:
        reasons.append("single_visible_view")
    if max(view.pixels for view in views) < 256:
        reasons.append("small_masks")
    return {
        "predicted_category": "person" if person else "non-person",
        "confidence": confidence, "person_score": person_score, "review_reasons": reasons,
        "frame_scores": scores,
    }
