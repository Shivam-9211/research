
"""ImageNet ResNet-18 appearance embeddings."""

import cv2
import numpy as np


def unit_vector(vector: np.ndarray) -> np.ndarray | None:
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        return None
    return vector / norm


class Features:
    def __init__(self, device: str):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval().to(device)
        self.transform = weights.transforms()
        self.torch = torch
        self.device = device

    def __call__(self, region: np.ndarray) -> np.ndarray | None:
        if not region.size:
            return None
        rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1)
        with self.torch.inference_mode():
            batch = self.transform(tensor).unsqueeze(0).to(self.device)
            vector = self.model(batch)[0].cpu().numpy()
        return unit_vector(vector)
