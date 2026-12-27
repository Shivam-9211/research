# MOSEv2 person-category preprocessing

The filter produces a candidate category for each annotated instance in the training split. The key is the pair of video ID and object ID. It reads the original RGB frames and indexed PNGs in place and keeps all generated metadata under `results/mosev2_person` by default.

## Windows setup

Run from the repository root with Python 3.10–3.12. The first scoring run needs access to the public CLIP checkpoint. The reviewer and evidence scan can run before model weights are available.

```powershell
py -3.11 -m venv .venv-mosev2
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-mosev2.txt
```

On Windows, the module defaults to `%LOCALAPPDATA%\Research\MOSEv2`. It looks for `archives/meta_train.json` and the training `JPEGImages/<video_id>/` and `Annotations/<video_id>/` directories under `extracted/train`. It also detects the archive's inner `train` directory, which the repository's extractor preserves. For a different extraction layout, put `--dataset-root`, `--train-dir`, `--metadata`, `--images` or `--masks` before the subcommand as needed. Use the training metadata and training directories together.

The metadata lists each video's frames and positive instance IDs. The filter joins frames and indexed PNG masks by stem. Missing files, ambiguous image stems, unsupported mask encodings and mismatched RGB/mask dimensions surface as errors. Correct the input and rerun the same command to resume.

## Run the 100-video pilot

```powershell
& $py -m src.mosev2_person prepare
& $py -m src.mosev2_person classify development
& $py -m src.mosev2_person review development --reviewer "your-name"
& $py -m src.mosev2_person evaluate development
```

`prepare` freezes 80 development videos and 20 holdout videos using seed `20261222`. It scans their indexed masks and chooses up to four visible views per instance. The CLI prints the loopback address for browser review. Use **Uncertain** for triage and **All targets** to audit confident predictions too. Review the highlighted track across views, then save **Person**, **Non-person**, or **Unresolvable** with an optional note. Label living humans, including partially visible people, as person. Use non-person for inanimate depictions such as statues, mannequins and dolls. Use unresolvable when the mask and frames give insufficient evidence. Press Ctrl+C to stop the local review server.

Development metrics describe the reviewed subset. If review concentrates on uncertain objects, include confidently classified examples in the development audit before using those results for model selection. A development variant can use a new run name and confidence cutoff, for example `--run cutoff85 classify development --confidence-threshold 0.85`. Manual labels are shared across development variants.

## Evaluate the independent holdout

```powershell
& $py -m src.mosev2_person review holdout --reviewer "your-name"
& $py -m src.mosev2_person seal-holdout
& $py -m src.mosev2_person classify holdout
& $py -m src.mosev2_person evaluate holdout
& $py -m src.mosev2_person export
```

Decide prompts, thresholds and run name using development results. During holdout review, the tool shows image evidence and each saved human label. CLIP candidates and confidence are hidden. Review every annotated target in the selected holdout videos, including cases that require the unresolvable label. Sealing saves the target labels and reviewer provenance in a separate CSV and prevents further holdout label edits. The first holdout classification locks the selected development run. Use a fresh video-level holdout if the holdout outcomes inform another round of model selection.

The evaluation includes false positives, false negatives, abstentions, unreviewed and unresolvable counts, and the affected target IDs. Accuracy uses resolved targets with predictions. Person recall counts person abstentions as misses. Read the error report before explicitly running `classify full` for the remaining videos. The module requires a completed holdout evaluation for that run before it will process them.

## Scoring and outputs

OpenAI CLIP ViT-B/32 compares masked crops with person prompts and a bank of visual non-person alternatives. Temporal bins favor views with larger visible masks. The filter averages the per-frame person scores and predicts person at 0.50 or above. The predicted category's score becomes its confidence. Review flags cover confidence below 0.80 by default, disagreement across frames, a single visible view, fewer than 256 target pixels in every sampled view, and tracks with no visible evidence. Interpret confidence as a model score. The pilot measures how it relates to error.

| Output | Contents |
| --- | --- |
| `checkpoints.sqlite3` | Source metadata fingerprint and paths, split membership, sampled frame references, scoring and reviewed labels. Completed videos and saved labels survive interruption. |
| `pilot_split.json` | Frozen video IDs and pilot seed. |
| `holdout_targets.csv` | Sealed human labels and reviewer provenance. |
| `baseline/manifest.csv` and `baseline/manifest.json` | Track keys, predicted category, confidence, verification status, separate verified category, review flags and sampled frame filenames. |
| `baseline/evaluation_development.json` and `baseline/evaluation_holdout.json` | Counts, metrics, classification errors and abstentions by target. |
| `weights/` | Locally cached pretrained weights. |

Re-run a command with the same input, output and run name to resume. The active video may be rescanned or scored again after an interruption. Sealing, evaluation and export can run from the checkpoint directory while the source frames are offline. Run `export` after new manual labels to refresh the manifests. For a human-confirmed person subset, select rows with `verification_status=verified` and `verified_category=person`. Exclude `split=holdout` from any subsequent training that uses this holdout for evaluation. This workflow covers the annotated targets in MOSEv2. Some scenes contain additional people outside those tracks.
