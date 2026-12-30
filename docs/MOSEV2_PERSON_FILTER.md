# MOSEv2 person-category preprocessing

The filter produces a candidate category for each annotated instance in the training split. The key is the pair of video ID and object ID. It reads the original RGB frames and indexed PNGs in place and keeps all generated metadata under `results/mosev2_person` by default.

## Windows setup

Run from the repository root with Python 3.10–3.12. The first scoring run needs access to the public CLIP checkpoint. The reviewer and evidence scan can run before model weights are available.

```powershell
py -3.10 -m venv .venv-mosev2
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-mosev2.txt
& $py -m pip check
```

Use the PyTorch index for the CPU wheels and the normal Python package index for their dependencies. This avoids a dependency build failure observed with the standalone PyTorch index on Windows.

On Windows, the module defaults to `%LOCALAPPDATA%\Research\MOSEv2`. It looks for `archives/meta_train.json` and the training `JPEGImages/<video_id>/` and `Annotations/<video_id>/` directories under `extracted/train`. It also detects the archive's inner `train` directory, which the repository's extractor preserves. For a different extraction layout, put `--dataset-root`, `--train-dir`, `--metadata`, `--images` or `--masks` before the subcommand as needed. Use the training metadata and training directories together.

The metadata lists each video's frames and positive instance IDs. The filter joins frames and indexed PNG masks by stem. Missing files, ambiguous image stems, unsupported mask encodings and mismatched RGB/mask dimensions surface as errors. Correct the input and rerun the same command to resume.

## Verify the Windows files before the development run

Run these checks from the repository root. SHA-256 reads the four downloaded archives and the training metadata in full. The extraction markers distinguish a completed extraction by this repository's extractor from a manually extracted or incomplete directory. These commands only read the dataset.

```powershell
$dataset = Join-Path $env:LOCALAPPDATA 'Research\MOSEv2'
$archives = Join-Path $dataset 'archives'
$release = Get-Content -LiteralPath '.\scripts\dataset\dataset_manifest.json' -Raw -ErrorAction Stop |
    ConvertFrom-Json -ErrorAction Stop

foreach ($entry in $release.files | Where-Object { $_.kind -eq 'archive' -or $_.name -eq 'meta_train.json' }) {
    $file = Get-Item -LiteralPath (Join-Path $archives $entry.name) -ErrorAction Stop
    if ($file.PSIsContainer -or $file.Length -ne $entry.size) {
        throw "Unexpected size or file type for $($entry.name)"
    }
    $hash = Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256 -ErrorAction Stop
    if ($hash.Hash -ine $entry.sha256) {
        throw "SHA-256 mismatch for $($entry.name)"
    }
    Write-Output "Verified $($entry.name)"
}

foreach ($split in 'train', 'valid') {
    $folder = Join-Path $dataset "extracted\$split"
    $marker = Join-Path $folder '.mosev2-revision'
    if (Test-Path -LiteralPath "$folder.extracting" -PathType Container) {
        Write-Output "$split has an extraction staging directory"
    }
    if (Test-Path -LiteralPath $marker -PathType Leaf) {
        $revision = (Get-Content -LiteralPath $marker -Raw -ErrorAction Stop).Trim()
        if ($revision -ne $release.revision) {
            throw "Unexpected extraction revision for $split"
        }
        Write-Output "$split extraction marker matches the pinned revision"
    } elseif (Test-Path -LiteralPath $folder -PathType Container) {
        Write-Output "$split exists without a repository extraction marker. Check the layout."
    } else {
        Write-Output "$split extraction directory is missing"
    }
}
```

## Prepare 100 videos and score the development split

```powershell
& $py -m src.mosev2_person prepare
if ($LASTEXITCODE -ne 0) { throw 'Pilot preparation stopped. Inspect the error above.' }
& $py -m src.mosev2_person classify development
if ($LASTEXITCODE -ne 0) { throw 'Development scoring stopped. Inspect the error above.' }
```

Preparation checks the indexed PNGs and their paired RGB paths for the fixed pilot. Development scoring opens the sampled RGB frames and checks their dimensions against the masks. If a run is interrupted, rerun the same command with the original settings. Repeating completed preparation reports `100 checkpointed, 0 newly scanned`. Repeating completed development scoring reports `80/80 videos already scored`. The synthetic checkpoint recovery test covers interruption before a video commits. After installing `pytest==8.3.5` in the CPU environment, run `& $py -m pytest -q tests/test_mosev2_person.py`.

Before manual review, check that the manifests contain the same development-only targets and collect the candidate counts. The following uses the default output directory and run name.

```powershell
$output = '.\results\mosev2_person'
$plan = Get-Content -LiteralPath "$output\pilot_split.json" -Encoding UTF8 -Raw | ConvertFrom-Json
$manifest = Get-Content -LiteralPath "$output\baseline\manifest.json" -Encoding UTF8 -Raw | ConvertFrom-Json
$rows = @($manifest.objects)
$csv = @(Import-Csv -LiteralPath "$output\baseline\manifest.csv" -Encoding UTF8)
if ($plan.development.Count -ne 80 -or $plan.holdout.Count -ne 20 -or
    @($plan.development + $plan.holdout | Sort-Object -Unique).Count -ne 100) {
    throw 'The pilot split has unexpected membership'
}
if ($rows.Count -eq 0 -or $rows.Count -ne $csv.Count) {
    throw 'Manifest counts are empty or different'
}
for ($i = 0; $i -lt $rows.Count; $i++) {
    $row = $rows[$i]
    if ($row.split -ne 'development' -or $row.video_id -notin $plan.development -or
        $row.video_id -cne $csv[$i].video_id -or [string]$row.object_id -ne $csv[$i].object_id -or
        [string]$row.predicted_category -cne [string]$csv[$i].predicted_category -or
        $row.verification_status -cne $csv[$i].verification_status) {
        throw "Unexpected manifest row $i"
    }
    if ($null -eq $row.confidence) {
        if ($csv[$i].confidence) { throw "Unexpected CSV confidence at row $i" }
    } else {
        $parsed = [double]::Parse($csv[$i].confidence, [Globalization.CultureInfo]::InvariantCulture)
        if ([math]::Abs($parsed - [double]$row.confidence) -gt 1e-12) {
            throw "Confidence mismatch at row $i"
        }
    }
}
[pscustomobject]@{
    Person = @($rows | Where-Object { $_.predicted_category -eq 'person' }).Count
    NonPerson = @($rows | Where-Object { $_.predicted_category -eq 'non-person' }).Count
    UncertainPredictions = @($rows | Where-Object { $_.predicted_category -and $_.review_reasons.Count -gt 0 }).Count
    Abstained = @($rows | Where-Object { $null -eq $_.predicted_category }).Count
}
```

Uncertain predictions overlap the two candidate categories. Abstentions have no predicted category. Use the development reviewer for human verification. CLIP classification errors can be measured once development labels are saved.

## Review the development samples

```powershell
& $py -m src.mosev2_person review development --reviewer "your-name"
& $py -m src.mosev2_person evaluate development
```

`prepare` freezes 80 development videos and 20 holdout videos using seed `20261222`. It scans their indexed masks and chooses up to four visible views per instance. The CLI prints the loopback address for browser review. Use **Uncertain** for triage and **All targets** to audit confident predictions too. Review the highlighted track across views, then save **Person**, **Non-person**, or **Unresolvable** with an optional note. Label living humans, including partially visible people, as person. Use non-person for inanimate depictions such as statues, mannequins and dolls. Use unresolvable when the mask and frames give insufficient evidence. Press Ctrl+C to stop the local review server.

Development metrics describe the reviewed subset. If review concentrates on uncertain objects, include confidently classified examples in the development audit before using those results for model selection. Manual labels are shared across development variants.

## Register the calibrated development run

Run from the repository root after the baseline development checkpoints are complete.

```powershell
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m src.mosev2_person --run calibrated classify development --reuse-scores-from baseline --person-threshold 0.51 --confidence-threshold 0.85
if ($LASTEXITCODE -ne 0) { throw 'Calibrated development classification stopped' }
& $py -m src.mosev2_person --run calibrated evaluate development
```

The first command stores new per-target decisions from the baseline frame scores and checkpointed views. It uses the existing development scores only, with zero CLIP loads. The verified counts are 17 true positives, 146 true negatives, nine false positives, three false negatives, and 96 targets with review flags. The evaluator also records 175 resolved and four unresolvable labels.

The configuration and source run are saved as part of the new run. After an interruption, `& $py -m src.mosev2_person --run calibrated classify development` restores those settings and resumes pending videos. New runs default to a 0.50 person cutoff and 0.80 review cutoff. Existing baseline checkpoints without a person cutoff use 0.50. To change a saved configuration, create a separate run.

## Blind holdout review and sealing

Use the calibrated run for the future independent evaluation. Start blind holdout review from the repository root when ready to collect human labels.

```powershell
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m src.mosev2_person --run calibrated review holdout --reviewer "your-stable-reviewer-id" --port 8765
```

Open the printed loopback address and review all 37 annotated targets in the 20 holdout videos. The holdout page shows image evidence and saved human labels. CLIP categories and scores are hidden. Save **Person**, **Non-person**, or **Unresolvable** for every target. Once review is complete, stop the server with Ctrl+C and seal the labels.

```powershell
& $py -m src.mosev2_person seal-holdout
```

Sealing requires a human label for each target and at least one resolved label. It writes `results/mosev2_person/holdout_targets.csv` with label provenance and freezes the holdout labels.

## Calibrated holdout evaluation after authorization

After blind labeling, sealing and authorization to score the holdout, run the following in the same PowerShell session. Classification uses the stored 0.51 and 0.85 cutoffs, and computes fresh scores from the holdout frames. The first holdout scoring invocation locks the selected run.

```powershell
& $py -m src.mosev2_person --run calibrated classify holdout
if ($LASTEXITCODE -ne 0) { throw 'Calibrated holdout classification stopped' }
& $py -m src.mosev2_person --run calibrated evaluate holdout
```

The report is `results/mosev2_person/calibrated/evaluation_holdout.json`. It includes false positives, false negatives, abstentions, label coverage and affected target IDs. Accuracy uses resolved targets with predictions. Person recall counts person abstentions as misses. Use a fresh video-level holdout if these results inform another round of model selection.

## Process the remaining training videos

The frozen holdout passed the independent evaluation. Its sealed labels, evaluation, configuration and pre-full-run manifests are preserved with hashes in `results/mosev2_person/holdout_snapshot`. Use the calibrated run for the 3,566 videos outside the pilot. The worker checks that the live seal, evaluation, split and configuration still match the verified snapshot.

```powershell
& .\scripts\dataset\start_mosev2_full.ps1
& .\.venv-mosev2\Scripts\python.exe -m src.mosev2_full_report --status
```

The Windows task `Research-MOSEv2-Calibrated-Full` uses the existing CPU environment and cached weights. It runs one instance, retries on a five-minute trigger and starts at user sign-in. The checkpoint commits each video's predictions together and skips completed videos on restart. If an active video is interrupted, the worker resumes from the last committed step after the machine is available. The local progress log, event journal and completion marker are under `results/mosev2_person/full_processing`. The task disables itself after the results are verified and any enabled report publication succeeds.

Watch `worker.log` for processing errors. `events.jsonl` records classification starts, exits, elapsed time, and unclean interruptions where a start has no matching exit. The summary distinguishes wall time from the total measured time of attempts that reached an exit. Final exports require complete coverage of the pinned training metadata and matching CSV, JSON and checkpoint records. An optional publication base commit allows the worker to commit only the verified aggregate Markdown report once the GitHub branch and local checkout match the expected publication state.

### Manifests and human review

| Local path under `results/mosev2_person` | Purpose |
| --- | --- |
| `calibrated/manifest.csv` and `calibrated/manifest.json` | Complete research manifests, including the two pilot splits for provenance |
| `full_processing/training_scope_manifest.csv` and `full_processing/training_scope_manifest.json` | Candidate manifests for future training selection, with all 20 holdout videos excluded |
| `full_processing/holdout_exclusions.csv` | Frozen video IDs excluded from future training |
| `full_processing/review_queue.csv` | Unlabeled flagged predictions and abstentions from the remaining videos |
| `full_processing/confident_audit.csv` | Reproducible confident sample from both candidate categories |
| `full_processing/summary.json` and `full_processing/MOSEV2_FULL_RESULTS.md` | Verified counts, execution time, workload and artifact digests |

Use the training-scope manifests for any future selection. To select human-confirmed people, require `verification_status=verified` and `verified_category=person`. The full-run classifier writes predictions and review reasons. Human verification comes from the manual review table.

The dedicated [confident audit](MOSEV2_QUALITY_REVIEW.md) preserves the frozen sample and reveals model outputs after human finalization. Its [verified results](mosev2-development/CONFIDENT_AUDIT_RESULTS.md) are now available. For the first 100 prioritized uncertain objects, use the [blind uncertainty batch](MOSEV2_QUALITY_REVIEW.md#open-the-blind-uncertainty-batch). The remaining uncertain objects stay in the ranked review plan.

```powershell
$py = ".\.venv-mosev2\Scripts\python.exe"
& $py -m src.mosev2_person --run calibrated review full --reviewer "your-stable-reviewer-id" --port 8765
```

The confident audit uses seed `20261230` and samples up to 60 unflagged, unlabeled targets per candidate category. It draws up to 20 per category in each confidence band from 0.85 to 0.90, 0.90 to 0.95, and 0.95 to 1.00, then fills vacancies from that category's remaining eligible objects. The output records stratum population and sample sizes. This design covers confidence ranges and both categories. Weight each stratum by its population for a combined estimate, and account for multiple targets from the same video.

## Scoring and outputs

OpenAI CLIP ViT-B/32 compares masked crops with person prompts and a bank of visual non-person alternatives. Temporal bins favor views with larger visible masks. The filter predicts person when the mean per-frame person score reaches `--person-threshold`. Predicted-class confidence equals that mean for a person candidate and one minus that mean for a non-person candidate. Review flags cover confidence below `--confidence-threshold`, frame scores that disagree at the active person cutoff, a single visible view, fewer than 256 target pixels in every sampled view, and tracks with no visible evidence. Interpret confidence as a model score.

| Output | Contents |
| --- | --- |
| `checkpoints.sqlite3` | Source metadata fingerprint and paths, split membership, sampled frame references, scoring and reviewed labels. Completed videos and saved labels survive interruption. |
| `pilot_split.json` | Frozen video IDs and pilot seed. |
| `holdout_targets.csv` | Sealed human labels and reviewer provenance. |
| `<run>/manifest.csv` and `<run>/manifest.json` | Track keys, predicted category, confidence, verification status, separate verified category, review flags and sampled frame filenames. |
| `<run>/evaluation_development.json` and `<run>/evaluation_holdout.json` | Counts, metrics, classification errors and abstentions by target. |
| `weights/` | Locally cached pretrained weights. |

Re-run a command with the same input, output and run name to resume. The active video may be rescanned or scored again after an interruption. Sealing, evaluation and export can run from the checkpoint directory while the source frames are offline. Run `export` after new manual labels to refresh the manifests. For a human-confirmed person subset, select rows with `verification_status=verified` and `verified_category=person`. Exclude `split=holdout` from any subsequent training that uses this holdout for evaluation. This workflow covers the annotated targets in MOSEv2. Some scenes contain additional people outside those tracks.
