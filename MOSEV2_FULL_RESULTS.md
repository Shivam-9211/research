# MOSEv2 calibrated full-training classification

The run used OpenAI CLIP ViT-B/32 on CPU with the frozen person cutoff of 0.51 and review confidence cutoff of 0.85. The complete prediction archive includes both completed pilot splits for provenance.

| Scope | Videos | Targets | Person candidates | Non-person candidates | Uncertain predictions | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Newly processed videos | 3,566 | 7,415 | 1,836 | 5,579 | 3,971 | 0 |
| Training-scope export | 3,646 | 7,594 | 1,864 | 5,730 | 4,067 | 0 |
| All predictions, including evaluation holdout | 3,666 | 7,631 | 1,873 | 5,758 | 4,091 | 0 |

Uncertain predictions are included in the candidate counts. Abstentions have no category.

Classification started at 2026-12-30T11:11:51.750104+00:00 and completed at 2026-12-30T15:24:04.201064+00:00. Wall time was 4.20 hours including interruptions. Recorded attempts with an exit measured 4.02 hours. The log recorded 0 failed classification attempts, 1 interruptions and 0 worker errors. All expected targets were present at final verification.

The unlabeled review queue contains 3,971 targets across 2,336 videos (53.6% of newly processed targets). The confident audit contains 120 targets across 115 videos using seed 20261230. The combined workload is 4,091 targets. Counts measure queued objects. Review time and final classification quality require human review.

- Confident person audit targets: 60
- Confident non-person audit targets: 60

The training-scope manifests exclude all 20 holdout videos. Their verification statuses describe saved human labels and model review triage. Training remains a separate research stage.

Local artifacts under results/mosev2_person follow the [full-run operating guide](docs/MOSEV2_PERSON_FILTER.md#process-the-remaining-training-videos).

| Artifact | SHA-256 |
| --- | --- |
| calibrated/manifest.csv | 7eaff9eaba072a01ef3812408a4304b8c6d7745a06d6b98186056c9650f9cbd5 |
| calibrated/manifest.json | 7a6e296cbe2b10740ff55fa05ba33b28ae75ca1ea8353398d56f5569f6998edf |
| full_processing/training_scope_manifest.csv | e6c59b2ba52919194ace4b5413dcdb402404fda83123dab1d14a180d451d1e76 |
| full_processing/training_scope_manifest.json | f2d681d3fbc08ec4437f7eae1ec547e5c402498c5ff1528e6453d18ac835eef1 |
| full_processing/holdout_exclusions.csv | b0d2045e383206f4f0a89e186cc518fc394fa9072569964f474532fde7a43368 |
| full_processing/review_queue.csv | a26f543887812d3afd9f46be8230e0acd07fae6f204435e50138b5f351f9db8f |
| full_processing/confident_audit.csv | 478cddf2c6cce038c1c71b95abd6c41a7e4ebf221ca1caff65ca0b7c05526933 |
