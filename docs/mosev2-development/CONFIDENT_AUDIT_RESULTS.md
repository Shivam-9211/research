# Finalized MOSEv2 confident audit

The blind audit was finalized on 30 December 2026 at 16:45:35 UTC. All 120 human labels and their provenance were matched back to the original sample and the full-run checkpoint. The audited sample contains 60 predicted people and 60 predicted non-people across 115 videos. The sealed evaluation was recomputed in memory and matched both existing exports. The frozen cutoffs remain 0.51 for classification and 0.85 for review confidence.

| Measure | Observed sample | Estimate for the confident population |
| --- | ---: | ---: |
| Targets | 120 | 3,444 |
| Resolved | 119 | 3,435.35 |
| Unresolvable | 1 | 8.65 |
| True positives | 57 | 465.05 |
| True negatives | 60 | 2,953.00 |
| False positives | 2 | 17.30 |
| False negatives | 0 | 0.00 |
| Agreement among resolved targets | 98.32% | 99.50% |
| Person precision among resolved targets | 96.61% | 96.41% |
| Person recall among resolved targets | 100.00% | 100.00% |
| Person F1 among resolved targets | 98.28% | 98.17% |

Weighted counts are estimates, which is why they can be fractional. Both false positives and the unresolvable label were in the predicted-person band from 0.85 to 0.90. That band contributed 17 correct decisions among 19 resolved targets, or 89.47% observed agreement. Its 173 population targets give each audited target a weight of 8.65.

## Review of the three cases

All four saved frames were inspected for each case. These are visual explanations of plausible contributors. The model was frozen throughout, and the case analysis did not change any human labels.

| Audit item and target | Final label | Model evidence | What the saved views show |
| --- | --- | --- | --- |
| 83 · `8qitn7a7/1` | Non-person | Mean 0.884, range 0.835–0.919. Masks contain 2,280–2,739 pixels. | A small yellow marble-like piece moves through a wooden maze. The wide views establish the toy-track context. The isolated crop shows a bright round surface with soft detail and reflections. Removing surrounding scale and object cues is a plausible contributor. |
| 109 · `pf8lvoop/2` | Non-person | Mean 0.857, range 0.771–0.904. Masks contain 1,750–8,854 pixels. | A translucent, reflective marble moves through a toy track. Its mask shrinks as the marble moves away. The masked views preserve reflections and rounded shape, while the wider frame makes the target's relationship to the toy track clear. |
| 101 · `f45d3823/4` | Unresolvable | Mean 0.890, range 0.783–0.942. Masks contain 840–1,288 pixels. | The highlighted region is distant and blurred, near the waterline of a small sailboat. The views give insufficient detail to separate a person from adjacent boat structure or equipment. The sealed Unresolvable label is retained and excluded from the confusion counts. |

All twelve frame scores exceed the 0.51 person cutoff, so frame disagreement at that cutoff did not flag the cases. All three means exceed the 0.85 review cutoff. The saved views also miss the existing tiny-mask and single-view flags. Two examples suggest a recurring failure mode for isolated reflective spheres. A controlled crop or prompt comparison would be needed to attribute the errors to a specific visual factor.

## Interpretation and evidence

- The weighted estimate applies to the 3,444 confident, unflagged targets in the remaining-video group. The 3,971 uncertain predictions are outside its sampling frame.
- The audit sampled 20 objects per predicted-category and confidence stratum. The 98.32% observed result is an unweighted sample statistic. The 99.50% estimate uses published stratum population weights, with unresolved labels excluded from its agreement denominator. Counting the unresolved weight as entirely incorrect or correct yields bounds of 99.25% to 99.50% across the confident population. These are sensitivity bounds for that unresolved label.
- Zero observed false negatives is a result from this sample. Small stratum sizes, repeated videos, and unmeasured inter-reviewer agreement limit statistical precision and generalization. Case analysis supports targeted review but cannot establish incidence or causality.
- The first 100 uncertain targets are a ranked, category-balanced triage batch. Agreement summaries from this audit remain separate from those labels. [Uncertainty review protocol](../MOSEV2_QUALITY_REVIEW.md#open-the-blind-uncertainty-batch)

The local snapshot under `results/mosev2_person/quality_review/finalized_confident_snapshot` preserves the logical SQLite database, exact exports, frozen sample, input verification receipt, and a SHA-256 provenance file. The evaluation SHA-256 is `90b7ce973e9bdd6091934b6f9fed1dba4d8f046e5ae4d3194514d4e1d9d2fd49`. The label-and-prediction CSV SHA-256 is `eeef8062d5c479c950b5a699e3a56203e25559b8f7716cb930590844e11c8195`. The case sheets remain local under `results/mosev2_person/quality_review/confident_case_views`. [Full-run provenance](../../MOSEV2_FULL_RESULTS.md)
