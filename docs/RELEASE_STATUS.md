# Release status — 2026-12-07

This is a candidate ASTRF code release with separately prepared formal weights.
Full-dataset reproduction has not been rerun in this checkout.

| Component | Status |
|---|---|
| D/P frozen core | Exact 18-file snapshot retained under reference/frozen_dp |
| Active D/P/L core | L-capable source retained; D/P strict state loading and bitwise CPU forward equivalence tested |
| Architecture presets | All nine full-data D/P/L model states loaded and compared with original trained graphs |
| EDSR | Architecture available; actual AMP and early-stopping settings retrieved |
| LPAN | Pinned model, objective and required imports included with upstream MIT notice |
| Training evidence | 81 unique collected configs, three subset manifests and D/P/L freeze manifests imported |
| Ridge assets | Fitted priors included by SHA256 under assets/ridge |
| Neural checkpoints | 12 original files verified; nine compact full-data checkpoints available separately |
| Portable evaluation | Implemented; checkpoint smoke and synthetic evaluator tests passed; full dataset run pending |
| Portable training | Nine full-data D/P/L recipes; spatial/cache/temporal/export entry points implemented; full pipeline rerun pending |
| Baseline entry points | Archived EDSR 100% and LPAN 10/25/50% recipes; Ridge-Linear evaluation; local baseline weights not bundled; original-author LPAN full-data settings excluded from release scope |
| Repository license | ASTRF code/documentation: MIT; existing LPAN MIT notice retained |
| Dataset access | DOI 10.21227/pz7h-q132; data supplied by the external provider |
| Published results | Archived reported values; no new trained-model evaluation performed |
| New fraction experiments | Not started |
| Remote GitHub repository | Not created or published |

Validation: 22 tests passed on CPU, including frozen D/P equivalence with nonzero temporal corrections, model contracts, reported aggregation and imported file hashes. This does not establish full-dataset reproduction or GPU equivalence.

See [server evidence](SERVER_EVIDENCE.md) for provenance and limitations.

[Formal weights and evaluation commands](WEIGHTS.md). All nine trained model/seed pairs also passed original-vs-compact and export/reload comparisons.

Package build verified with 9 ASTRF training recipes, 12 baseline recipes and LPAN license. Plan commands and trained-checkpoint export were exercised. No full training jobs were launched.

Original-author LPAN full-data settings are not a release requirement. Baseline archival weights and new full-dataset checks are follow-up work; they must not be described as completed.
