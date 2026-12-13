# Release status

## Full training set

[Version 1.0.0](https://github.com/zhoujun1zzz/ASTRF/releases/tag/v1.0.0)
provides nine ASTRF-D/P/L inference checkpoints for the full training set.
Their outputs matched the original trained graphs on synthetic CPU inputs.
The supplement reuses the existing full-data neural scores.
The original EDSR and LPAN full-data checkpoint bundles are outside this release.

## Training-fraction supplement

The [supplementary experiments](SUPPLEMENT.md) completed 27 training stages
and 30 evaluations of the 9,000-sample TEST split. The repository includes
[the combined table](../results/training_fraction_all.csv), per-seed results,
training records, data hashes and checkpoint identifiers.
[Version 1.1.0](https://github.com/zhoujun1zzz/ASTRF/releases/tag/v1.1.0)
provides 18 inference checkpoints for ASTRF-L and EDSR at 10%, 25% and 50%.

See [data access](DATA.md), [source provenance](SERVER_EVIDENCE.md),
[baseline coverage](BASELINES.md) and [licenses](LICENSING.md).
