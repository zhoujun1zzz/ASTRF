# Reported results

Use [training_fraction_all.csv](training_fraction_all.csv) for the six-method comparison.
Each row identifies its source relative to this directory. EDSR and ASTRF-L at
100% retain the precision of the manuscript tables. D/P and LPAN retain the
original figure data. The files below preserve the original reporting scope.

- `training_fraction_reported.csv`: D/P/LPAN overall TEST NMSE at four training
  fractions, copied from the archived figure data with paper-facing names.
- `astrf_dp_per_seed_reported.csv`: 24 D/P per-seed overall scores transcribed
  from the verified 2026-10-04 TEST report. Their aggregates are checked against
  the figure CSV within its printed precision.
- `complexity_reported.csv`: the current manuscript's rounded Table II entries.
- `full_data_reported.csv`: the current manuscript's Table I, including all four
  metric categories and available sample standard deviations. Ridge-Linear has
  one deterministic evaluation; a blank standard deviation is not a measured zero.

Fig. 3 plots the five neural methods. The CSV also includes Ridge-Linear and
the sample standard deviations across seeds. See [D/P training](../docs/TRAINING.md)
for the four training percentages.

## Supplementary TEST runs

- [Per-seed scores](supplement/per_seed.csv) cover overall, anchors, interpolation and extrapolation in dB.
- [Detailed metrics](supplement/metrics.json) retain linear ratios, per-query results, sample counts, original checkpoint or prior hashes and TRAIN index hashes.
- [Training stages](supplement/training.csv) list best VALIDATION epochs for 9 EDSR runs and 18 ASTRF-L stages.

The 100% Ridge-Linear row in the combined table uses three permutations of the
same complete training set. Its sample SD is effectively zero. The historical
Table I file preserves the original single fit. See [the experiment protocol](../docs/SUPPLEMENT.md).
