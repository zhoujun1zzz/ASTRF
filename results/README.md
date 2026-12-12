# Reported results

These are archived reported values, not results from rerunning training in this
repository. Raw server evidence and final checkpoint identities are being imported.

- `training_fraction_reported.csv`: D/P/LPAN overall TEST NMSE at four training
  fractions, copied from the archived figure data with paper-facing names.
- `astrf_dp_per_seed_reported.csv`: 24 D/P per-seed overall scores transcribed
  from the verified 2026-10-04 TEST report. Their aggregates are checked against
  the figure CSV within its printed precision.
- `complexity_reported.csv`: the current manuscript's rounded Table II entries.
- `full_data_reported.csv`: the current manuscript's Table I, including all four
  metric categories and available sample standard deviations. Ridge-Linear has
  one deterministic evaluation; a blank standard deviation is not a measured zero.

Cross-seed error bars are sample standard deviations, not confidence intervals.
Hiding an error bar in a figure does not remove the underlying statistic.
No new reduced-data EDSR, ASTRF-L, or Ridge-Linear results are claimed here.
