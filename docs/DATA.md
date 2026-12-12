# Data and metrics

The paper uses the mobility data associated with Xiao et al., *Multi-Scale
Attention Based Channel Estimation for RIS-Aided Massive MIMO Systems*, IEEE
TWC, 2024, DOI: [10.1109/TWC.2023.3329387](https://doi.org/10.1109/TWC.2023.3329387).
Dataset access: [IEEE DataPort DOI 10.21227/pz7h-q132](https://doi.org/10.21227/pz7h-q132).
Use the provider's page for download/access instructions and dataset terms.
The dataset is not redistributed here. The code's MIT license does not grant
rights to redistribute the dataset. The dataset DOI above is separate from
the associated article DOI.

Expected files under a user-selected data root:

```text
mobility/
  OutdoorH_LS_Data6users_60B32pilot.mat
  OutdoorH_LSval_Data6users_60B32pilot.mat
  OutdoorH_LStest_Data6users_60B32pilot.mat
```

| Property | Value |
|---|---|
| TRAIN / VALIDATION / TEST | 20000 / 1800 / 9000 samples |
| Canonical input | `[B,2,32,64,2]` |
| Canonical target | `[B,6,256,64,2]` |
| Pilot block indices | 0, 3 |
| Observed RIS elements | `0,8,16,24,...,248`: columns 0 and 8 of all 16 rows |
| Grid flattening | `index = 16 * row + column` |
| Final channel dimension | real, imaginary |
| Raw MAT channels | grouped real times, then imaginary times |

The MATLAB files store grouped complex channels. The loader converts them to
the canonical tensors above without extra normalization. The task reconstructs
six blocks inside each sample; it does not concatenate different samples into
a trajectory.

Training-data fractions are 0.10/0.25/0.50/1.00. Formal subset manifests must be
reused across methods. Equal seed numbers alone do not prove equal subsets.
Ridge fitting uses only the same TRAIN subset, with regularization selected on
VALIDATION. TEST is reserved for evaluating the frozen configuration.

For each sample, compute squared-error energy divided by target energy over
the selected blocks. Average the linear ratios across samples and convert once
to dB. Report the mean and sample standard deviation (ddof=1) of the three
per-run dB values. Overall, anchors (0,3), interpolation (1,2), and extrapolation
(4,5) are separately aggregated energy ratios; do not average their dB scores.
