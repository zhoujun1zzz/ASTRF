# Training-fraction experiments

For ASTRF-D and ASTRF-P at 10%, 25% and 50%, use the [D/P training instructions](TRAINING.md).

Run `supplement.py` from the source checkout after the installation steps in
the [README](../README.md). The experiments ran on an RTX 4090 with
Python 3.12.3, PyTorch 2.12.1+cu130, NumPy 2.4.6 and h5py 3.16.0.
Training and TEST evaluation require Linux and CUDA. The default is four data workers.

| Method | TRAIN fractions | Seeds | What was run |
|---|---|---|---|
| EDSR | 10%, 25%, 50% | 123, 456, 789 | 9 joint training runs and 9 TEST evaluations |
| ASTRF-L | 10%, 25%, 50% | 123, 456, 789 | 9 spatial and 9 temporal stages, then 9 TEST evaluations |
| Ridge-Linear | 10%, 25%, 50%, 100% | 123, 456, 789 | 12 TEST evaluations using archived TRAIN fits |

## Check inputs

The following check runs on CPU without MAT files. It verifies all 12 fitted
priors, nested TRAIN indices and the recorded lower-fraction LPAN subset hashes.

```bash
python supplement.py check
```

Set `ASTRF_ROOT` to a working directory containing `data/mobility/` with
the [three MAT files](DATA.md). Without this variable the runner uses
`outputs/` in the checkout. Each action verifies the required files against
[the original byte counts and hashes](../astrf/configs/manifests/supplement_data.json).

## Train and evaluate

```bash
export ASTRF_ROOT=/path/to/workdir
python -u supplement.py train --workers 4
python -u supplement.py test --workers 4
```

Use `ridge` to evaluate only Ridge-Linear. The `all` action runs training and
testing sequentially. Use a fresh working directory for a new experiment.
Rerunning in the same directory can resume local training checkpoints and
reuse completed evaluations. Only resume runs created by you.

Each seed uses the same ordered TRAIN subset across the three methods at each
fraction (2,000, 5,000 or 10,000 samples). EDSR inherits the full-data
optimizer, CUDA AMP and early stopping settings. ASTRF-L uses the full-data
architecture and hyperparameters with the corresponding subset and Ridge fit.
Spatial training runs for 100 epochs. The temporal stage uses cached anchors,
freezes the spatial parameters and runs for 30 epochs. Checkpoints are selected
by VALIDATION NMSE. TEST is reserved for the frozen models.

Training writes to `$ASTRF_ROOT/runs/supp_v1`. After `TEST_COMPLETE`, see
`$ASTRF_ROOT/results/supp_v1/summary.json` for seed scores, means and sample
standard deviations in dB. Individual JSON files include per-query and group
metrics. The [combined table](../results/training_fraction_all.csv) also
includes previously reported points that this runner does not recompute.

## Evaluate exported weights

Download [ASTRF_supp_weights_v1.zip](https://github.com/zhoujun1zzz/ASTRF/releases/download/v1.1.0/ASTRF_supp_weights_v1.zip)
from [v1.1.0](https://github.com/zhoujun1zzz/ASTRF/releases/tag/v1.1.0).
The archive contains nine EDSR
and nine ASTRF-L inference state dictionaries. Each ASTRF-L file includes
the frozen spatial weights and learned temporal weights. Extract the archive
and pass the directory containing the 18 files. Use a fresh working directory
with the TEST file to keep these results separate from retraining.

```bash
echo "d77f8f7291306c2bc3172e135ceff20d908ee03c290af2799378394b681482e2  ASTRF_supp_weights_v1.zip" | sha256sum -c -
python -m zipfile -e ASTRF_supp_weights_v1.zip ../
python -u supplement.py test --weights-dir ../supp_weights
```

The runner verifies the [export hashes](../astrf/configs/manifests/supplement_weights.json)
before loading. Original training checkpoints also contain training state, so
their hashes differ. The manifest maps each export to the original checkpoint
recorded in [the detailed metrics](../results/supplement/metrics.json).
The full-data v1.0.0 files use their own [inference command](WEIGHTS.md).
