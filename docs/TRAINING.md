# Training ASTRF

Run from the repository root after [installation](../README.md). Use the three
[mobility files](DATA.md) under the same data root. The examples use Bash and
CUDA. Each invocation trains or evaluates one seed.

| Model | Supported percentages | Entry point |
|---|---|---|
| ASTRF-D, ASTRF-P | 10, 25, 50, 100 | `python -m astrf.training` |
| ASTRF-L | 100 | `python -m astrf.training` |
| ASTRF-L | 10, 25, 50 | [supplement.py](SUPPLEMENT.md) |

## Reproduce a point in Fig. 3

Inspect the plan without opening a dataset or writing a run.

```bash
python -m astrf.training plan --variant ASTRF-P --fraction 10 --seed 123
```

For this example the plan selects 2,000 TRAIN samples, keeps the full
validation split, and writes to `runs/reproduction/ASTRF-P_f010_seed123`.
Set the data path and run all steps in order.

```bash
DATA=/path/to/dataset
python -m astrf.training spatial --variant ASTRF-P --fraction 10 --seed 123 --data-root "$DATA" --device cuda
python -m astrf.training cache --variant ASTRF-P --fraction 10 --seed 123 --data-root "$DATA" --device cuda
python -m astrf.training temporal --variant ASTRF-P --fraction 10 --seed 123 --data-root "$DATA" --device cuda
python -m astrf.export --run-root runs/reproduction/ASTRF-P_f010_seed123 --variant ASTRF-P --seed 123 --output weights/ASTRF-P_f010_seed123
python -m astrf.inference evaluate --weights-dir weights/ASTRF-P_f010_seed123 --variant ASTRF-P --seed 123 --data-root "$DATA" --device cuda
```

Repeat for `ASTRF-D` and `ASTRF-P`, percentages `10`, `25`, `50` and `100`,
and seeds `123`, `456` and `789`. Use the run path printed by `plan` in the
export command. Reduced runs use `_f010`, `_f025` or `_f050`. At 100% (the
default) the name is e.g. `ASTRF-D_seed123`. Choose a fresh `--output-root`
for a second training run and a new export directory. The three stages must
use the same variant, fraction, seed and output root.

For each point, average the three TEST NMSE values in dB and compute their
sample standard deviation. Compare with the [per-seed results](../results/astrf_dp_per_seed_reported.csv).
The 10–50% D/P entries provide retraining commands and reference scores.
The two existing weight bundles do not contain those D/P checkpoints.

## Data and optimization

The reduced D/P runs use the same optimizer and model configuration as their
full-data counterparts. For each seed, `assets/subsets/` defines nested,
ordered TRAIN subsets of 2,000, 5,000 and 10,000 samples. The
[subset checksums](../astrf/configs/manifests/dp_subsets.json) bind the
index order to the corresponding TRAIN-fitted Ridge matrix.
ASTRF-D predicts anchors directly. Its cache metadata records the same
Ridge asset for consistency, but the direct network never uses its predictions.

1. Train the spatial model for 100 epochs. Use batches of 32 for training
   and 64 for validation. Select the checkpoint by validation anchor NMSE.
2. Cache its anchors for the selected TRAIN samples and all 1,800 validation
   samples. Full-data caches require about 5.7 GB before compression.
3. Freeze the spatial parameters. Train the temporal model for 30 epochs
   with batches of 16 for training and 32 for validation. Select by overall
   validation NMSE. The loader verifies the cache order and file hashes.
4. Export the two stages together and evaluate once on all 9,000 TEST samples.

The full-data recipes preserve the recorded ordering before shuffling.
ASTRF-L seed 456 uses the same full-data order as seed 123. ASTRF-D seeds
456 and 789 use the dataset order. All full-data runs use every TRAIN sample.
The data loader defaults to zero workers. Set `--workers 8` to match the
training runs. Hardware and library versions may affect retraining results.
