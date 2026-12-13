# Training and evaluation

Run these commands from the repository root after `pip install -e ".[dev]"`.
Supply your dataset root (see DATA.md). No datasets are downloaded automatically.
The supported ASTRF training recipes cover full-data D/P/L and seeds 123/456/789.
They preserve each archived config, batch sizes and spatial training index order.
For the 10/25/50% ASTRF-L and EDSR runs, use the [supplementary runner](SUPPLEMENT.md).

## ASTRF stages

Inspect the recipe without opening a dataset or creating a run:

```bash
python -m astrf.training plan --variant ASTRF-L --seed 123
```

Run the stages in order, with a fresh output root:

```bash
python -m astrf.training spatial --variant ASTRF-L --seed 123 --data-root /path/to/dataset --output-root runs/reproduction --device cuda
python -m astrf.training cache --variant ASTRF-L --seed 123 --data-root /path/to/dataset --output-root runs/reproduction --device cuda
python -m astrf.training temporal --variant ASTRF-L --seed 123 --data-root /path/to/dataset --output-root runs/reproduction --device cuda
python -m astrf.export --run-root runs/reproduction/ASTRF-L_seed123 --variant ASTRF-L --seed 123 --output weights/L_seed123
python -m astrf.inference evaluate --weights-dir weights/L_seed123 --variant ASTRF-L --seed 123 --data-root /path/to/dataset --device cuda
```

Substitute D/P and the seed consistently to run other cases. Training selects
checkpoints using VALIDATION only; the last command evaluates the full TEST split.
`--workers` defaults to 0 for portability; historical server runs used 8.
Existing runs/caches are rejected; resume support is not exposed in this wrapper.

Spatial training uses batch 32 / validation batch 64, 100 epochs and cosine
scheduling. Temporal training uses batch 16 / validation batch 32, 30 epochs and
fixed learning rate. Temporal optimization reads cached q0/q3 spatial anchors and
freezes spatial parameters. TRAIN plus VALIDATION anchor caches require about
5.7 GB uncompressed, in addition to the dataset and checkpoints.

L seed456 historically used seed123's full-data index order. The recipe retains
that detail. D seed456/789 spatial runs had no subset manifest and retain dataset
order before DataLoader shuffling. A shared full-data Ridge fit covers all TRAIN
samples; D's spatial network does not consume its predictions, but the historical
cache/temporal infrastructure records the Ridge asset as a dependency.

## Verification boundary

Configs and batch sizes come from actual run records, and all baseline subset
orders are checked against recorded index hashes. Model forward/backward and
cache consumption are tested with synthetic tensors. The export command was
also exercised using an original trained D checkpoint pair. The complete
dataset-to-cache-to-training pipeline has not been rerun here. CUDA/library
differences and regenerated cache ordering may prevent bitwise reproduction of
historic optimization trajectories; use frozen weights for reported inference.

The archived `prist_ris.cli` contains historical orchestration helpers referring
to the former project layout. The supported public commands are the `astrf.*`
entry points documented here, not those old orchestration helpers.
