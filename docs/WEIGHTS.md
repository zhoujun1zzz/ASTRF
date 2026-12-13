# Formal inference weights

The separate `ASTRF_inference_weights` bundle contains nine compact checkpoints:
ASTRF-D/P/L, each with seeds 123, 456 and 789 at 100% training data. Its
`manifest.json` records their SHA256 values, original checkpoint hashes and
required Ridge hash. The same manifest is in `provenance/inference_weights.json`.
Weights are not embedded in the source Git repository. Download the [full-data bundle from v1.0.0](https://github.com/zhoujun1zzz/ASTRF/releases/tag/v1.0.0).
Reduced-data evaluation uses a [separate bundle and command](SUPPLEMENT.md).

Each exported file contains only the inference state, variant, seed and source
hashes. Optimizer state, RNG state, training history and server paths are excluded.
Loading uses `weights_only=True`, checks the file hash, and requires every model
state key to match. D combines its independently trained spatial checkpoint with
the trained temporal modules; P/L use the spatial and temporal modules retained
in their full checkpoints. The unused spatial branch in the D temporal container
is not deployed.

## Commands

Run from the source repository after installation. Unpack the weight bundle as a
sibling directory named `ASTRF_inference_weights`.

```bash
python -m astrf.inference smoke --weights-dir ../ASTRF_inference_weights --variant ASTRF-L --seed 123
python -m astrf.inference evaluate --weights-dir ../ASTRF_inference_weights --variant ASTRF-D --seed 123 --data-root /path/to/dataset --device cuda
```

Use `--variant ASTRF-P` or `ASTRF-L` for the assisted models. The default Ridge
directory is `assets/ridge`; supply `--ridge-dir` when invoking elsewhere. The
default evaluation split is TEST and the batch size is 32. `--split validation`
is available for validation. The complete selected split is evaluated without
sample truncation. No model selection or training occurs.

The smoke command uses synthetic observations and, for P/L, the formal fitted
Ridge prior. It checks loading and finite outputs; its output is not a paper
accuracy result. Evaluation requires the original dataset described in DATA.md.

## Validation boundary

All 12 source checkpoint files matched their pre-existing frozen hashes. For
all nine model/seed combinations, compact and original models produced bitwise
identical CPU outputs on the same synthetic observations. Export/reload preserved
those outputs exactly. P/L comparisons used the formal TRAIN-fitted Ridge prior.
Full-dataset NMSE and CUDA equivalence have not been re-evaluated in this checkout.
The evaluation adapter has been checked with synthetic data against the retained
metric implementation, not against a freshly loaded full dataset.
