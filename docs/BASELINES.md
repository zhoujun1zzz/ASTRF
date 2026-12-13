# Baseline reproduction status

| Method | Included | Still missing for paper-result reproduction |
|---|---|---|
| EDSR | Task-adapted model, exact loss/optimizer loop, 100% recipes for three seeds, train/evaluate entry point | 100% checkpoint unavailable here. See [reduced-data runs](SUPPLEMENT.md) for 10/25/50% |
| LPAN | Archived project adaptation, pinned model/objective, retained MIT notice, local 10/25/50% recipes for three seeds | Local archived weights are not bundled; original-author full-data recipe is outside this release's scope |
| Ridge-Linear | TRAIN-fitted priors, linear time interpolation and extrapolation, evaluation entry point | [All four TEST fractions evaluated](SUPPLEMENT.md) |

The baseline computation/training functions in `astrf/baseline_core.py` are
extracted unchanged from the collected runner. `provenance/baseline_source.json`
identifies the source and extracted functions. The public wrapper replaces the
server-specific queue and GPU-wait orchestration. It verifies subset order and
pinned LPAN source hashes, and rejects existing output directories.

The LPAN original authors' full-data training recipe is unavailable to this
project; the available external reference is the paper. This repository does
not claim to provide that original-author recipe. The pinned source and
10/25/50% settings describe the project's archived LPAN adaptation and local
runs, not a verified original-author release. Missing original-author full-data
settings are not a prerequisite for publishing the ASTRF implementation.
No full-data settings are inferred from the lower-fraction runs.

```bash
python -m astrf.baselines plan --method edsr --fraction 100 --seed 123
python -m astrf.baselines plan --method lpan --fraction 25 --seed 123
python -m astrf.baselines train --method edsr --fraction 100 --seed 123 --data-root /path/to/dataset --device cuda
python -m astrf.baselines train --method lpan --fraction 25 --seed 123 --data-root /path/to/dataset --device cuda
```

EDSR's recorded recipe uses CUDA AMP. LPAN uses FP32 and its progressive
Charbonnier objective. Both use maximum 100 epochs with early stopping; this
does not mean each run completes 100 epochs. The wrapper refuses unsupported
recipe combinations rather than treating a new experiment as an archived one.

After training, evaluate the best checkpoint using its locally computed SHA256:

```bash
python -m astrf.baselines evaluate --method edsr --fraction 100 --seed 123 --checkpoint runs/baselines/runs/edsr_f100_s123/best_checkpoint.pth --checkpoint-sha256 REPLACE_WITH_FILE_SHA256 --data-root /path/to/dataset --device cuda
python -m astrf.baselines evaluate --method ridge-linear --prior assets/ridge/4519916c249dee3fe8abc2e8b06005234e0278c0c5952c793a6059f7ace8fb95.npz --prior-sha256 4519916c249dee3fe8abc2e8b06005234e0278c0c5952c793a6059f7ace8fb95 --data-root /path/to/dataset --device cuda
```

Ridge-Linear extrapolates the q0/q3 trend at q4/q5; it does not clamp to q3.
Evaluation uses the complete TEST split, sample-wise linear NMSE aggregation,
and separate anchor/interpolation/extrapolation diagnostics. LPAN decoding and loss passed a synthetic forward/backward check. The supplementary queue completed nine EDSR training runs and twelve Ridge-Linear evaluations.
