# Baseline experiments

| Baseline | Available training commands | Available evaluation |
|---|---|---|
| EDSR | 100% below, 10%, 25% and 50% via the [supplement](SUPPLEMENT.md) | Local checkpoints or the reduced-data v1.1.0 weights |
| LPAN | Local adaptation at 10%, 25% and 50% | Locally trained checkpoints |
| Ridge-Linear | Pre-fitted TRAIN matrices for all fractions | All four fractions via [supplement.py](SUPPLEMENT.md) |

The 100% EDSR and LPAN checkpoints are not bundled. The LPAN implementation
uses the progressive model and multiscale Charbonnier loss. The full-data
LPAN result is provided for comparison. The authors' full-data training
recipe is unavailable.

Run from the source checkout. The baseline launcher verifies the training
subset order and LPAN source hashes before training. Use a new output
directory for each independent run.

```bash
python -m astrf.baselines plan --method edsr --fraction 100 --seed 123
python -m astrf.baselines plan --method lpan --fraction 25 --seed 123
python -m astrf.baselines train --method edsr --fraction 100 --seed 123 --data-root /path/to/dataset --device cuda
python -m astrf.baselines train --method lpan --fraction 25 --seed 123 --data-root /path/to/dataset --device cuda
```

EDSR's recorded recipe uses CUDA AMP. LPAN uses FP32 and its progressive
Charbonnier objective. Both use maximum 100 epochs with early stopping; this
does not mean each run completes 100 epochs.

After training, evaluate the best checkpoint using its locally computed SHA256:

```bash
python -m astrf.baselines evaluate --method edsr --fraction 100 --seed 123 --checkpoint runs/baselines/runs/edsr_f100_s123/best_checkpoint.pth --checkpoint-sha256 REPLACE_WITH_FILE_SHA256 --data-root /path/to/dataset --device cuda
python -m astrf.baselines evaluate --method ridge-linear --prior assets/ridge/4519916c249dee3fe8abc2e8b06005234e0278c0c5952c793a6059f7ace8fb95.npz --prior-sha256 4519916c249dee3fe8abc2e8b06005234e0278c0c5952c793a6059f7ace8fb95 --data-root /path/to/dataset --device cuda
```

Ridge-Linear extrapolates the q0/q3 trend at q4/q5; it does not clamp to q3.
Evaluation uses the complete TEST split, sample-wise linear NMSE aggregation,
and separate anchor/interpolation/extrapolation diagnostics.
