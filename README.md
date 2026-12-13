# ASTRF

Code, pretrained weights, and experiment records for *"Cascaded Channel Estimation in Time-Varying RIS-Assisted Systems with Limited Data and Pilots"* (Junyi Zhou, Bowen Zhao, and Wanli Ni).

The repository provides the ASTRF-D, ASTRF-P, and ASTRF-L models, training and evaluation scripts on the mobility RIS cascaded channel dataset, archived result tables, and exported checkpoints.

| Pretrained weights | Training data | Guide |
|---|---|---|
| [ASTRF-L and EDSR (v1.1.0 ZIP)](https://github.com/zhoujun1zzz/ASTRF/releases/download/v1.1.0/ASTRF_supp_weights_v1.zip) | 10%, 25%, 50% | [Training-fraction experiments](docs/SUPPLEMENT.md) |
| [ASTRF-D / P / L (v1.0.0)](https://github.com/zhoujun1zzz/ASTRF/releases/tag/v1.0.0) | 100% | [Full-data evaluation](docs/WEIGHTS.md) |

## Model variants and implementation details

Each input sample contains two partial LS channel estimates at pilot blocks `q0` and `q3` (RIS columns 1 and 9 across all 16 rows, `W0 = 2`, `P = 32`). The spatial stage recovers full 16x16 channel anchors at `q0` and `q3`; the temporal stage then reconstructs non-pilot blocks `q1, q2` (interpolation) and `q4, q5` (extrapolation).

| Variant | Spatial output | Spatial width `C_f` / blocks (widths 4, 8, 16) | Temporal width `C_t` | Temporal refiner `R` |
|---|---|---|---|---|
| ASTRF-D | Direct (`H_D`) | 80 / (3, 3, 2) + 1 shared + 1/branch | 80 (2 basis blocks) | 24 ch, 2 blocks |
| ASTRF-P | Ridge-assisted (`H_P`) | 80 / (3, 3, 2) + 1 shared + 1/branch | 80 (2 basis blocks) | 24 ch, 2 blocks |
| ASTRF-L | Ridge-assisted (`H_P`) | 32 / (5, 2, 1) + 1 shared + 1/branch | 24 (2 basis blocks) | Removed |

For `ASTRF-P` and `ASTRF-L`, the complex-valued ridge reference is fitted only on the corresponding training subset and kept fixed during network training and inference. Architecture presets are explicit; the historical `prist_ris_full` key alone does not distinguish `ASTRF-D` from `ASTRF-P`. See [docs/MODEL_MAPPING.md](docs/MODEL_MAPPING.md).

### Training and baseline settings

| Setting | Configuration |
|---|---|
| Dataset split & format | 20,000 train / 1,800 validation / 9,000 test samples (`K=6`, `M=64`, `N=256`, `Q=6`); FP32 without extra normalization |
| Random seeds | `123`, `456`, `789` (matched subsets per seed across training fractions) |
| ASTRF objective & optimizer | `L = L_NMSE + 0.05 * L_char` (`lambda_char = 0.05`); AdamW in FP32, weight decay `1e-5`, gradient-norm clip `1.0` |
| ASTRF spatial stage | 100 epochs, batch size 32, cosine LR `5e-4 -> 5e-6`; best checkpoint chosen by validation anchor NMSE |
| ASTRF temporal stage | 30 epochs on frozen spatial anchors, batch size 16, fixed LR `5e-4`; best checkpoint chosen by validation overall NMSE |
| Ridge regularization | Candidates `lambda in {1e-5, 1e-4, 1e-3}` fitted on the training subset and chosen by validation anchor NMSE (`1e-3` on 100% data) |
| EDSR baseline | Task-adapted 16 residual blocks, 64 channels, joint 6-block recovery, NMSE + `0.05` Charbonnier loss, up to 100 epochs (early stopping, CUDA AMP) |
| LPAN baseline | Archived progressive architecture with original multiscale Charbonnier loss in FP32 |

## Reported results

All scores below are test NMSE in dB evaluated on the 9,000-sample test split (lower is better). Neural methods report three-seed means (and sample standard deviations where shown).

### Full training set (Table I and Table II)

| Method | Overall (dB) | Anchors (dB) | Interpolation (dB) | Extrapolation (dB) | Params (M) | GMACs |
|---|---:|---:|---:|---:|---:|---:|
| Ridge-Linear | -8.726 | -16.917 | -13.700 | -4.694 | — | — |
| EDSR | -18.360 ± 0.097 | -20.442 ± 0.106 | -20.506 ± 0.108 | -15.878 ± 0.092 | — | — |
| LPAN | -19.695 ± 0.095 | -22.080 ± 0.113 | -21.684 ± 0.109 | -17.167 ± 0.084 | 2.394 | 12.229 |
| ASTRF-L | -19.347 ± 0.036 | — | — | — | **0.757** | **6.822** |
| ASTRF-P | -19.922 ± 0.054 | — | — | — | 4.734 | 57.014 |
| ASTRF-D | **-19.951 ± 0.085** | **-22.447 ± 0.143** | **-22.067 ± 0.130** | **-17.344 ± 0.088** | 4.668 | 57.001 |

Parameter counts are real-equivalent (including ridge coefficients where applicable), and GMACs cover single-sample full-frame reconstruction including online ridge mapping. Source CSVs: [full_data_reported.csv](results/full_data_reported.csv) and [complexity_reported.csv](results/complexity_reported.csv).

### Training-fraction comparison (Fig. 3)

Mean overall test NMSE (dB) across 10%, 25%, 50%, and 100% of the training set:

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Ridge-Linear | -8.708 | -8.722 | -8.717 | -8.726 |
| EDSR | -17.285 | -17.811 | -18.020 | -18.360 |
| LPAN | -17.717 | -18.340 | -18.983 | -19.695 |
| ASTRF-L | -17.541 | -18.217 | -18.659 | -19.347 |
| ASTRF-D | -17.505 | -18.139 | -19.175 | **-19.951** |
| ASTRF-P | **-18.136** | **-18.725** | **-19.471** | -19.922 |

See [results/training_fraction_all.csv](results/training_fraction_all.csv) for sample standard deviations and per-point provenance, and [results/supplement/per_seed.csv](results/supplement/per_seed.csv) and [results/supplement/training.csv](results/supplement/training.csv) for the supplementary runs (`EDSR` and `ASTRF-L` at 10%/25%/50%, plus `Ridge-Linear` across all four fractions).

## Install and quick check

Use Python 3.10+ with a PyTorch build matching your CPU or CUDA environment:

```bash
python -m pip install -e ".[dev,plots]"
python -m astrf config --variant ASTRF-D
python -m astrf smoke --variant ASTRF-L --device cpu
python -m pytest -q
```

The `smoke` command runs with random inputs and untrained weights to verify the forward path; it does not load the dataset, fit a ridge model, or reproduce the reported NMSE.

## Documentation and provenance

- [Dataset access (DOI: 10.21227/pz7h-q132)](https://doi.org/10.21227/pz7h-q132)
- [Data layout and evaluation semantics](docs/DATA.md)
- [Three-stage training and export](docs/TRAINING.md)
- [Full-data weights and evaluation commands](docs/WEIGHTS.md)
- [Training-fraction experiments and v1.1.0 weights](docs/SUPPLEMENT.md)
- [Baseline commands and scope](docs/BASELINES.md)
- [Reported results and provenance](results/README.md)
- [Release status](docs/RELEASE_STATUS.md)
- [Licensing details](docs/LICENSING.md)
- [Core source provenance](provenance/core_source.json)

`prist_ris/` keeps historical internal module names for checkpoint compatibility, while `astrf/` provides the paper-facing CLI and wrappers. Raw datasets and private server paths are not included in this repository.

## Scope, license, and citation

ASTRF code and documentation are released under the [MIT License](LICENSE). The archived LPAN adaptation retains its [MIT notice](third_party/LPAN_LICENSE); dataset terms follow its provider (see [docs/LICENSING.md](docs/LICENSING.md)). Note that this repository focuses on `ASTRF-D/P/L`; the original-author full-data training recipe for LPAN is outside our scope, and included LPAN files reflect local archived experiments (see [docs/BASELINES.md](docs/BASELINES.md)).

If you use this code or the reported benchmarks, please cite:

```bibtex
@article{zhou2026astrf,
  author  = {Zhou, Junyi and Zhao, Bowen and Ni, Wanli},
  title   = {Cascaded Channel Estimation in Time-Varying {RIS}-Assisted Systems with Limited Data and Pilots},
  journal = {IEEE Trans. Veh. Technol.},
  note    = {submitted},
  year    = {2026}
}
```
