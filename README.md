# ASTRF

Anchor-based spatio-temporal reconstruction of RIS cascaded channels.

Train and evaluate ASTRF-D, ASTRF-P and ASTRF-L on the mobility dataset.

| Inference weights | Training data | Instructions |
|---|---|---|
| [ASTRF-L and EDSR · v1.1.0 ZIP](https://github.com/zhoujun1zzz/ASTRF/releases/download/v1.1.0/ASTRF_supp_weights_v1.zip) | 10%, 25%, 50% | [Training-fraction experiments](docs/SUPPLEMENT.md) |
| [ASTRF-D/P/L · v1.0.0](https://github.com/zhoujun1zzz/ASTRF/releases/tag/v1.0.0) | 100% | [Full-data evaluation](docs/WEIGHTS.md) |

## Training-fraction results

Mean overall TEST NMSE in dB over three seeds and 9,000 samples per evaluation.
Lower values indicate better reconstruction.

| Method | 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| Ridge-Linear | -8.708 | -8.722 | -8.717 | -8.726 |
| EDSR | -17.285 | -17.811 | -18.020 | -18.360 |
| LPAN | -17.717 | -18.340 | -18.983 | -19.695 |
| ASTRF-L | -17.541 | -18.217 | -18.659 | -19.347 |
| ASTRF-D | -17.505 | -18.139 | -19.175 | -19.951 |
| ASTRF-P | -18.136 | -18.725 | -19.471 | -19.922 |

The [complete table](results/training_fraction_all.csv) includes sample standard
deviations and identifies the source of each point. The supplement adds EDSR and
ASTRF-L at 10%, 25% and 50%, plus Ridge-Linear at all four fractions.
See [per-seed scores](results/supplement/per_seed.csv) and [training records](results/supplement/training.csv).

## Models

| Variant | Spatial output | Spatial channels / blocks | Temporal channels | Final temporal refiner |
|---|---|---|---|---|
| ASTRF-D | Direct | 80 / (3,3,2) | 80 | Yes |
| ASTRF-P | Ridge-assisted | 80 / (3,3,2) | 80 | Yes |
| ASTRF-L | Ridge-assisted | 32 / (5,2,1) | 24 | No |

The input contains two partial channel estimates at q0 and q3. Spatial recovery
produces full-channel anchors; temporal recovery reconstructs q1/q2/q4/q5.
ASTRF-P/L require a Ridge reference fitted only on the corresponding training
subset. Architecture presets are explicit: the legacy `prist_ris_full` key alone
does not identify ASTRF-D. See [model mapping](docs/MODEL_MAPPING.md).

## Install and inspect

Use Python 3.10+ and install a PyTorch build appropriate for your CPU or CUDA system.

```bash
python -m pip install -e ".[dev,plots]"
python -m astrf config --variant ASTRF-D
python -m astrf smoke --variant ASTRF-L --device cpu
python -m pytest -q
```

The smoke command uses random inputs and untrained weights. It does not fit a
Ridge model, access a dataset, or measure the paper's NMSE.

## Data and results

- [Supplementary training, evaluation and weight formats](docs/SUPPLEMENT.md)

- [Dataset: DOI 10.21227/pz7h-q132](https://doi.org/10.21227/pz7h-q132)
- [Data layout and evaluation semantics](docs/DATA.md)
- [Reported results and their provenance](results/README.md)
- [Three-stage training and export](docs/TRAINING.md)
- [Baseline commands and remaining assets](docs/BASELINES.md)
- [Licensing status](docs/LICENSING.md)
- [Formal weights and evaluation commands](docs/WEIGHTS.md)
- [Release status and remaining dependencies](docs/RELEASE_STATUS.md)
- [Source provenance](provenance/core_source.json)

`prist_ris/` retains the historical internal names for checkpoint compatibility.
`astrf/` provides the paper-facing interface. Private server paths, credentials,
manuscript drafts, and raw datasets are not part of the public source tree.

## Scope and license

ASTRF code and documentation use the [MIT License](LICENSE). The archived LPAN
adaptation retains its [existing MIT notice](third_party/LPAN_LICENSE). Dataset
terms are controlled by its provider; see [licensing](docs/LICENSING.md).

This release focuses on ASTRF-D/P/L. The LPAN original-author full-data recipe is
not available to the project and is not claimed here. Included LPAN code and
fraction recipes describe local archived experiments; see [baseline scope](docs/BASELINES.md).
