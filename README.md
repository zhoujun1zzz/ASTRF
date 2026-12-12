# ASTRF

Anchor-based spatio-temporal reconstruction of RIS cascaded channels.

This independent repository is being assembled for the ASTRF manuscript. It
contains the verified historical model core, explicit ASTRF-D/P/L architecture
presets, a paper-facing model interface, and archived result tables. Formal
server-run manifests, subset records, Ridge assets and baseline configurations
are included. Formal checkpoint loading and a portable evaluation command are available.
Portable full-data training and baseline entry points are included; complete
dataset reproduction is still pending. Local baseline assets have the scope described below. **This is a development
snapshot, not yet a complete reproduction release.** See [release status](docs/RELEASE_STATUS.md).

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
