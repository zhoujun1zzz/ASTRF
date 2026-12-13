# Model architecture and checkpoints

The [ASTRF wrapper](../astrf/model.py) combines two stages. The [spatial
backbone and temporal modules](../astrf/core/models.py) operate on the
physical RIS grid. See [data layout](DATA.md) for the input and output axes.

| Variant | Spatial recovery | Temporal recovery |
|---|---|---|
| [ASTRF-D](../astrf/configs/ASTRF-D.json) | Direct, width 80 | Width 80 with residual refinement |
| [ASTRF-P](../astrf/configs/ASTRF-P.json) | Ridge-assisted, width 80 | Width 80 with residual refinement |
| [ASTRF-L](../astrf/configs/ASTRF-L.json) | Ridge-assisted, width 32 | Width 24 without residual refinement |

Both pilot blocks enter the same spatial backbone. Three upsampling steps
expand the RIS grid from 2 to 4, 8 and 16 columns. The spatial blocks use
gated squeeze-and-excitation and add physical RIS coordinates at each
resolution. Each pilot has its own output head.

The temporal module uses the two recovered anchors, their difference and the
normalized query time. It combines a linear reference, a trend correction
and two complex basis matrices. Only the four non-pilot blocks are predicted.
The output retains both anchors.

## Which loader should I use?

- [v1.0.0](WEIGHTS.md) and local exports from `astrf.export` contain compact
  ASTRF checkpoints with `manifest.json`. Use `python -m astrf.inference`.
- [v1.1.0](SUPPLEMENT.md) contains ASTRF-L and EDSR state dictionaries at
  10%, 25% and 50%. Use `python supplement.py test --weights-dir ../supp_weights`.

The public variant name selects the complete pair of stages. Serialized
model keys are retained for compatibility with the training checkpoints.
