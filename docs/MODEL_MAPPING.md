# Model and checkpoint mapping

| Paper name | Spatial core | Temporal core |
|---|---|---|
| ASTRF-D | `prist_ris_a`, width 80, blocks (3,3,2) | Trained temporal part of `prist_ris_full`, width 80 |
| ASTRF-P | `prist_ris_b`, width 80, blocks (3,3,2), Ridge | `prist_ris_full`, width 80 |
| ASTRF-L | `prist_ris_b`, width 32, blocks (5,2,1), Ridge | `prist_ris_full`, width 24, no post-core refiner |

The wrapper retains one spatial backbone and one temporal core. For the Direct
route, the formal deployment uses a separately trained Direct spatial checkpoint
and the temporal modules from the full temporal checkpoint. For the Prior route,
the formal temporal checkpoint can also contain the frozen spatial parameters.
Exact checkpoint import will be implemented against the retrieved manifests;
do not load full checkpoint dictionaries directly into the wrapper.

All variants use a 16x16 RIS grid, 64 BS antennas, pilot blocks q0/q3, two complex
bases, direct-add RIS coordinates, gated SE in the spatial residual blocks, no
observed-to-dense attention, and no antenna-index embedding. The two expansion
heads jointly consume both pilot blocks. Temporal refinement is applied only
to non-pilot blocks; the anchors are retained.

`ASTRF-L` corresponds to the final **Prior-assisted** lightweight model. The
later Lite-Direct ablation is a different configuration and is not ASTRF-L.

The JSON architecture presets were reconstructed from the manuscript and the
archived model definitions. They are not exported formal run configurations;
the release audit must compare them to the final checkpoints before publication.
