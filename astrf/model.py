"""Compose the archived spatial and temporal modules without changing their math.

The constructor creates untrained modules. Use astrf.checkpoints for verified
compact inference weights exported from the formal server checkpoints.
"""
from __future__ import annotations

import torch
from torch import nn

from prist_ris.models import build_model
from .presets import read_preset


class ASTRF(nn.Module):
    """Two-stage graph with an explicit optional full-channel Ridge reference.

    Input: the canonical batch dictionary, obs_h [B,2,32,64,2].
    Output: reconstructed channels [B,6,256,64,2], with q0/q3 anchors retained.
    For P/L, prior_anchors must be [B,2,256,64,2], computed from observations
    using a TRAIN-fitted RidgePrior. The model never consumes target_h.
    """

    output_time_index = (0, 1, 2, 3, 4, 5)

    def __init__(self, variant: str = "ASTRF-D") -> None:
        super().__init__()
        preset = read_preset(variant)
        self.variant = preset["variant"]
        self.uses_prior = preset["uses_ridge"]
        self.spatial = build_model(**preset["spatial_model"])
        self.temporal = build_model(**preset["temporal_model"])
        # Only the trained temporal modules are needed after spatial recovery.
        self.temporal.backbone = nn.Identity()
        self.temporal.prior_encoder = None
        self.temporal.observed_dense_attention = None
        self.temporal.anchor_refiners = nn.ModuleList()
        self.temporal.anchor_heads = nn.ModuleList()

    def forward(self, batch: dict[str, torch.Tensor], prior_anchors: torch.Tensor | None = None) -> torch.Tensor:
        if self.uses_prior and prior_anchors is None:
            raise ValueError(f"{self.variant} requires TRAIN-fitted Ridge anchors")
        if not self.uses_prior and prior_anchors is not None:
            raise ValueError("ASTRF-D does not use Ridge anchors")
        anchors = self.spatial(batch, prior_anchors)
        temporal_batch = dict(batch)
        temporal_batch["spatial_anchors"] = anchors
        return self.temporal(temporal_batch, None)
