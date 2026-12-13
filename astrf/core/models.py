from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import (
    ANTENNAS,
    ARCHITECTURE_VERSION,
    DataSemantics,
    MOBILITY_CONTRACT_VERSION,
    MODEL_DISPLAY_NAME,
    OBSERVED_RIS_INDICES,
    POSITION_SEMANTICS_VERSION,
    SPATIAL_PROTOCOL_VERSION,
    SPATIAL_SUPERVISION_PROTOCOL_VERSION,
    TEMPORAL_PROTOCOL_VERSION,
    canonical_model_key,
)


PHYSICAL_STAGE_COLUMNS: dict[int, tuple[int, ...]] = {
    2: (0, 8),
    4: (0, 4, 8, 12),
    8: tuple(range(0, 16, 2)),
    16: tuple(range(16)),
}
SPATIAL_RESIDUAL_STYLES = ("scaled_true_residual",)
SPATIAL_CHANNEL_ATTENTION_MODES = ("off", "se")


def _canonical_indices(obs_ris_index: torch.Tensor, batch_size: int) -> torch.Tensor:
    if obs_ris_index.ndim == 2:
        if obs_ris_index.shape != (batch_size, 32):
            raise ValueError("batched obs_ris_index must have shape [B,32].")
        expected = obs_ris_index[0]
        if not torch.equal(obs_ris_index, expected.expand_as(obs_ris_index)):
            raise ValueError("Every sample must use the same frozen observed RIS indices.")
    elif obs_ris_index.ndim == 1 and obs_ris_index.shape == (32,):
        expected = obs_ris_index
    else:
        raise ValueError("obs_ris_index must have shape [32] or [B,32].")
    canonical = torch.tensor(OBSERVED_RIS_INDICES, device=expected.device, dtype=expected.dtype)
    if not torch.equal(expected, canonical):
        raise ValueError("Observed RIS indices must be exactly [0,8,...,248].")
    rows = torch.div(expected, 16, rounding_mode="floor")
    columns = expected.remainder(16)
    if not torch.equal(rows, torch.arange(16, device=rows.device).repeat_interleave(2)):
        raise ValueError("Observed RIS indices do not cover rows 0..15 twice in row-major order.")
    if not torch.equal(columns, torch.tensor([0, 8], device=columns.device).repeat(16)):
        raise ValueError("Observed RIS columns must be {0,8} for every row.")
    return expected


def observations_to_physical_grid(
    observations: torch.Tensor, obs_ris_index: torch.Tensor
) -> torch.Tensor:
    """Map [B,T,32,64,2] to [B,4,64,16,2] using validated row-major indices."""

    if observations.ndim != 5 or observations.shape[2:] != (32, ANTENNAS, 2):
        raise ValueError("observations must have shape [B,T,32,64,2].")
    b, times = observations.shape[:2]
    if times != 2:
        raise ValueError("ASTRF requires the two observed time blocks q0 and q3.")
    _canonical_indices(obs_ris_index, b)
    grid = observations.reshape(b, times, 16, 2, ANTENNAS, 2)
    grid = grid.permute(0, 1, 5, 4, 2, 3).reshape(b, 2 * times, ANTENNAS, 16, 2)
    return grid.contiguous()


def prior_anchor_to_physical_grid(prior: torch.Tensor) -> torch.Tensor:
    """Map one complex anchor to an independent [B,2,64,16,16] grid."""

    if prior.ndim != 5 or prior.shape[1:] != (1, 256, ANTENNAS, 2):
        raise ValueError("prior anchor must have shape [B,1,256,64,2].")
    batch_size = prior.shape[0]
    grid = prior.reshape(batch_size, 1, 16, 16, ANTENNAS, 2)
    return grid.permute(0, 1, 5, 4, 2, 3).reshape(
        batch_size, 2, ANTENNAS, 16, 16
    ).contiguous()


def physical_grid_to_anchors(grid: torch.Tensor, anchors: int) -> torch.Tensor:
    if grid.ndim != 5 or grid.shape[1:] != (4, ANTENNAS, 16, 16):
        raise ValueError("anchor grid must have shape [B,4,64,16,16].")
    if anchors != 2:
        raise ValueError("expected two anchors.")
    b = grid.shape[0]
    value = grid[:, : 2 * anchors].reshape(b, anchors, 2, ANTENNAS, 16, 16)
    return value.permute(0, 1, 4, 5, 3, 2).reshape(b, anchors, 256, ANTENNAS, 2).contiguous()


class RISCoordinateEncoder(nn.Module):
    """Encode physical RIS row/column coordinates for each progressive stage."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.projection = nn.Conv3d(2, hidden, 1)

    @staticmethod
    def coordinates(width: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if width not in PHYSICAL_STAGE_COLUMNS:
            raise ValueError(f"Unsupported physical stage width {width}.")
        rows = torch.arange(16, device=device, dtype=dtype) * (2.0 / 15.0) - 1.0
        columns = torch.tensor(PHYSICAL_STAGE_COLUMNS[width], device=device, dtype=dtype)
        columns = columns * (2.0 / 15.0) - 1.0
        row_grid, column_grid = torch.meshgrid(rows, columns, indexing="ij")
        return torch.stack((row_grid, column_grid), dim=0).reshape(1, 2, 1, 16, width)

    def forward(self, reference: torch.Tensor) -> torch.Tensor:
        coordinates = self.coordinates(reference.shape[-1], device=reference.device, dtype=reference.dtype)
        return self.projection(coordinates).expand(-1, -1, ANTENNAS, -1, -1)


class GatedSE3D(nn.Module):
    """Lightweight channel modulation with an exact baseline-preserving gate."""

    def __init__(self, hidden: int, reduction: int = 8) -> None:
        super().__init__()
        reduced = max(1, hidden // reduction)
        self.reduce = nn.Linear(hidden, reduced)
        self.expand = nn.Linear(reduced, hidden)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        pooled = residual.mean(dim=(2, 3, 4))
        modulation = torch.tanh(self.expand(F.gelu(self.reduce(pooled))))
        return residual * (1.0 + self.gate * modulation[:, :, None, None, None])


class StrongSpatioRISResidualBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        residual_style: str = "scaled_true_residual",
        channel_attention: str = "off",
    ) -> None:
        super().__init__()
        if residual_style not in SPATIAL_RESIDUAL_STYLES:
            raise ValueError(
                f"residual_style must be one of {SPATIAL_RESIDUAL_STYLES}."
            )
        self.residual_style = residual_style
        if channel_attention not in SPATIAL_CHANNEL_ATTENTION_MODES:
            raise ValueError(
                f"channel_attention must be one of {SPATIAL_CHANNEL_ATTENTION_MODES}."
            )
        self.channel_attention = channel_attention
        self.body = nn.Sequential(
            nn.Conv3d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden, hidden, 3, padding=1),
        )
        # Do not perturb initialization of later baseline blocks when SE is enabled.
        with torch.random.fork_rng(devices=[]):
            self.se = GatedSE3D(hidden) if channel_attention == "se" else None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = self.body(value)
        residual = F.gelu(residual)
        if self.se is not None:
            residual = self.se(residual)
        return value + 0.1 * residual


class PhysicalColumnUpsample(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        before = value.shape
        if value.ndim != 5 or value.shape[1] != self.hidden:
            raise ValueError("PhysicalColumnUpsample expects [B,H,A,16,W].")
        result = F.interpolate(value, scale_factor=(1, 1, 2), mode="nearest")
        if result.shape[2:4] != before[2:4] or result.shape[-1] != 2 * before[-1]:
            raise RuntimeError("Physical column upsampling changed a non-column axis.")
        return result


class PhysicalProgressiveStage(nn.Module):
    def __init__(
        self, hidden: int, blocks: int, residual_style: str, channel_attention: str
    ) -> None:
        super().__init__()
        self.upsample = PhysicalColumnUpsample(hidden)
        self.blocks = nn.Sequential(
            *(
                StrongSpatioRISResidualBlock(hidden, residual_style, channel_attention)
                for _ in range(blocks)
            )
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.upsample(value))


class PhysicalGridBackbone(nn.Module):
    """Expand the two observed RIS columns to the complete physical grid."""

    def __init__(self, hidden, blocks_per_stage, final_refine_blocks, *, residual_style, channel_attention):
        super().__init__()
        if len(blocks_per_stage) != 3 or final_refine_blocks != 1:
            raise ValueError("ASTRF requires three expansion stages and one shared refinement.")
        self.input = nn.Conv3d(4, hidden, 3, padding=1)
        # Preserve the published initialization order of the residual blocks.
        with torch.random.fork_rng(devices=[]):
            self.ris_coordinate_encoder = RISCoordinateEncoder(hidden)
        self.stages = nn.ModuleList(
            PhysicalProgressiveStage(hidden, blocks, residual_style, channel_attention)
            for blocks in blocks_per_stage
        )
        self.final_refine = nn.Sequential(
            StrongSpatioRISResidualBlock(hidden, residual_style, channel_attention)
        )

    def forward(self, observations: torch.Tensor, obs_ris_index: torch.Tensor):
        value = self.input(observations_to_physical_grid(observations, obs_ris_index))
        value = value + self.ris_coordinate_encoder(value)
        shapes = [tuple(value.shape)]
        for stage in self.stages:
            value = stage(value)
            value = value + self.ris_coordinate_encoder(value)
            shapes.append(tuple(value.shape))
        return self.final_refine(value), shapes


def complex_factorized_reconstruction(
    bases: torch.Tensor, coefficients: torch.Tensor
) -> torch.Tensor:
    """FP32 island for complex bases [B,R,N,M,2] and coefficients [B,Q,R,2]."""

    if bases.ndim != 5 or coefficients.ndim != 4 or bases.shape[-1] != 2 or coefficients.shape[-1] != 2:
        raise ValueError("Invalid complex basis/coefficient shapes.")
    if bases.shape[0] != coefficients.shape[0] or bases.shape[1] != coefficients.shape[2]:
        raise ValueError("Basis and coefficient batch/rank dimensions must match.")
    with torch.amp.autocast(device_type=bases.device.type, enabled=False):
        bases32, coefficients32 = bases.float(), coefficients.float()
        basis = torch.complex(bases32[..., 0], bases32[..., 1])
        coefficient = torch.complex(coefficients32[..., 0], coefficients32[..., 1])
        output = torch.einsum("bqr,brnm->bqnm", coefficient, basis)
        return torch.stack((output.real, output.imag), dim=-1)


class TrendConditionedTemporal(nn.Module):
    """Bounded trend-coefficient correction plus complex low-rank residual."""

    def __init__(self, hidden: int, rank: int) -> None:
        super().__init__()
        if rank != 2:
            raise ValueError("ASTRF temporal rank must be 2.")
        self.rank = rank
        self.spatial_encoder = nn.Sequential(
            nn.Conv3d(6, hidden, 3, padding=1),
            nn.GELU(),
            StrongSpatioRISResidualBlock(hidden),
            StrongSpatioRISResidualBlock(hidden),
        )
        self.basis_head = nn.Conv3d(hidden, 2 * rank, 1)
        self.anchor_context = nn.Linear(2, hidden)
        self.time_encoder = nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.fusion = nn.Sequential(nn.Linear(4 * hidden, 2 * hidden), nn.GELU())
        self.coefficient_head = nn.Linear(2 * hidden, 2 * rank)
        self.alpha_head = nn.Linear(2 * hidden, 1)
        nn.init.zeros_(self.coefficient_head.weight)
        nn.init.zeros_(self.coefficient_head.bias)
        nn.init.zeros_(self.alpha_head.weight)
        nn.init.zeros_(self.alpha_head.bias)

    def forward(
        self,
        anchors: torch.Tensor,
        query_time: torch.Tensor,
        anchor_time_index: tuple[int, int],
    ) -> torch.Tensor:
        if anchors.shape[1:] != (2, 256, ANTENNAS, 2):
            raise ValueError("Mobility temporal input must contain A0/A3 dual anchors.")
        query_values = tuple(int(value) for value in query_time.detach().cpu().tolist())
        missing_time_index = tuple(
            value for value in query_values if value not in anchor_time_index
        )
        if missing_time_index != (1, 2, 4, 5):
            raise ValueError("Mobility non-pilot queries must be q1,q2,q4,q5.")
        missing_time = torch.tensor(
            missing_time_index, device=anchors.device, dtype=anchors.dtype
        )
        a0, a3 = anchors[:, 0], anchors[:, 1]
        delta = a3 - a0
        temporal_input = torch.cat((a0, a3, delta), dim=-1)
        temporal_grid = temporal_input.reshape(anchors.shape[0], 256, ANTENNAS, 6)
        temporal_grid = temporal_grid.reshape(anchors.shape[0], 16, 16, ANTENNAS, 6)
        temporal_grid = temporal_grid.permute(0, 4, 3, 1, 2).contiguous()
        features = self.spatial_encoder(temporal_grid)
        raw_bases = self.basis_head(features)
        bases = raw_bases.reshape(anchors.shape[0], self.rank, 2, ANTENNAS, 256)
        bases = bases.permute(0, 1, 4, 3, 2).contiguous()
        pooled = (a0.mean(dim=(1, 2)), a3.mean(dim=(1, 2)), delta.mean(dim=(1, 2)))
        contexts = [self.anchor_context(value) for value in pooled]
        base_alpha = normalized_time_coordinates(
            missing_time, anchor_time_index
        ).reshape(1, 4, 1, 1, 1)
        time_context = self.time_encoder(base_alpha.reshape(-1, 1))
        fused = []
        for position in range(4):
            fused.append(
                self.fusion(
                    torch.cat(
                        (
                            contexts[0],
                            contexts[1],
                            contexts[2],
                            time_context[position].expand(anchors.shape[0], -1),
                        ),
                        dim=-1,
                    )
                )
            )
        fused_context = torch.stack(fused, dim=1)
        coefficients = self.coefficient_head(fused_context).reshape(
            anchors.shape[0], 4, self.rank, 2
        )
        residual = complex_factorized_reconstruction(bases, coefficients)
        learned_alpha = 0.25 * torch.tanh(self.alpha_head(fused_context)).reshape(
            anchors.shape[0], 4, 1, 1, 1
        )
        return a0.unsqueeze(1) + (base_alpha + learned_alpha) * delta.unsqueeze(1) + residual


def normalized_time_coordinates(
    query_time: torch.Tensor, anchor_time_index: tuple[int, int]
) -> torch.Tensor:
    """Normalize semantic query times by the actual pilot spacing."""
    t0, t1 = anchor_time_index
    if t1 <= t0:
        raise ValueError("anchor_time_index must contain two increasing times.")
    return (query_time - float(t0)) / float(t1 - t0)


def linear_trend_non_pilot(
    anchors: torch.Tensor,
    query_time: torch.Tensor,
    anchor_time_index: tuple[int, int] = (0, 3),
) -> torch.Tensor:
    """Deterministic q1/q2/q4/q5 trend with no learned parameters."""

    query_values = tuple(int(value) for value in query_time.detach().cpu().tolist())
    missing = tuple(value for value in query_values if value not in anchor_time_index)
    if missing != (1, 2, 4, 5):
        raise ValueError("Mobility non-pilot queries must be q1,q2,q4,q5.")
    times = torch.tensor(missing, device=anchors.device, dtype=anchors.dtype)
    alpha = normalized_time_coordinates(times, anchor_time_index).reshape(1, 4, 1, 1, 1)
    a0, a3 = anchors[:, 0], anchors[:, 1]
    return a0.unsqueeze(1) + alpha * (a3 - a0).unsqueeze(1)


class FutureResidualCorrection(nn.Module):
    def __init__(self, hidden: int = 24) -> None:
        super().__init__()
        self.input = nn.Conv3d(2, hidden, 3, padding=1)
        self.blocks = nn.Sequential(
            StrongSpatioRISResidualBlock(hidden), StrongSpatioRISResidualBlock(hidden)
        )
        self.output = nn.Conv3d(hidden, 2, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, non_pilot: torch.Tensor) -> torch.Tensor:
        if non_pilot.shape[1:] != (4, 256, ANTENNAS, 2):
            raise ValueError("Temporal correction only accepts q1,q2,q4,q5.")
        b = non_pilot.shape[0]
        grid = non_pilot.reshape(b * 4, 16, 16, ANTENNAS, 2).permute(0, 4, 3, 1, 2)
        correction = self.output(self.blocks(F.gelu(self.input(grid))))
        correction = correction.permute(0, 3, 4, 2, 1).reshape(b, 4, 256, ANTENNAS, 2)
        return non_pilot + correction


@dataclass(frozen=True)
class StageConfig:
    model_key: str
    domain: str
    hidden: int = 80
    temporal_hidden: int | None = None
    blocks_per_stage: tuple[int, int, int] = (3, 3, 2)
    final_refine_blocks: int = 1
    temporal_rank: int = 2
    temporal_residual: bool = True
    spatial_multiscale_supervision: bool = False
    spatial_channel_attention: str = "se"
    # Retain fields used by the serialized training configuration.
    coordinate_enabled: bool | None = None
    backbone_ris_coordinate_enabled: bool = True
    backbone_antenna_index_enabled: bool = False
    backbone_ris_coordinate_mode: str = "direct_add"
    attention_enabled: bool = False
    attention_ris_coordinate_enabled: bool = False
    attention_antenna_index_enabled: bool = False
    observed_dense_attention_heads: int = 4
    spatial_residual_style: str = "scaled_true_residual"
    temporal_mode: str = "trend"
    temporal_base_mode: str = "linear_trend"
    temporal_learned_residual_enabled: bool | None = None
    architecture_version: str = ARCHITECTURE_VERSION
    spatial_protocol_version: str = SPATIAL_PROTOCOL_VERSION
    position_semantics_version: str = POSITION_SEMANTICS_VERSION
    spatial_supervision_protocol_version: str = SPATIAL_SUPERVISION_PROTOCOL_VERSION
    temporal_protocol_version: str = TEMPORAL_PROTOCOL_VERSION

    @property
    def effective_temporal_hidden(self) -> int:
        return self.hidden if self.temporal_hidden is None else self.temporal_hidden


class ASTRFStage(nn.Module):
    """Spatial anchor recovery or full-frame recovery from cached anchors."""

    def __init__(self, config: StageConfig) -> None:
        super().__init__()
        key = canonical_model_key(config.model_key)
        if config.architecture_version != ARCHITECTURE_VERSION:
            raise ValueError("ASTRF model config architecture version mismatch.")
        if config.domain != "mobility":
            raise ValueError("expected mobility data.")
        if config.spatial_protocol_version != SPATIAL_PROTOCOL_VERSION:
            raise ValueError("ASTRF spatial protocol version mismatch.")
        if config.position_semantics_version != POSITION_SEMANTICS_VERSION:
            raise ValueError("ASTRF position semantics version mismatch.")
        if config.spatial_supervision_protocol_version != SPATIAL_SUPERVISION_PROTOCOL_VERSION:
            raise ValueError("ASTRF spatial supervision protocol version mismatch.")
        if config.temporal_protocol_version != TEMPORAL_PROTOCOL_VERSION:
            raise ValueError("ASTRF temporal protocol version mismatch.")
        if config.spatial_channel_attention not in SPATIAL_CHANNEL_ATTENTION_MODES:
            raise ValueError(
                f"spatial_channel_attention must be one of {SPATIAL_CHANNEL_ATTENTION_MODES}."
            )
        if config.hidden <= 0 or config.effective_temporal_hidden <= 0:
            raise ValueError("Spatial and temporal hidden widths must be positive.")
        # Accept the serialized fields in published training checkpoints, but
        # reject configurations that would change the paper's computation.
        if (config.coordinate_enabled is not None or not config.backbone_ris_coordinate_enabled
                or config.backbone_ris_coordinate_mode != "direct_add"
                or config.backbone_antenna_index_enabled or config.attention_enabled
                or config.attention_ris_coordinate_enabled or config.attention_antenna_index_enabled
                or config.spatial_multiscale_supervision or config.spatial_channel_attention != "se"
                or config.spatial_residual_style != "scaled_true_residual"):
            raise ValueError("Expected the ASTRF spatial configuration")
        has_temporal = key == "prist_ris_full"
        if (config.temporal_mode != "trend" or config.temporal_base_mode != "linear_trend"
                or config.temporal_learned_residual_enabled != has_temporal or config.temporal_rank != 2):
            raise ValueError("Expected the ASTRF temporal configuration")
        self.config = config
        self.anchor_count = 2
        semantics = DataSemantics.for_domain(config.domain)
        self.spatial_anchor_time_index = semantics.obs_time_index
        self.output_time_index = semantics.query_time if has_temporal else semantics.obs_time_index
        self.uses_prior = key != "prist_ris_a"
        self.backbone = PhysicalGridBackbone(
            config.hidden, config.blocks_per_stage, config.final_refine_blocks,
            residual_style=config.spatial_residual_style,
            channel_attention=config.spatial_channel_attention,
        )
        self.prior_encoder = nn.Conv3d(2, config.hidden, 1) if self.uses_prior else None
        self.anchor_refiners = nn.ModuleList(
            StrongSpatioRISResidualBlock(
                config.hidden,
                config.spatial_residual_style,
                config.spatial_channel_attention,
            )
            for _ in range(self.anchor_count)
        )
        self.anchor_heads = nn.ModuleList(
            nn.Conv3d(config.hidden, 2, 3, padding=1) for _ in range(self.anchor_count)
        )
        if self.uses_prior:
            for head in self.anchor_heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        self.temporal = (
            TrendConditionedTemporal(config.effective_temporal_hidden, config.temporal_rank)
            if has_temporal else None
        )
        self.temporal_correction = (
            FutureResidualCorrection()
            if self.temporal is not None and config.temporal_residual
            else None
        )
        self.last_stage_shapes: list[tuple[int, ...]] = []

    def spatial_anchors(
        self, batch: Mapping[str, torch.Tensor], prior: torch.Tensor | None = None
    ) -> torch.Tensor:
        features, self.last_stage_shapes = self.backbone(batch["obs_h"], batch["obs_ris_index"])
        if self.uses_prior and (prior is None or prior.shape[1:] != (2, 256, ANTENNAS, 2)):
            raise ValueError("The assisted spatial stage requires two full Ridge anchors.")
        outputs = []
        for i, (refiner, head) in enumerate(zip(self.anchor_refiners, self.anchor_heads)):
            fused = features
            if self.uses_prior:
                grid = prior_anchor_to_physical_grid(prior[:, i:i + 1])
                fused = fused + self.prior_encoder(grid)
            outputs.append(head(refiner(fused)))
        prediction = physical_grid_to_anchors(torch.cat(outputs, dim=1), self.anchor_count)
        return prediction + prior if self.uses_prior else prediction

    def forward(
        self, batch: Mapping[str, torch.Tensor], prior: torch.Tensor | None = None
    ) -> torch.Tensor:
        cached = batch.get("spatial_anchors")
        anchors = cached if cached is not None else self.spatial_anchors(batch, prior)
        if self.temporal is None:
            return anchors
        query_time = batch["query_time"][0] if batch["query_time"].ndim > 1 else batch["query_time"]
        non_pilot = self.temporal(anchors, query_time, tuple(self.spatial_anchor_time_index))
        if self.temporal_correction is not None:
            non_pilot = self.temporal_correction(non_pilot)
        query_values = tuple(int(value) for value in query_time.detach().cpu().tolist())
        non_pilot_time_index = tuple(
            value for value in query_values if value not in self.spatial_anchor_time_index
        )
        positions = {value: position for position, value in enumerate(query_values)}
        output = anchors.new_empty(
            anchors.shape[0], len(query_values), *anchors.shape[2:]
        )
        for anchor_position, semantic_time in enumerate(self.spatial_anchor_time_index):
            output[:, positions[semantic_time]] = anchors[:, anchor_position]
        for compact_position, semantic_time in enumerate(non_pilot_time_index):
            output[:, positions[semantic_time]] = non_pilot[:, compact_position]
        return output

    def protocol_metadata(self) -> dict[str, object]:
        return {
            "method": MODEL_DISPLAY_NAME,
            "architecture_version": ARCHITECTURE_VERSION,
            "mobility_contract_version": (
                MOBILITY_CONTRACT_VERSION
                if self.config.domain == "mobility"
                else None
            ),
            "canonical_model_key": self.config.model_key,
            "physical_grid": True,
            "physical_ris_shapes": ["16x2", "16x4", "16x8", "16x16"],
            "strong_spatio_ris_conv3d": True,
            "prior_guided": self.uses_prior,
            "prior_anchors": self.anchor_count if self.uses_prior else 0,
            "spatial_anchor_time_index": list(self.spatial_anchor_time_index),
            "output_time_index": list(self.output_time_index),
            "backbone_ris_coordinate_enabled": self.config.backbone_ris_coordinate_enabled,
            "backbone_antenna_index_enabled": self.config.backbone_antenna_index_enabled,
            "backbone_ris_coordinate_mode": self.config.backbone_ris_coordinate_mode,
            "attention_enabled": self.config.attention_enabled,
            "attention_ris_coordinate_enabled": self.config.attention_ris_coordinate_enabled,
            "attention_antenna_index_enabled": self.config.attention_antenna_index_enabled,
            "position_semantics_version": POSITION_SEMANTICS_VERSION,
            "antenna_encoding_semantics": "antenna_index_encoding",
            "spatial_residual_style": self.config.spatial_residual_style,
            "spatial_multiscale_supervision": self.config.spatial_multiscale_supervision,
            "spatial_channel_attention": self.config.spatial_channel_attention,
            "spatial_supervision_protocol_version": SPATIAL_SUPERVISION_PROTOCOL_VERSION,
            "spatial_protocol_version": SPATIAL_PROTOCOL_VERSION,
            "deterministic_physical_upsampling": "nearest_column_only",
            "per_anchor_prior_fusion": self.uses_prior,
            "prior_encoder_input_channels": 2 if self.uses_prior else 0,
            "zero_initialized_delta_heads": self.uses_prior,
            "temporal_mode": (
                self.config.temporal_mode
                if self.config.domain == "mobility" and self.config.model_key == "prist_ris_full"
                else None
            ),
            "temporal_base_mode": (
                self.config.temporal_base_mode if self.config.model_key == "prist_ris_full" else None
            ),
            "temporal_learned_residual_enabled": (
                self.config.temporal_learned_residual_enabled
                if self.config.model_key == "prist_ris_full"
                else False
            ),
            "temporal_protocol_version": TEMPORAL_PROTOCOL_VERSION,
            "temporal_exact_linear_trend_init": bool(
                self.config.model_key == "prist_ris_full"
                and self.config.temporal_base_mode == "linear_trend"
            ),
            "temporal_rank": self.config.temporal_rank if self.temporal is not None else None,
            "temporal_hidden": (
                self.config.effective_temporal_hidden
                if self.temporal is not None
                else None
            ),
            "temporal_hidden_explicit": self.config.temporal_hidden,
            "temporal_residual_enabled": self.temporal_correction is not None,
            "temporal_prediction_scope": (
                "non_pilot_q1_q2_q4_q5" if self.temporal is not None else None
            ),
            "target_h_forward_inputs": False,
            "observation_mask_used": False,
        }


def build_model(model_key: str, *, domain: str, **settings) -> ASTRFStage:
    """Construct a stage from an explicit paper preset or checkpoint config."""
    if settings.get("temporal_learned_residual_enabled") is None:
        settings["temporal_learned_residual_enabled"] = model_key == "prist_ris_full"
    return ASTRFStage(StageConfig(model_key=model_key, domain=domain, **settings))


def canonical_batch(
    domain: str, batch_size: int = 1, device: torch.device | None = None
) -> dict[str, torch.Tensor]:
    device = device or torch.device("cpu")
    semantics = DataSemantics.for_domain(domain)
    times, queries = len(semantics.obs_time_index), len(semantics.query_time)
    return {
        "obs_h": torch.zeros(batch_size, times, 32, ANTENNAS, 2, device=device),
        "target_h": torch.zeros(batch_size, queries, 256, ANTENNAS, 2, device=device),
        "obs_ris_index": torch.tensor(OBSERVED_RIS_INDICES, device=device).expand(batch_size, -1),
        "obs_time_index": torch.tensor(
            semantics.obs_time_index, device=device
        ).expand(batch_size, -1),
        "query_time": torch.tensor(
            semantics.query_time, device=device
        ).expand(batch_size, -1),
        "sample_index": torch.arange(batch_size, device=device),
    }
