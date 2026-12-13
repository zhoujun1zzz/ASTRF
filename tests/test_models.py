import pytest
import torch

from astrf.model import ASTRF
from astrf.presets import VARIANTS, read_preset
from astrf.edsr import EDSRBaselineRIS, channel_layout, back_to_contract
from astrf.core.models import canonical_batch
from astrf.core.metrics import sample_linear_nmse

torch.set_num_threads(2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_parameter_count_and_pilot_retention(variant):
    torch.manual_seed(8)
    model = ASTRF(variant).eval()
    assert sum(p.numel() for p in model.parameters()) == read_preset(variant)["expected_neural_parameters"]
    batch = canonical_batch("mobility")
    batch["obs_h"] = torch.randn_like(batch["obs_h"])
    prior = torch.randn(1, 2, 256, 64, 2) if model.uses_prior else None
    with torch.inference_mode():
        anchors = model.spatial(batch, prior)
        result = model(batch, prior)
    assert result.shape == (1, 6, 256, 64, 2)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result[:, [0, 3]], anchors, rtol=0, atol=0)


def test_forward_does_not_consume_ground_truth():
    model = ASTRF("ASTRF-L").eval()
    batch = canonical_batch("mobility")
    prior = torch.randn(1, 2, 256, 64, 2)
    with torch.inference_mode():
        reference = model(batch, prior)
        batch["target_h"].fill_(float("nan"))
        result = model(batch, prior)
    torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_prior_is_required_only_for_assisted_variants():
    batch = canonical_batch("mobility")
    with pytest.raises(ValueError, match="requires"):
        ASTRF("ASTRF-P")(batch)
    with pytest.raises(ValueError, match="does not use"):
        ASTRF("ASTRF-D")(batch, torch.zeros(1, 2, 256, 64, 2))


def test_edsr_grouped_layout_round_trip_and_forward():
    batch = canonical_batch("mobility")
    batch["target_h"] = torch.arange(batch["target_h"].numel()).reshape_as(batch["target_h"]).float()
    x, y = channel_layout(batch, torch.device("cpu"))
    torch.testing.assert_close(back_to_contract(y), batch["target_h"], rtol=0, atol=0)
    with torch.inference_mode():
        output = EDSRBaselineRIS().eval()(x)
    assert back_to_contract(output).shape == batch["target_h"].shape


def test_nmse_averages_per_sample_ratios():
    target = torch.tensor([[1., 0.], [10., 0.]])
    prediction = torch.tensor([[2., 0.], [10., 0.]])
    # Mean per-sample ratio = 0.5; global energy pooling would give 1/101.
    assert sample_linear_nmse(prediction, target).mean().item() == .5
