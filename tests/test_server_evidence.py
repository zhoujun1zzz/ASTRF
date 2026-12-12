"""Compare the retained L-capable core against the exact frozen D/P core."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch

from astrf.presets import read_preset
from prist_ris.models import build_model, canonical_batch

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'reference/frozen_dp/prist_ris'
spec = importlib.util.spec_from_file_location('frozen_dp_core', FROZEN/'__init__.py',
                                            submodule_search_locations=[str(FROZEN)])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
from frozen_dp_core.models import build_model as frozen_build_model


@pytest.mark.parametrize('variant', ['ASTRF-D','ASTRF-P'])
@pytest.mark.parametrize('stage', ['spatial_model','temporal_model'])
def test_frozen_dp_state_and_nonzero_forward_equivalence(variant, stage):
    config = read_preset(variant)[stage]
    legacy_config = {k:v for k,v in config.items() if k != 'temporal_hidden'}
    old = frozen_build_model(**legacy_config).eval()
    new = build_model(**config).eval()
    # Exercise trained-like nonzero correction paths, which start at zero by default.
    with torch.no_grad():
        for name, param in old.named_parameters():
            if name.startswith(('temporal.', 'temporal_correction.')):
                param.uniform_(-0.02, 0.02)
    new.load_state_dict(old.state_dict(), strict=True)
    batch = canonical_batch('mobility')
    batch['obs_h'] = torch.randn_like(batch['obs_h'])
    prior = torch.randn(1,2,256,64,2) if variant == 'ASTRF-P' else None
    if stage == 'temporal_model':
        batch['spatial_anchors'] = torch.randn(1,2,256,64,2)
    with torch.inference_mode():
        torch.testing.assert_close(new(batch,prior),old(batch,prior),rtol=0,atol=0)


def test_imported_evidence_integrity():
    manifest = json.loads((ROOT/'provenance/server_evidence.json').read_text())
    for row in manifest['files']:
        assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest() == row['sha256']


def test_pinned_lpan_imports():
    from lpan.models import build_model
    from lpan.objectives import __name__ as objective_module
    assert callable(build_model)
    assert objective_module == 'lpan.objectives'
