"""Check Fig. 3 training plans without the original MAT files."""

import hashlib
import json
from pathlib import Path

import pytest

from astrf.training import check_prior, read_recipe, run_name, training_config

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ROOT / "assets/subsets"


@pytest.mark.parametrize("seed", [123, 456, 789])
@pytest.mark.parametrize("pct", [10, 25, 50])
def test_matched_reduced_training(seed, pct):
    samples = json.loads((SUBSETS / f"data_efficiency_seed{seed}.json").read_text())
    ids = samples["fractions"][f"{pct / 100:.2f}"]
    digests = set()
    for variant in ["ASTRF-D", "ASTRF-P"]:
        recipe = read_recipe(variant, seed, pct, SUBSETS)
        full = read_recipe(variant, seed)
        assert recipe["stages"]["spatial"]["indices"] == ids
        assert len(set(ids)) == 200 * pct
        assert recipe["fraction"] == pct / 100
        for stage in ["spatial", "temporal"]:
            assert training_config(recipe, stage) == training_config(full, stage)
        digest = recipe["ridge_sha256"]
        prior = check_prior(recipe, ROOT / "assets/ridge" / f"{digest}.npz")
        assert prior.metadata()["sample_count"] == len(ids)
        digests.add(digest)
    assert len(digests) == 1


def test_run_names_are_distinct():
    paths = {run_name(v, s, p) for v in ("ASTRF-D", "ASTRF-P")
             for s in (123, 456, 789) for p in (10, 25, 50, 100)}
    assert len(paths) == 24
    assert "ASTRF-P_f010_seed123" in paths
    assert "ASTRF-D_seed789" in paths


def test_reject_wrong_order_or_prior(tmp_path):
    name = "data_efficiency_seed123.json"
    samples = json.loads((SUBSETS / name).read_text())
    samples["fractions"]["0.10"].reverse()
    (tmp_path / name).write_text(json.dumps(samples))
    with pytest.raises(ValueError, match="order"):
        read_recipe("ASTRF-P", 123, 10, tmp_path)
    small = read_recipe("ASTRF-P", 123, 10, SUBSETS)
    other = read_recipe("ASTRF-P", 123, 25, SUBSETS)
    path = ROOT / "assets/ridge" / (other["ridge_sha256"] + ".npz")
    with pytest.raises(ValueError, match="mismatch"):
        check_prior(small, path)
    with pytest.raises(ValueError, match="supplement"):
        read_recipe("ASTRF-L", 123, 10, SUBSETS)


def test_lpan_files_preserve_pinned_hashes():
    for recipe in (ROOT / "astrf/configs/baselines").glob("lpan_*.json"):
        config = json.loads(recipe.read_text())
        for name, field in (("models", "model"), ("objectives", "objective")):
            source = (ROOT / "lpan" / f"{name}.py").read_bytes()
            assert hashlib.sha256(source).hexdigest() == config[f"lpan_{field}_sha256"]


def test_cli_plan_preserves_training_budget(monkeypatch, capsys):
    from astrf import training
    monkeypatch.setattr("sys.argv", [
        "astrf.training", "plan", "--variant", "ASTRF-D",
        "--fraction", "25", "--seed", "456", "--subset-dir", str(SUBSETS)
    ])
    training.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["train_count"] == 5000
    assert plan["fraction"] == 0.25
    assert Path(plan["output"]).name == "ASTRF-D_f025_seed456"
    assert not plan["test_split_used"]
