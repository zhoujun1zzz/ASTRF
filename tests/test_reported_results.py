import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def test_copied_core_matches_archived_hashes():
    manifest = json.loads((ROOT / "provenance/core_source.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        assert hashlib.sha256((ROOT / item["path"]).read_text(encoding="utf-8").encode()).hexdigest() == item["sha256"], item["path"]


def test_reported_dp_aggregates_match_seed_values():
    with (ROOT / "results/astrf_dp_per_seed_reported.csv").open() as f:
        seed_rows = list(csv.DictReader(f))
    with (ROOT / "results/training_fraction_reported.csv").open() as f:
        aggregates = list(csv.DictReader(f))
    assert len(seed_rows) == 24
    for row in aggregates:
        if row["method"] == "LPAN":
            continue
        matched = [r for r in seed_rows if r["method"] == row["method"] and r["train_pct"] == row["train_pct"]]
        assert {r["seed"] for r in matched} == {"123", "456", "789"}
        values = [float(r["overall_nmse_db"]) for r in matched]
        assert abs(statistics.mean(values) - float(row["mean_db"])) < 1e-6
        assert abs(statistics.stdev(values) - float(row["sample_sd_db"])) < 1e-6
