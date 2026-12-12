"""Explicit manuscript presets; no inherited legacy model-key defaults."""
from __future__ import annotations

import json
from importlib.resources import files

VARIANTS = ("ASTRF-D", "ASTRF-P", "ASTRF-L")


def read_preset(variant: str) -> dict:
    name = variant.upper()
    if name not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {VARIANTS}")
    return json.loads(files("astrf").joinpath("configs", name + ".json").read_text(encoding="utf-8"))
