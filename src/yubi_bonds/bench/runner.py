"""Benchmark CLI runner writing bench/results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from yubi_bonds.bench.scenarios import run_scenarios


def run_and_save(profile: str = "quick", out_path: Path | None = None) -> dict[str, Any]:
    """Run benchmark profile and save JSON results."""
    results = run_scenarios(profile=profile)
    target = out_path if out_path is not None else Path("out") / "bench.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results
