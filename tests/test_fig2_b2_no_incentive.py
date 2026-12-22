"""Fig. 5 B2 NoIncentive logs live in the legacy_medium tree."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _PROJECT_ROOT / "scripts" / "fig2_generalization_scaling.py"


def _load_fig2():
    spec = importlib.util.spec_from_file_location("fig2_generalization_scaling", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_paths_b2_no_incentive_uses_legacy_medium_layout(tmp_path: Path):
    fig2 = _load_fig2()
    legacy = tmp_path / "legacy_medium"
    new_sweep = tmp_path / "sweep_a1a2b1"
    seed_dir = legacy / "darts_no_incentive_B2_LML_medium_seed100"
    seed_dir.mkdir(parents=True)
    log_path = seed_dir / "darts_no_incentive_log.csv"
    log_path.write_text("episode,task_miss_rate\n5000,0.03\n", encoding="utf-8")
    (new_sweep / "exp_1" / "B1" / "medium").mkdir(parents=True)

    fig2.OLD_RESULTS = legacy
    fig2.NEW_SWEEP = new_sweep
    paths = fig2.paths_b2("darts_no_incentive")
    assert paths == [log_path]


def test_curated_fig5_loads_b2_no_incentive_seeds():
    legacy = _PROJECT_ROOT / "data" / "raw" / "behavioral" / "legacy_medium"
    new_sweep = _PROJECT_ROOT / "data" / "raw" / "behavioral" / "sweep_a1a2b1"
    if not legacy.is_dir() or not new_sweep.is_dir():
        pytest.skip("curated behavioral trees are not present")

    fig2 = _load_fig2()
    fig2.OLD_RESULTS = legacy
    fig2.NEW_SWEEP = new_sweep
    paths = fig2.paths_b2("darts_no_incentive")
    assert len(paths) == 10
    cell = fig2.load_eval_cell(paths)
    assert cell is not None
    assert cell.n_seeds == 10
