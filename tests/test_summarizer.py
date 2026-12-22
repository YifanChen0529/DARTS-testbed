"""Fixture-driven tests for scripts/summarize_sweep.py conv-window aggregation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_summarizer(results_dir: Path, out_dir: Path) -> None:
    cmd = [
        sys.executable,
        str(_PROJECT_ROOT / "scripts" / "summarize_sweep.py"),
        "--results_dir",
        str(results_dir),
        "--out_dir",
        str(out_dir),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    rc = subprocess.call(cmd, cwd=str(_PROJECT_ROOT), env=env)
    assert rc == 0, "summarize_sweep.py failed"


def test_summarize_sweep_conv_window_ignores_post_5000_and_last_row(tmp_path: Path):
    """Table III must use mean({4500, 5000}), not the last CSV row."""
    cell_dir = tmp_path / "exp_1" / "B1" / "medium"
    cell_dir.mkdir(parents=True)
    log_path = cell_dir / "darts_log.csv"

    # Padded headers; conv-window mean is 0.10. Last row and the post-5000
    # continuation must not affect the published Table III quantity.
    log_path.write_text(
        " episode , task_miss_rate , rt_bound_violations , max_rt_ms , "
        "A1_crash_rate , A2_crash_rate , A3_crash_rate , A4_crash_rate \n"
        "4000, 0.50, 2.0, 1000.0, 0.1, 0.0, 0.0, 0.0\n"
        "4500, 0.08, 0.0, 900.0, 0.0, 0.0, 0.0, 0.0\n"
        "5000, 0.12, 0.0, N/A, 0.0, 0.0, 0.0, 0.0\n"
        "20000, 0.90, 4.0, 3000.0, 1.0, 0.0, 0.0, 0.0\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    _run_summarizer(tmp_path, out_dir)

    per_cell = out_dir / "sweep_summary_per_cell.csv"
    assert per_cell.is_file()
    df = pd.read_csv(per_cell)
    assert len(df) == 1

    row = df.iloc[0]
    assert row["method"] == "darts"
    assert row["benchmark"] == "B1"
    assert row["stress"] == "medium"
    assert int(row["seed"]) == 100  # exp_1 → seed = 1 * 100
    assert int(row["last_ep"]) == 5000
    assert float(row["task_miss_rate"]) == pytest.approx(0.10)
    assert float(row["rt_bound_violations"]) == pytest.approx(0.0)
    assert float(row["max_rt_ms"]) == pytest.approx(900.0)
    assert float(row["A1_crash"]) == pytest.approx(0.0)
    assert float(row["A2_crash"]) == pytest.approx(0.0)
    assert float(row["A3_crash"]) == pytest.approx(0.0)
    assert float(row["A4_crash"]) == pytest.approx(0.0)


def test_summarize_sweep_matches_packaged_table_iii_darts_light(tmp_path: Path):
    """Documented make tab3 path must reproduce the verified B1/light DARTS cell."""
    results_dir = _PROJECT_ROOT / "data" / "raw" / "behavioral" / "sweep_d1"
    if not results_dir.is_dir():
        pytest.skip("curated sweep_d1 tree is not present")

    out_dir = tmp_path / "tab3"
    _run_summarizer(results_dir, out_dir)

    agg = pd.read_csv(out_dir / "sweep_summary_aggregated.csv")
    row = agg[
        (agg["benchmark"] == "B1")
        & (agg["stress"] == "light")
        & (agg["method"] == "darts")
    ]
    assert len(row) == 1
    assert int(row.iloc[0]["n"]) == 10
    assert float(row.iloc[0]["miss_mean"]) == pytest.approx(0.005)
