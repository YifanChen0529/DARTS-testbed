"""Width-aware reads of mixed 44/59/62/63-column sweep logs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _PROJECT_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from util_csv import WIDTH_HEADERS, read_schema_rows, safe_read_csv, schema_numeric_values


def _row(header: list[str], **overrides: object) -> str:
    values = {name: "0" for name in header}
    values["episode"] = "5000"
    values.update({k: str(v) for k, v in overrides.items()})
    return ",".join(values[name] for name in header)


def test_width_headers_match_declared_widths():
    for width, header in WIDTH_HEADERS.items():
        assert len(header) == width
        assert header[0] == "episode"


def test_59col_row_under_62col_header_keeps_max_t_auc(tmp_path: Path):
    """A 59-col row must not inherit the 62-col header's three cert columns."""
    path = tmp_path / "darts_log.csv"
    header62 = WIDTH_HEADERS[62]
    header59 = WIDTH_HEADERS[59]
    path.write_text(
        ",".join(header62)
        + "\n"
        + _row(header62, max_t_auc_ms=16.4, mean_A_k=1.33, cert_attempts=160)
        + "\n"
        + _row(header59, max_t_auc_ms=41.08, mean_A_k=1.33)
        + "\n",
        encoding="utf-8",
    )

    pandas_df = safe_read_csv(path)
    assert pandas_df is not None
    shifted = pd.to_numeric(pandas_df["max_t_auc_ms"], errors="coerce")
    assert float(shifted.iloc[-1]) == pytest.approx(1.33)

    rows = read_schema_rows(path)
    assert float(rows[-1]["max_t_auc_ms"]) == pytest.approx(41.08)
    assert schema_numeric_values(path, "max_t_auc_ms") == pytest.approx([16.4, 41.08])


def test_44col_header_keeps_later_59col_timing_rows(tmp_path: Path):
    path = tmp_path / "darts_log.csv"
    header44 = WIDTH_HEADERS[44]
    header59 = WIDTH_HEADERS[59]
    path.write_text(
        ",".join(header44)
        + "\n"
        + _row(header44, task_miss_rate=0.1)
        + "\n"
        + _row(header59, max_t_auc_ms=42.17, mean_A_k=1.33)
        + "\n",
        encoding="utf-8",
    )

    pandas_df = safe_read_csv(path)
    assert pandas_df is not None
    assert "max_t_auc_ms" not in pandas_df.columns
    assert schema_numeric_values(path, "max_t_auc_ms") == pytest.approx([42.17])


def test_shipped_b1_medium_seed1_conv_timing_is_not_mean_a_k():
    path = (
        _PROJECT_ROOT
        / "data/raw/behavioral/sweep_a1a2b1/exp_1/B1/medium/darts_log.csv"
    )
    if not path.exists():
        pytest.skip("curated sweep_a1a2b1 logs are not present")

    last_by_ep = {}
    for row in read_schema_rows(path):
        if "max_t_auc_ms" not in row:
            continue
        ep = int(float(str(row["episode"]).strip()))
        last_by_ep[ep] = float(row["max_t_auc_ms"])
    assert last_by_ep[4500] > 20.0
    assert last_by_ep[5000] > 20.0
    assert last_by_ep[4500] != pytest.approx(1.3333333333333335)


def test_fig2_b1_medium_p99_uses_recovered_timing(tmp_path: Path):
    sweep = _PROJECT_ROOT / "data/raw/behavioral/sweep_a1a2b1"
    legacy = _PROJECT_ROOT / "data/raw/behavioral/legacy_medium"
    if not sweep.exists():
        pytest.skip("curated sweep_a1a2b1 logs are not present")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(_PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPTS / "fig2_generalization_scaling.py"),
            "--new_sweep_dir",
            str(sweep),
            "--old_results_dir",
            str(legacy),
            "--out_dir",
            str(tmp_path),
        ],
        cwd=str(_PROJECT_ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "n=4: P99=15.68 ms" not in proc.stdout
    assert "n=4: P99=40.98 ms" in proc.stdout
    assert "n=2: P99=23.51 ms" in proc.stdout
    assert "P99 non-monotone" not in proc.stdout
