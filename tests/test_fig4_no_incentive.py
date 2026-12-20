"""Fig. 6 / recovered Table V must plot NoIncentive from measured logs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SWEEP = _PROJECT_ROOT / "data" / "raw" / "behavioral" / "sweep_a1a2b1"

# Pre-fix Fig. 6 substituted these handoff estimates for the NoIncentive row.
_OLD_FALLBACK_N3 = (0.04, 0.13, 0.28)
_OLD_FALLBACK_FF = (0.96, 0.87, 0.72)


def _recover_table(out_md: Path) -> str:
    proc = subprocess.run(
        [
            sys.executable,
            str(_PROJECT_ROOT / "scripts" / "recover_63col.py"),
            "--new_sweep_dir",
            str(_SWEEP),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out_md.write_text(proc.stdout, encoding="utf-8")
    return proc.stdout


def test_recover_63col_emits_no_incentive_rows(tmp_path: Path):
    text = _recover_table(tmp_path / "recovered_n3_ffl.md")
    for stress in ("light", "medium", "heavy"):
        assert f"| {stress} | darts_no_incentive |" in text


def test_fig4_uses_measured_no_incentive_not_fallback(tmp_path: Path):
    sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))
    import fig4_d1_heatmap as fig4

    md_path = tmp_path / "recovered_n3_ffl.md"
    _recover_table(md_path)
    parsed = fig4._parse_md_table(md_path)
    assert parsed is not None
    n3, ff = parsed
    noinc = fig4.METHODS.index("darts_no_incentive")

    for j, (fallback_n3, fallback_ff) in enumerate(zip(_OLD_FALLBACK_N3, _OLD_FALLBACK_FF)):
        assert np.isfinite(n3[noinc, j])
        assert np.isfinite(ff[noinc, j])
        assert n3[noinc, j] != pytest.approx(fallback_n3)
        assert ff[noinc, j] != pytest.approx(fallback_ff)

    # Heavy NoIncentive miss rate in the shipped conv-window Table III grid is
    # 0.175; recovered all-63-col aggregation is nearby and far from 0.28 N3.
    assert n3[noinc, 2] < 0.25
    assert ff[noinc, 2] > 0.75


def test_fig4_fails_closed_when_no_incentive_rows_missing(tmp_path: Path):
    sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))
    import fig4_d1_heatmap as fig4

    committed = (_PROJECT_ROOT / "recovered_n3_ffl.md").read_text(encoding="utf-8")
    assert "darts_no_incentive" not in committed
    md_path = tmp_path / "incomplete.md"
    md_path.write_text(committed, encoding="utf-8")
    assert fig4._parse_md_table(md_path) is None

    fig4.MD_PATH = md_path
    with pytest.raises(SystemExit, match="Refusing to plot hardcoded estimates"):
        fig4._load_matrices()
