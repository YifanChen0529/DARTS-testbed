"""Regression: restarted runs must not append onto a previous trajectory CSV."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from alg.run_logs import reset_run_logs


def test_reset_run_logs_removes_append_mode_csvs_only(tmp_path: Path) -> None:
    log_dir = tmp_path / "exp"
    log_dir.mkdir()
    stale = log_dir / "darts_log.csv"
    stale.write_text("episode,task_miss_rate\n10,0.5\n20,0.0\n", encoding="utf-8")
    (log_dir / "subround_log.csv").write_text("job_id\nA\n", encoding="utf-8")
    (log_dir / "release_log.csv").write_text("instance_id\nA#0\n", encoding="utf-8")
    keep = log_dir / "config.json"
    keep.write_text("{}", encoding="utf-8")
    ckpt = log_dir / "agent_1_ep10.pth"
    ckpt.write_bytes(b"ckpt")

    reset_run_logs(str(log_dir))

    assert not stale.exists()
    assert not (log_dir / "subround_log.csv").exists()
    assert not (log_dir / "release_log.csv").exists()
    assert keep.exists()
    assert ckpt.exists()


def test_reset_run_logs_rejects_path_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="basename"):
        reset_run_logs(str(tmp_path), names=["../outside.csv"])


def test_train_darts_retry_does_not_duplicate_episode_rows(tmp_path: Path) -> None:
    """A second run with the same exp_name must replace, not append, the CSV."""
    pytest.importorskip("torch", reason="train_darts requires torch")
    results_dir = tmp_path / "results"
    cmd = [
        sys.executable,
        str(_PROJECT_ROOT / "alg" / "train_darts.py"),
        "--workload",
        "B1_CDR",
        "--random_seed",
        "0",
        "--num_episodes",
        "4",
        "--save_interval",
        "2",
        "--eval_episodes",
        "1",
        "--bilevel_mode",
        "fixed_eta",
        "--global_deadline_ms",
        "150000",
        "--max_episode_steps",
        "200",
        "--exp_name",
        "retry_reset",
        "--results_dir",
        str(results_dir),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    log_csv = results_dir / "retry_reset" / "darts_log.csv"

    for _ in range(2):
        proc = subprocess.run(
            cmd,
            cwd=str(_PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr

    df = pd.read_csv(log_csv)
    df.columns = df.columns.str.strip()
    assert list(df["episode"]) == [2, 4]
    assert len(df) == 2
