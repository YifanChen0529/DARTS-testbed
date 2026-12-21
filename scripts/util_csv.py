#!/usr/bin/env python3
"""Lenient CSV reader for DARTS sweep logs.

train_darts.py and the baselines write per-episode rows + occasional
eval-checkpoint rows to the same _log.csv. Column counts may differ
across row types, which crashes pd.read_csv with default settings.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Union
from collections import Counter
import csv
import sys

import pandas as pd

# Mixed-era AE logs keep a single header whose width often differs from later
# appended generations. Parse each data row against the canonical header for
# its own field count so timing columns are not shifted or dropped.
_HEADER_63: List[str] = [
    "episode",
    "A1_total_reward", "A1_remaining_battery_pct",
    "A2_total_reward", "A2_remaining_battery_pct",
    "A3_total_reward", "A3_remaining_battery_pct",
    "A4_total_reward", "A4_remaining_battery_pct",
    "subA_miss_rate", "subA_time",
    "subB_miss_rate", "subB_time",
    "subC_miss_rate", "subC_time",
    "subD_miss_rate", "subD_time",
    "task_miss_rate",
    "task_time",
    "rho_hat",
    "n_full_fidelity",
    "n_total_jobs",
    "rho_sp_A1", "rho_sp_A2", "rho_sp_A3", "rho_sp_A4",
    "omega_A1", "omega_A2", "omega_A3", "omega_A4",
    "A1_crash_rate", "A2_crash_rate", "A3_crash_rate", "A4_crash_rate",
    "subA_rt_ms", "subB_rt_ms", "subC_rt_ms", "subD_rt_ms",
    "max_rt_ms", "max_alloc_delay_ms", "rt_bound_violations",
    "max_t_auc_ms", "mean_t_auc_ms",
    "max_A_k", "mean_A_k",
    "max_delta_auc_ms", "mean_delta_auc_ms",
    "t_auc_Ak1_mean_ms", "t_auc_Ak2_mean_ms",
    "t_auc_Ak3_mean_ms", "t_auc_Ak4plus_mean_ms",
    "n_epochs_Ak1", "n_epochs_Ak2",
    "n_epochs_Ak3", "n_epochs_Ak4plus",
    "n_degradable_fallback", "n_nondegradable_n1", "n_nondegradable_n2", "n_pending",
    "n_miss_n1_drop", "n_miss_n2_fallback_insufficient", "n_miss_n3_unreached",
    "n_miss_full_fidelity_late",
]
_N_MISS_COLS = (
    "n_miss_n1_drop",
    "n_miss_n2_fallback_insufficient",
    "n_miss_n3_unreached",
    "n_miss_full_fidelity_late",
)
_HEADER_59: List[str] = [c for c in _HEADER_63 if c not in _N_MISS_COLS]
_HEADER_62: List[str] = list(_HEADER_59)
_CERT_INSERT = _HEADER_62.index("max_t_auc_ms")
_HEADER_62[_CERT_INSERT:_CERT_INSERT] = [
    "cert_attempts",
    "cert_rejects",
    "cert_reject_rate",
]
_HEADER_44: List[str] = [
    "episode",
    "A1_total_reward", "A1_remaining_battery_pct",
    "A2_total_reward", "A2_remaining_battery_pct",
    "A3_total_reward", "A3_remaining_battery_pct",
    "A4_total_reward", "A4_remaining_battery_pct",
    "subA_miss_rate", "subA_time",
    "subB_miss_rate", "subB_time",
    "subC_miss_rate", "subC_time",
    "subD_miss_rate", "subD_time",
    "task_miss_rate",
    "task_time",
    "rho_hat",
    "n_full_fidelity",
    "n_total_jobs",
    "rho_sp_A1", "rho_sp_A2", "rho_sp_A3", "rho_sp_A4",
    "omega_A1", "omega_A2", "omega_A3", "omega_A4",
    "A1_crash_rate", "A2_crash_rate", "A3_crash_rate", "A4_crash_rate",
    "subA_rt_ms", "subB_rt_ms", "subC_rt_ms", "subD_rt_ms",
    "max_rt_ms", "rt_bound_violations",
    "n_degradable_fallback", "n_nondegradable_n1", "n_nondegradable_n2", "n_pending",
]
WIDTH_HEADERS: Dict[int, List[str]] = {
    44: _HEADER_44,
    59: _HEADER_59,
    62: _HEADER_62,
    63: _HEADER_63,
}


def safe_read_csv(path: Union[str, Path], **kwargs) -> Optional[pd.DataFrame]:
    """Read a CSV tolerantly. Skip rows whose field count differs from the header.

    Returns None on unreadable / missing file. Always passes engine='python'
    and on_bad_lines='skip'. Caller-supplied kwargs override.
    """
    path = Path(path)
    if not path.exists():
        return None
    base_kwargs = dict(engine='python', on_bad_lines='skip')
    base_kwargs.update(kwargs)
    try:
        df = pd.read_csv(path, **base_kwargs)
        return df if not df.empty else None
    except Exception as e:
        sys.stderr.write(f"[safe_read_csv] {path}: {e}\n")
        return None


def read_schema_rows(path: Union[str, Path]) -> List[Dict[str, str]]:
    """Return data rows keyed by the canonical header for each row's width.

    A mixed 44/59/62/63-column log has one header line. ``safe_read_csv`` keeps
    only rows whose width matches that header, and a 59-column row read under a
    62-column header shifts every field from ``max_t_auc_ms`` onward by three
    columns. This reader keys each row by its own width so later timing
    generations remain readable.
    """
    path = Path(path)
    if not path.exists():
        return []
    rows: List[Dict[str, str]] = []
    with open(path, newline="") as fh:
        for raw in csv.reader(fh):
            if not raw or not str(raw[0]).strip():
                continue
            if str(raw[0]).strip().lower() == "episode":
                continue
            header = WIDTH_HEADERS.get(len(raw))
            if header is None:
                continue
            rows.append({name: cell for name, cell in zip(header, raw)})
    return rows


def schema_numeric_values(path: Union[str, Path], col: str) -> List[float]:
    """Finite numeric values of ``col`` from width-aware rows, in file order."""
    vals: List[float] = []
    for row in read_schema_rows(path):
        if col not in row:
            continue
        text = str(row[col]).strip()
        if text in ("", "N/A", "nan", "None"):
            continue
        try:
            vals.append(float(text))
        except ValueError:
            continue
    return vals


def diagnose_field_counts(path: Union[str, Path]) -> dict:
    """Count field-count distribution across all lines of a CSV.

    Useful for one-time inspection of writer-side schema drift.
    Returns: {n_fields: line_count, ...}
    """
    path = Path(path)
    if not path.exists():
        return {}
    counter: Counter = Counter()
    with open(path) as fh:
        for line in fh:
            stripped = line.rstrip('\n').rstrip('\r')
            if not stripped:
                continue
            n = stripped.count(',') + 1
            counter[n] += 1
    return dict(counter)
