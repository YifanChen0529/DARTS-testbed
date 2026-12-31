"""Reset append-only experiment logs at the start of a fresh run.

Training and eval entry points always start at episode 1 (or write a single
eval-only row). They do not resume a partial CSV. Leaving a previous log in
place makes the append-mode writers concatenate two independent trajectories
into one file, which silently corrupts sweep copies and demo summaries.
"""

from __future__ import annotations

import os
from typing import Iterable, Sequence

# Logs written in append mode by the simulator entry points.
DEFAULT_RUN_LOGS: Sequence[str] = (
    "darts_log.csv",
    "cea_edf_log.csv",
    "sadcher_log.csv",
    "subround_log.csv",
    "release_log.csv",
)


def reset_run_logs(
    log_dir: str,
    names: Iterable[str] = DEFAULT_RUN_LOGS,
) -> None:
    """Remove stale append-mode logs from ``log_dir``.

    Only basenames are accepted, so a caller cannot delete files outside the
    experiment workspace. Missing files are ignored. Other artifacts such as
    checkpoints and ``config.json`` are left in place; the entry point rewrites
    ``config.json`` immediately afterwards.
    """
    if not log_dir:
        return
    for name in names:
        if os.path.basename(name) != name or name in ("", ".", ".."):
            raise ValueError(f"log name must be a basename, got {name!r}")
        path = os.path.join(log_dir, name)
        if os.path.isfile(path):
            os.remove(path)
