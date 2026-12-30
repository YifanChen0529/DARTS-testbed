"""Obstacle geometry and navigation regressions.

A sign error in ``_segments_intersect`` made proper crossings look clear, so
travel envelopes skipped the obstacle penalty and agents could stall on an
obstacle face while a certified job sat on the far side.
"""

from __future__ import annotations

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from envs.turtlebot3_spatial_env import (
    PICK_RADIUS_M,
    TurtleBot3Env,
    _distance,
    _segments_intersect,
)
from envs.workloads import get_workload


def test_segments_intersect_detects_proper_crossing():
    assert _segments_intersect(0.0, 0.0, 2.0, 0.0, 1.0, -1.0, 1.0, 1.0) is True
    assert _segments_intersect(0.0, 0.0, 2.0, 2.0, 0.0, 2.0, 2.0, 0.0) is True
    assert _segments_intersect(0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0) is False


def test_b2_hf_approach_from_south_intersects_default_obstacle():
    env = TurtleBot3Env(num_agents=1, seed=0, workload=get_workload("B2_LML"))
    # South of obstacle (3.0, 3.0, 1.5, 1.5); Hf sits at (4.0, 5.0) on the north side.
    assert env._line_intersects_rect(4.16, 2.35, 4.0, 5.0, 3.0, 3.0, 1.5, 1.5) is True
    assert env._path_blocked((4.16, 2.35), (4.0, 5.0)) is True


def _drive_to(env: TurtleBot3Env, target, steps: int = 400) -> bool:
    for _ in range(steps):
        nx, ny, _moved = env._move_toward_target(0, target)
        env._positions[0] = (nx, ny)
        if _distance((nx, ny), target) <= PICK_RADIUS_M:
            return True
    return False


def test_agent_reaches_target_around_blocking_obstacle():
    env = TurtleBot3Env(num_agents=1, seed=0, workload=get_workload("B2_LML"))
    env.reset(init_positions=[(4.16, 2.35)])
    hf = env.task_locations["Hf"]
    assert _drive_to(env, hf) is True

    env = TurtleBot3Env(num_agents=1, seed=0, workload=get_workload("B1_CDR"))
    env.reset(init_positions=[(2.5, 3.7)])
    assert _drive_to(env, (5.0, 3.7)) is True

    env = TurtleBot3Env(num_agents=1, seed=0, workload=get_workload("B1_CDR"))
    env.reset(init_positions=[(1.5, 8.5)])
    assert _drive_to(env, env.task_locations["D"]) is True
