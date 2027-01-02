"""SADCHER must not assign jobs to crash-stopped agents (battery < e_safe)."""
from __future__ import annotations

import dataclasses
import os
import random
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="SADCHER baseline requires torch")

from alg.baseline_sadcher import run_sadcher_episode
from alg.config_sadcher import SADCHER_CONFIG
from alg.sadcher_agent import SadcherAgent, SadcherRewardNet
from alg.stress_profiles import get_stress_profile
from envs.turtlebot3_spatial_env import TurtleBot3Env
from envs.workloads import get_workload


def test_sadcher_does_not_reassign_job_to_crash_stopped_agent():
    """Live trigger: B1 energy_b02, seed 2, episode 0.

    Agent 1 is assigned D at 77s, later drops below e_safe, heartbeat recovery
    returns D to READY, and the unfixed matcher handed D back to the crashed
    agent at 136s with battery 0.0486 Wh. The sink then missed.
    """
    torch.manual_seed(2)
    np.random.seed(2)
    random.seed(2)

    profile = get_stress_profile("B1_CDR", "energy_b02")
    cfg = dataclasses.replace(
        SADCHER_CONFIG(),
        workload_id="B1_CDR",
        global_deadline_ms=profile["global_deadline_ms"],
        battery_capacities_wh=list(profile["battery_capacities_wh"]),
        max_episode_steps=profile["max_episode_steps"],
        max_work_ms=profile["max_work_ms"],
        random_seed=2,
    )
    workload = get_workload("B1_CDR")
    env = TurtleBot3Env(
        num_agents=4,
        global_deadline_ms=cfg.global_deadline_ms,
        cfg=cfg,
        seed=2,
        workload=workload,
        enable_rta_fallback=False,
    )
    reward_net = SadcherRewardNet(cfg, tuple(workload.node_ids), workload.predecessors)
    agents = [SadcherAgent(f"agent_{i + 1}", cfg=cfg) for i in range(4)]

    post_crash_assigns = []
    original_assign = SadcherAgent.assign_task

    def _tracking_assign(self, node_id, budget_ms, wcet_ms=None, absolute_deadline_ms=None):
        idx = int(self.agent_id.split("_")[1]) - 1
        battery_wh = env._battery_wh[idx]
        if battery_wh < cfg.e_safe_wh:
            post_crash_assigns.append(
                (env.clock_ms, idx, node_id, battery_wh)
            )
        return original_assign(
            self,
            node_id,
            budget_ms,
            wcet_ms=wcet_ms,
            absolute_deadline_ms=absolute_deadline_ms,
        )

    SadcherAgent.assign_task = _tracking_assign
    try:
        _rewards, _energy, info, died, _viol, _traj = run_sadcher_episode(
            env,
            agents,
            cfg,
            reward_net,
            torch.device("cpu"),
            tuple(workload.node_ids),
            episode_verbose=False,
            explore=False,
            episode_number=0,
        )
    finally:
        SadcherAgent.assign_task = original_assign

    assert died[0] is True
    assert post_crash_assigns == []
    # Crash-stop recovery must hand D to a live agent rather than pinning the
    # sink on the depleted robot.
    if "D" not in env.completed_tasks_ms:
        holders = [
            i
            for i, agent in enumerate(agents)
            if agent.get_active_job() is not None and agent.get_active_job().job_id == "D"
        ]
        assert holders, "recovered sink D should be assigned to a live agent"
        assert all(env._battery_wh[i] >= cfg.e_safe_wh for i in holders)
    assert info.get("allocation_delays_ms", {}).get("D") is not None
