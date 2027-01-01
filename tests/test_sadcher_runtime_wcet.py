"""SADCHER must execute the same runtime WCETs as DARTS/CEA-EDF.

``cfg.task_wcets`` only defines B1/B3 keys A-D. A cfg lookup therefore
falls back to 20 s on B2 (Pk/Hf/Dr/Cf) and B4 (J1..J4), so those jobs
run the wrong duration even though ``DAGGraph.from_workload`` already
carries the WCETs the rest of the stack uses.
"""

from __future__ import annotations

import dataclasses
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pytest

pytest.importorskip("torch", reason="SADCHER baseline imports torch")

import torch

from alg.baseline_sadcher import _build_task_features, runtime_task_wcet_ms, run_sadcher_episode
from alg.config_sadcher import SADCHER_CONFIG
from alg.sadcher_agent import SadcherAgent, SadcherRewardNet
from envs.dag_task import DAGGraph
from envs.simulation_env import LocalDAGTracker
from envs.turtlebot3_spatial_env import TurtleBot3Env
from envs.workloads import get_workload


def _dag_for(workload_id: str) -> tuple[SADCHER_CONFIG, DAGGraph]:
    cfg = dataclasses.replace(SADCHER_CONFIG(), workload_id=workload_id)
    dag = DAGGraph.from_workload(get_workload(workload_id), cfg)
    return cfg, dag


def test_runtime_wcet_matches_dag_on_b2_and_b4():
    for workload_id, expected in (
        ("B2_LML", {"Pk": 12000.0, "Hf": 18000.0, "Dr": 18000.0, "Cf": 12000.0}),
        ("B4_DEM", {"J1": 18000.0, "J2": 18000.0, "J3": 18000.0, "J4": 18000.0}),
    ):
        cfg, dag = _dag_for(workload_id)
        for nid, wcet in expected.items():
            assert dag.nodes[nid].wcet == wcet
            assert runtime_task_wcet_ms(nid, dag=dag, cfg=cfg) == wcet
            # The pre-fix cfg lookup misses these ids and returns 20 s.
            assert cfg.task_wcets.get(nid, 20000.0) == 20000.0


def test_runtime_wcet_keeps_b1_and_b3_merge():
    cfg_b1, dag_b1 = _dag_for("B1_CDR")
    assert runtime_task_wcet_ms("A", dag=dag_b1, cfg=cfg_b1) == 15000.0
    assert runtime_task_wcet_ms("D", dag=dag_b1, cfg=cfg_b1) == 30000.0

    cfg_b3, dag_b3 = _dag_for("B3_IQI")
    # B3 runtime merge is locked: from_workload overlays cfg A-D onto B3.
    assert dag_b3.nodes["A"].wcet == 15000.0
    assert runtime_task_wcet_ms("A", dag=dag_b3, cfg=cfg_b3) == 15000.0
    assert get_workload("B3_IQI").task_wcets_ms["A"] == 10000.0


def test_b2_task_features_use_runtime_wcet_not_20s_fallback():
    cfg, dag = _dag_for("B2_LML")
    wl = get_workload("B2_LML")
    env = TurtleBot3Env(num_agents=4, cfg=cfg, seed=0, workload=wl)
    env.reset()
    tracker = LocalDAGTracker(dag)
    feats = _build_task_features(env, tracker, cfg, tuple(wl.node_ids), dag=dag)
    max_wcet = max(dag.nodes[nid].wcet for nid in wl.node_ids)
    for j, nid in enumerate(wl.node_ids):
        assert feats[j, 2] == pytest.approx(dag.nodes[nid].wcet / max_wcet)


def test_b2_sadcher_assignment_executes_declared_pk_wcet():
    cfg = dataclasses.replace(
        SADCHER_CONFIG(),
        workload_id="B2_LML",
        max_episode_steps=3,
        global_deadline_ms=240000.0,
    )
    wl = get_workload("B2_LML")
    env = TurtleBot3Env(
        num_agents=cfg.num_agents,
        global_deadline_ms=cfg.global_deadline_ms,
        cfg=cfg,
        seed=0,
        workload=wl,
        enable_rta_fallback=False,
    )
    dag = DAGGraph.from_workload(wl, cfg)
    device = torch.device("cpu")
    net = SadcherRewardNet(cfg, tuple(wl.node_ids), wl.predecessors).to(device)
    agents = []
    for i in range(cfg.num_agents):
        agent = SadcherAgent(f"agent_{i + 1}", cfg)
        agent.dag_tracker = LocalDAGTracker(dag)
        agents.append(agent)

    run_sadcher_episode(
        env, agents, cfg, net, device, tuple(wl.node_ids),
        episode_verbose=False, explore=False, episode_number=1,
    )
    assigned = [job for agent in agents for job in agent.queue]
    assert assigned, "SADCHER should assign the ready B2 source job"
    for job in assigned:
        assert job.wcet == dag.nodes[job.job_id].wcet
        assert job.wcet != 20000.0
        # remaining_work is sampled in [0.7, 1.0] * WCET
        assert 0.7 * job.wcet - 1e-6 <= job.remaining_work_ms <= job.wcet + 1e-6
