import os

import pytest
import torch

from dinov2 import distributed


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("SLURM_") or name in distributed._TORCH_DISTRIBUTED_ENV_VARS:
            monkeypatch.delenv(name)


def slurm_step(monkeypatch):
    for key, value in {
        "JOB_ID": "841",
        "STEP_NODELIST": "gpu[002-004,006]",
        "JOB_NODELIST": "gpu[001-008]",
        "STEP_NUM_TASKS": "14",
        "STEP_TASKS_PER_NODE": "4(x3),2",
        "NODEID": "3",
        "PROCID": "13",
        "LOCALID": "1",
    }.items():
        monkeypatch.setenv("SLURM_" + key, value)


def test_direct_srun_uses_step_layout(monkeypatch):
    slurm_step(monkeypatch)
    monkeypatch.setenv("MASTER_PORT", "32123")
    env = distributed._TorchDistributedEnvironment().export(overwrite=False)
    assert (env.rank, env.world_size, env.local_rank, env.local_world_size) == (13, 14, 1, 2)
    assert (env.master_addr, env.master_port) == ("gpu002", 32123)
    assert os.environ["RANK"] == "13"


@pytest.mark.parametrize("nodes,first", [
    ("gpu02", "gpu02"),
    ("gpu02,gpu03", "gpu02"),
    ("r[1-2]n[004,008]", "r1n004"),
])
def test_hostlist(nodes, first):
    assert distributed._first_slurm_node(nodes) == first


def test_torchrun_takes_precedence(monkeypatch):
    slurm_step(monkeypatch)
    preset = dict(MASTER_ADDR="launch", MASTER_PORT="30012", RANK="2",
                  WORLD_SIZE="3", LOCAL_RANK="2", LOCAL_WORLD_SIZE="3")
    for key, value in preset.items():
        monkeypatch.setenv(key, value)
    env = distributed._TorchDistributedEnvironment().export(overwrite=False)
    assert (env.master_addr, env.master_port) == ("launch", 30012)
    assert (env.rank, env.world_size, env.local_rank, env.local_world_size) == (2, 3, 2, 3)


def test_allocation_without_task_uses_local_mode(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "124")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    env = distributed._TorchDistributedEnvironment()
    assert (env.rank, env.world_size) == (0, 1)
