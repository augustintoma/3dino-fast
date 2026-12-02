import os

import pytest
import torch

from dinov2 import distributed


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("SLURM_") or name in distributed._TORCH_DISTRIBUTED_ENV_VARS:
            monkeypatch.delenv(name)
    yield
    # export() writes the variables of the process group to os.environ itself, so monkeypatch does not remove
    # them: left there, they would be the environment of every test that runs after this one
    for name in distributed._TORCH_DISTRIBUTED_ENV_VARS:
        os.environ.pop(name, None)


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


# what Slurm sets for the batch script itself: it has a task number, and the task count of the allocation
BATCH_SCRIPT = {"JOB_ID": "841", "PROCID": "0", "LOCALID": "0", "NODEID": "0", "JOB_NODELIST": "gpu01"}


@pytest.mark.parametrize(
    "variables",
    [
        BATCH_SCRIPT,  # sbatch --gres=gpu:1, no --ntasks
        {**BATCH_SCRIPT, "NTASKS": "8", "TASKS_PER_NODE": "8"},  # sbatch --ntasks=8, cores asked for as tasks
        {**BATCH_SCRIPT, "NTASKS": "8", "JOB_NODELIST": "gpu[01-02]", "TASKS_PER_NODE": "4(x2)"},
        {**BATCH_SCRIPT, "STEP_ID": "0", "STEP_NUM_TASKS": "1", "STEP_NODELIST": "gpu01"},  # srun -n1 python ...
        # python typed into the shell of srun -n4 --pty bash
        {**BATCH_SCRIPT, "STEP_ID": "0", "STEP_NUM_TASKS": "4", "STEP_NODELIST": "gpu01", "PTY_PORT": "40123"},
    ],
)
def test_a_single_process_inside_a_slurm_job_is_not_a_task_of_a_group(monkeypatch, variables):
    for key, value in variables.items():
        monkeypatch.setenv("SLURM_" + key, value)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    env = distributed._TorchDistributedEnvironment()
    assert (env.rank, env.world_size, env.local_rank, env.local_world_size) == (0, 1, 0, 1)
    assert env.master_addr == "127.0.0.1" and not env.slurm_task


def test_two_single_process_runs_of_one_job_do_not_share_a_port(monkeypatch):
    for key, value in {**BATCH_SCRIPT, "STEP_NUM_TASKS": "1"}.items():
        monkeypatch.setenv("SLURM_" + key, value)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    ports = iter([40001, 40002])
    monkeypatch.setattr(distributed, "_get_available_port", lambda: next(ports))
    first, second = distributed._TorchDistributedEnvironment(), distributed._TorchDistributedEnvironment()
    assert (first.master_port, second.master_port) == (40001, 40002)


def test_tasks_of_a_step_agree_on_a_port_and_steps_of_a_job_differ(monkeypatch):
    slurm_step(monkeypatch)

    def port(step, task):
        monkeypatch.setenv("SLURM_STEP_ID", step)
        monkeypatch.setenv("SLURM_PROCID", task)
        return distributed._TorchDistributedEnvironment().master_port

    assert port("0", "12") == port("0", "13")
    assert port("0", "13") != port("1", "13")
