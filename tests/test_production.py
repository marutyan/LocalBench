"""本番サービスを止めた逆順で必ず戻すことを、systemctl を偽物に替えて確かめる。"""

import subprocess

import pytest

from localbench.production import ProductionPause


class FakeSystemctl:
    def __init__(self, active: set[str], fail_stop: set[str] = frozenset()):
        self.active = set(active)
        self.fail_stop = fail_stop
        self.calls: list[tuple[str, str]] = []

    def __call__(self, cmd, **kwargs):
        action, service = cmd[2], cmd[-1]
        self.calls.append((action, service))
        code = 0
        if action == "is-active":
            code = 0 if service in self.active else 3
        elif action == "stop":
            if service in self.fail_stop:
                code = 1
            else:
                self.active.discard(service)
        elif action == "start":
            self.active.add(service)
        return subprocess.CompletedProcess(cmd, code, stdout="", stderr="")


def _actions(fake, action):
    return [s for a, s in fake.calls if a == action]


def test_stops_only_active_services_and_restarts_in_reverse_order():
    fake = FakeSystemctl(active={"runner", "llm"})
    with ProductionPause(["runner", "worker", "llm"], run=fake):
        assert fake.active == set()
    assert _actions(fake, "stop") == ["runner", "llm"]
    assert _actions(fake, "start") == ["llm", "runner"]
    assert fake.active == {"runner", "llm"}


def test_restarts_even_when_benchmark_raises():
    fake = FakeSystemctl(active={"runner", "llm"})
    with pytest.raises(ValueError), ProductionPause(["runner", "llm"], run=fake):
        raise ValueError("計測失敗")
    assert fake.active == {"runner", "llm"}


def test_failed_stop_restores_already_stopped_services():
    fake = FakeSystemctl(active={"runner", "llm"}, fail_stop={"llm"})
    with pytest.raises(RuntimeError), ProductionPause(["runner", "llm"], run=fake):
        pass
    assert fake.active == {"runner", "llm"}


def test_exclusive_lock_blocks_a_second_holder(tmp_path):
    import fcntl

    from localbench.lock import exclusive

    lock_file = tmp_path / "run.lock"
    with exclusive(lock_file), lock_file.open("a+") as other:
        # 別の持ち主はロックを取れない
        with pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with lock_file.open("a+") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_kept_services_are_neither_stopped_nor_restarted():
    fake = FakeSystemctl(active={"runner", "llm", "plamo"})
    with ProductionPause(["runner", "llm", "plamo"], run=fake, keep=["plamo"]):
        assert fake.active == {"plamo"}
    assert "plamo" not in _actions(fake, "stop") + _actions(fake, "start")
    assert fake.active == {"runner", "llm", "plamo"}


def test_keep_rejects_names_outside_production_services():
    with pytest.raises(ValueError):
        ProductionPause(["runner", "llm"], run=FakeSystemctl(active=set()), keep=["plamo-typo"])


def _kept_cfg(cuda_visible_devices: str, keep: list[str]):
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "host": {"production_service_gpus": {"plamo": ["1"]}},
            "server": {"id": "s", "cuda_visible_devices": cuda_visible_devices},
            "bench": {"keep_services": keep},
        }
    )


def test_kept_service_gpu_must_not_overlap_the_server():
    from localbench.cli import _check_kept_services_gpus

    _check_kept_services_gpus(_kept_cfg("0", ["plamo"]))
    _check_kept_services_gpus(_kept_cfg("1", []))
    with pytest.raises(ValueError):
        _check_kept_services_gpus(_kept_cfg("0,1", ["plamo"]))
    # GPU の分からないサービスは、重ならないと確かめられないので止める
    with pytest.raises(ValueError):
        _check_kept_services_gpus(_kept_cfg("0", ["unknown"]))
