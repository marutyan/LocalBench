"""llama-server の起動コマンドと、速度ベンチの測定条件の組み立てを確かめる。"""

from localbench.benches.speed import plan_points
from localbench.engines.llamacpp import build_command


def test_build_command_flags_values_and_omissions():
    cmd = build_command(
        "/bin/llama-server",
        "/m.gguf",
        "127.0.0.1",
        18080,
        {
            "n-gpu-layers": 999,
            "kv-unified": True,
            "mmap": False,
            "tensor-split": None,
            "override-tensor": ["a=CPU", "b=CPU"],
        },
    )
    assert cmd[:7] == ["/bin/llama-server", "--model", "/m.gguf", "--host", "127.0.0.1", "--port", "18080"]
    assert cmd[cmd.index("--n-gpu-layers") + 1] == "999"
    # true はフラグだけ、false と null は出さない
    assert "--kv-unified" in cmd
    assert "--mmap" not in cmd and "--tensor-split" not in cmd
    # リスト値は同じオプションを繰り返す
    assert cmd[-4:] == ["--override-tensor", "a=CPU", "--override-tensor", "b=CPU"]


def _plan(ctx: int, parallel: int, unified: bool):
    bench = {"input_tokens": [4096, 32768], "output_tokens": 256, "concurrency": [1, 4]}
    args = {"ctx-size": ctx, "parallel": parallel, "kv-unified": unified}
    return {(p.input_tokens, p.concurrency): p.skip_reason for p in plan_points(bench, args)}


def test_plan_points_unified_kv_counts_all_concurrent_requests():
    plan = _plan(ctx=36864, parallel=4, unified=True)
    assert plan[(4096, 4)] is None
    assert plan[(32768, 1)] is None
    # 4 × (32768 + 256) は共有KV 36864 に収まらない
    assert plan[(32768, 4)] is not None


def test_plan_points_per_slot_limit_without_unified_kv():
    plan = _plan(ctx=36864, parallel=4, unified=False)
    # 1スロットは 36864 / 4 = 9216 トークン
    assert plan[(4096, 1)] is None
    assert plan[(32768, 1)] is not None


def test_plan_points_concurrency_above_parallel_is_skipped():
    plan = _plan(ctx=65536, parallel=1, unified=True)
    assert plan[(4096, 4)] is not None


def test_server_profile_must_target_the_selected_weights():
    import pytest
    from omegaconf import OmegaConf

    from localbench.cli import _check_server_fits_weights

    cfg = OmegaConf.create({"weights": {"id": "a"}, "server": {"id": "s", "for_weights": ["b"]}})
    with pytest.raises(ValueError):
        _check_server_fits_weights(cfg)
    cfg.server.for_weights = None
    _check_server_fits_weights(cfg)
