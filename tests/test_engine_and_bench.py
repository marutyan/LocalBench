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

    from localbench.preflight import check_server_fits_weights

    cfg = OmegaConf.create({"weights": {"id": "a"}, "server": {"id": "s", "for_weights": ["b"]}})
    with pytest.raises(ValueError):
        check_server_fits_weights(cfg)
    cfg.server.for_weights = None
    check_server_fits_weights(cfg)


def _accuracy_inputs():
    outputs = {
        "cases": [
            # 1回目で通った文、再試行の末に通った文、再試行を使い切って失敗した文
            {"case_id": "c1", "annotation": {"payload": {}, "attempts": [{"elapsed_seconds": 1.0}]}},
            {"case_id": "c2", "annotation": {"payload": {}, "attempts": [{"elapsed_seconds": 1.0}] * 2}},
            {"case_id": "c3", "annotation": {"payload": None, "attempts": [{"elapsed_seconds": 2.0}] * 3}},
        ]
    }

    def tally(passed, total, critical=0):
        return {"passed": passed, "total": total, "critical_failures": critical}

    report = {
        "summary": {
            "checks": tally(16, 20, 1),
            "by_target": {"translation": tally(10, 10), "literal": tally(3, 4), "annotation": tally(3, 6, 1)},
            "cases": {"translation_missing": 0},
        },
        "cases": [
            {"case_id": "c3", "checks": [{"id": "k1", "target": "annotation", "severity": "critical", "passed": False}]}
        ],
    }
    return outputs, report


def test_summarize_accuracy_scores_and_counts_json_failures():
    from localbench.benches.paperapp import summarize_accuracy

    metrics = summarize_accuracy(*_accuracy_inputs(), elapsed_s=30.0)
    assert metrics["score"] == 80.0
    assert (metrics["points"], metrics["max_points"], metrics["error_rate"]) == (16, 20, 0.2)
    assert metrics["critical_failures"] == 1
    assert metrics["json_failures"] == 1
    assert metrics["annotation_retries"] == 3
    # 和訳（PLaMo）を除いた直訳と注釈だけの得点: 6 / 10
    assert metrics["llm_score"] == 60.0
    assert metrics["s_per_sentence"] == 10.0
    assert metrics["llm_s_per_sentence"] == round((1 + 2 + 6) / 3, 3)
    assert metrics["failed_checks"] == [
        {"case_id": "c3", "check_id": "k1", "target": "annotation", "severity": "critical"}
    ]


def test_summarize_paperbot_scores_post_ready_share():
    from localbench.benches.paperbot import summarize_paperbot

    def case(post_ready, first_pass, calls, error=None):
        return {
            "post_ready": post_ready,
            "schema_valid": post_ready,
            "first_pass_schema_valid": first_pass,
            "generation_calls": calls,
            "error": error,
        }

    result = {"cases": [case(True, True, 1), case(True, False, 2), case(False, False, 4, "RuntimeError")]}
    metrics = summarize_paperbot(result, elapsed_s=9.0)
    assert metrics["score"] == round(100 * 2 / 3, 2)
    assert (metrics["papers"], metrics["post_ready"], metrics["first_pass_schema_valid"]) == (3, 2, 1)
    assert metrics["generation_calls"] == 7
    assert metrics["errors"] == {"RuntimeError": 1}
    assert metrics["s_per_paper"] == 3.0


def test_refuse_dotenv_finds_secret_files_in_parents(tmp_path):
    import pytest

    from localbench.benches.paperbot import refuse_dotenv

    start = tmp_path / "copy" / "src" / "paperbot"
    start.mkdir(parents=True)
    refuse_dotenv(start)
    (tmp_path / ".env").write_text("")
    with pytest.raises(RuntimeError):
        refuse_dotenv(start)


def test_export_tree_takes_only_committed_files(tmp_path):
    import subprocess

    from localbench.benches.paperbot import export_tree

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init", "-q")
    (repo / "a.txt").write_text("committed")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "init")
    (repo / "a.txt").write_text("uncommitted")
    (repo / "untracked.txt").write_text("x")
    export_tree(repo, "HEAD", tmp_path / "out")
    assert (tmp_path / "out" / "a.txt").read_text() == "committed"
    assert not (tmp_path / "out" / "untracked.txt").exists()


def test_paperbot_driver_blocks_posting_modules():
    import pytest

    from localbench.benches.paperbot_driver import _BlockPostingModules

    finder = _BlockPostingModules()
    for name in ("paperbot.slack_post", "paperbot.state", "paperbot.main"):
        with pytest.raises(ImportError):
            finder.find_spec(name)
    assert finder.find_spec("paperbot.generate") is None


def test_build_bench_selects_usage_benches(tmp_path):
    from localbench.benches import build_bench
    from localbench.benches.paperapp import PaperappAccuracyBench
    from localbench.benches.paperbot import PaperbotDryRunBench

    assert isinstance(
        build_bench({"kind": "paperapp_accuracy", "paperapp_dir": "/x"}, {}, tmp_path), PaperappAccuracyBench
    )
    assert isinstance(build_bench({"kind": "paperbot_dryrun", "paperbot_dir": "/x"}, {}, tmp_path), PaperbotDryRunBench)


def test_basalt_profile_start_and_health(tmp_path, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock, call

    import httpx
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    from localbench.engines import build_server
    from localbench.engines.basalt import BasaltServer

    filename = "Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt"
    model = f"/home/emma/PrivateDev/models/basalt-muse15/{filename}"
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "conf"), version_base=None):
        cfg = compose("config", overrides=[
            "weights=muse_glimmer_1_5_30b_basalt_stq300",
            "server=muse_glimmer_1_5_30b/muse15_basalt_stq300_gpu0_128k",
            f"weights.path={model}",
        ])
    assert cfg.weights.base_model.id == "muse-glimmer-1.5-30b"
    assert cfg.weights.files == [filename]
    assert cfg.server.for_weights == [cfg.weights.id]
    assert cfg.server.status == "candidate"
    assert cfg.server.engine.id == "basalt-v0.11.0"
    assert cfg.server.engine.port == 0
    cfg.server.engine.port = 18080

    with open_dict(cfg.server.args):
        cfg.server.args.update({"flag": True, "disabled": False, "absent": None})
    server = build_server(cfg.server, cfg.weights.path, tmp_path / "server.log")
    assert isinstance(server, BasaltServer)
    popen = Mock()
    popen.return_value.poll.return_value = None
    health = Mock(side_effect=[
        httpx.ConnectError("起動中"),
        httpx.Response(503, json={"loaded": True}),
        httpx.Response(200, text="起動中"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"loaded": False}),
        httpx.Response(200, json={"loaded": "true"}),
        httpx.Response(200, json={"loaded": True}),
    ])
    monkeypatch.setattr("subprocess.Popen", popen)
    monkeypatch.setattr("httpx.get", health)
    monkeypatch.setattr("time.sleep", Mock())
    monkeypatch.setattr("localbench.hostinfo.gpu_memory_used_mib", lambda: {})
    monkeypatch.setattr(server, "_peak_rss_mib", lambda: 42)
    server.start()
    assert health.call_args_list == [call("http://127.0.0.1:18080/health", timeout=2)] * 7
    assert popen.call_args.args[0] == [
        "/home/emma/PrivateDev/LocalOps/.local_tools/basalt/bin/basalt", "serve", model,
        "--host", "127.0.0.1", "--port", "18080", "--gpu", "0", "--kv", "int8",
        "--max-context", "131072", "--spec", "16", "--vision", "dynamic", "--vram-reserve-mib", "300",
        "--reasoning-budget-tokens", "20000", "--alias", "local", "--flag",
    ]
    env = popen.call_args.kwargs["env"]
    assert env["LD_LIBRARY_PATH"] == "/home/emma/PrivateDev/cuda-13.0/lib64"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    server.stop()
    popen.return_value.terminate.assert_called_once()
    assert server.stats()["peak_rss_mib"] == 42


def test_basalt_context_and_parallel_limits():
    from localbench.harness.check import context_window

    args = {"max-context": 8192, "max-running": 2}
    bench = {"input_tokens": [3840, 3841], "output_tokens": 256, "concurrency": [2, 3]}
    assert context_window(args) == 4096
    assert [p.skip_reason is None for p in plan_points(bench, args)] == [True, False, False, False]
    assert context_window({**args, "ctx-size": 2048, "parallel": 1}) == 2048
    assert context_window({**args, "kv-unified": True}) == 8192


def test_basalt_main_profiles(tmp_path):
    from localbench.engines import build_server
    from localbench.harness.check import context_window, load_config

    for quant, profile, suffix in [
        ("300", "main_stq300_gpu0_128k", "3.00bpw-Attn3.50"),
        ("350", "stq350_gpu0_128k_auto", "3.50bpw-Attn4.00"),
    ]:
        cfg = load_config([
            f"weights=muse_glimmer_1_5_30b_basalt_stq{quant}",
            f"server=muse_glimmer_1_5_30b/muse15_basalt_{profile}",
        ])
        assert cfg.server.for_weights == [cfg.weights.id]
        assert cfg.weights.files == [f"Muse-Glimmer-1.5-30B-STQ-{suffix}.basalt"]
        assert cfg.server.engine.id == "basalt-main-20261226"
        cfg.server.engine.port = 18080
        cmd = build_server(cfg.server, cfg.weights.path, tmp_path / "server.log").command()
        assert cmd[:5] == [
            "/home/emma/PrivateDev/LocalOps/.local_tools/basalt-main/bin/basalt",
            "serve", cfg.weights.path, "--python",
            "/home/emma/PrivateDev/LocalOps/.local_tools/basalt/.venv/bin/python",
        ]
        if quant == "350":
            assert cmd[cmd.index("--kv-resident") + 1] == "auto"
        assert context_window(cfg.server.args) == 131072
        bench = {"input_tokens": [4096], "output_tokens": 256, "concurrency": [1, 2]}
        assert [p.skip_reason is None for p in plan_points(bench, cfg.server.args)] == [True, False]


def test_speed_bench_basalt_uses_detokenize_and_chat_completions(tmp_path):
    import json
    from contextlib import contextmanager
    from unittest.mock import Mock

    import httpx

    from localbench.benches import build_bench
    from localbench.benches.speed import SpeedBench

    bench_cfg = {
        "kind": "speed",
        "input_tokens": [8],
        "output_tokens": 4,
        "concurrency": [1],
        "repeats": 1,
        "warmup_requests": 0,
        "request_timeout_s": 10,
    }
    bench = build_bench(bench_cfg, {"max-context": 4096, "alias": "local"}, tmp_path, engine_kind="basalt")
    assert isinstance(bench, SpeedBench)

    def fake_post(url: str, json: dict):
        res = Mock()
        res.raise_for_status.return_value = res
        if url == "/tokenize":
            res.json.return_value = {"tokens": [1, 2, 3, 4]}
        elif url == "/detokenize":
            assert len(json["tokens"]) == 8
            res.json.return_value = {"content": "hello world"}
        else:
            raise AssertionError(f"unexpected post: {url}")
        return res

    sse_lines = [
        "data: {\"choices\": [{\"delta\": {\"content\": \"Hi\"}}]}",
        "data: "
        + json.dumps(
            {
                "choices": [{"delta": {}}],
                "timings": {
                    "prompt_n": 20,
                    "prompt_per_second": 3000.0,
                    "predicted_n": 4,
                    "predicted_per_second": 250.5,
                },
            }
        ),
        "data: [DONE]",
    ]

    @contextmanager
    def fake_stream(method: str, url: str, json: dict):
        assert method == "POST"
        assert url == "/v1/chat/completions"
        assert json["model"] == "local"
        assert json["reasoning_effort"] == "none"
        res = Mock()
        res.raise_for_status.return_value = res
        res.iter_lines.return_value = iter(sse_lines)
        yield res

    client = Mock(spec=httpx.Client)
    client.post.side_effect = fake_post
    client.stream.side_effect = fake_stream
    result = bench._request(client, [1, 2, 3, 4, 5, 6, 7, 8])
    assert result["prompt_n"] == 20
    assert result["prompt_tps"] == 3000.0
    assert result["predicted_n"] == 4
    assert result["decode_tps"] == 250.5
    assert result["ttft_s"] is not None
