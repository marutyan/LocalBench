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
