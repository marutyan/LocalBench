"""ManimBench の実行役の部品（使用量の集計、成果物の検査、TTS の工程、Drive への転送の判断、記録）を確かめる。

外部のプロセス（llama-server、claude、TTS、描画、rclone）は偽物に差し替える。
"""

import json
import stat
import subprocess
from pathlib import Path

from localbench.harness import adapters
from localbench.manimbench import drive, outputs, runner, usage

METRICS_BEFORE = """# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 100
llamacpp:prompt_tokens_cached_total 0
llamacpp:tokens_predicted_total 7
llamacpp:prompt_cache_disk_skips_total{reason="lora"} 4
llamacpp:n_tokens_max 512
"""

METRICS_AFTER = """llamacpp:prompt_tokens_total 1600
llamacpp:prompt_tokens_cached_total 25000
llamacpp:tokens_predicted_total 907
llamacpp:prompt_seconds_total 12.5
llamacpp:prompt_cache_disk_skips_total{reason="lora"} 9
llamacpp:n_tokens_max 4096
"""


def test_server_token_usage_is_difference_of_counters():
    before = usage.parse_prometheus_counters(METRICS_BEFORE)
    after = usage.parse_prometheus_counters(METRICS_AFTER)
    result = usage.server_token_usage(before, after)
    assert result["prompt_tokens"] == 1500
    assert result["prompt_tokens_cached"] == 25000
    assert result["tokens_predicted"] == 900
    # 前に無かった累積値は 0 から増えたものとして扱う
    assert result["prompt_seconds"] == 12.5
    # 累積値でない値（n_tokens_max）とラベル付きの値は差に入れない
    assert "n_tokens_max" not in result["counters"]
    assert not any("{" in name for name in result["counters"])


def test_server_token_usage_without_cached_counter_of_old_llamacpp():
    before = usage.parse_prometheus_counters("llamacpp:prompt_tokens_total 0\nllamacpp:tokens_predicted_total 0\n")
    after = usage.parse_prometheus_counters("llamacpp:prompt_tokens_total 10\nllamacpp:tokens_predicted_total 3\n")
    result = usage.server_token_usage(before, after)
    assert (result["prompt_tokens"], result["tokens_predicted"], result["prompt_tokens_cached"]) == (10, 3, None)


def _assistant(*blocks, parent=None):
    return json.dumps({"type": "assistant", "parent_tool_use_id": parent, "message": {"content": list(blocks)}})


def _tool(tool_id, name, tool_input=None):
    return {"type": "tool_use", "id": tool_id, "name": name, "input": {} if tool_input is None else tool_input}


def test_summarize_stream_json_counts_tools_and_subagents():
    lines = [
        json.dumps({"type": "system", "subtype": "init"}),
        _assistant({"type": "text", "text": "始める"}, _tool("t1", "Read")),
        # 同じ tool_use が別の行にもう一度出ても1回と数える
        _assistant(_tool("t1", "Read")),
        _assistant(_tool("t2", "Agent"), _tool("t3", "Agent")),
        # 補助Agentの中の呼び出しも数える
        _assistant(_tool("t4", "Bash"), parent="t2"),
        _assistant(_tool("t5", "Task")),
        "壊れた行",
        "",
        json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "num_turns": 42,
                "duration_ms": 1000,
                "usage": {"input_tokens": 11, "output_tokens": 22},
                "result": "本文は記録に入れない",
            }
        ),
    ]
    summary = usage.summarize_stream_json(lines)
    assert summary["tool_calls"] == 5
    assert summary["tool_calls_by_name"] == {"Agent": 2, "Bash": 1, "Read": 1, "Task": 1}
    assert summary["subagent_launches"] == 3
    assert summary["network_commands"] == 0
    assert summary["num_turns"] == 42
    assert summary["result"]["usage"] == {"input_tokens": 11, "output_tokens": 22}
    assert "result" not in summary["result"]
    assert summary["invalid_lines"] == 1


def test_summarize_stream_json_counts_network_bash_commands():
    lines = [
        _assistant(_tool("b1", "Bash", {"command": "curl -s example.com"})),
        _assistant(_tool("b2", "Bash", {"command": "wget example.com/a.pdf"})),
        _assistant(_tool("b3", "Bash", {"command": "python3 -c \"urllib.request.urlopen('http://example.com')\""})),
        _assistant(_tool("b4", "Bash", {"command": "python3 -c \"requests.get('https://arxiv.org/abs/2010.11929')\""})),
        # 1回の呼び出しに複数の目印があっても1件、同じ id が別の行に出ても重複しない
        _assistant(_tool("b5", "Bash", {"command": "curl https://example.com"})),
        _assistant(_tool("b5", "Bash", {"command": "curl https://example.com"})),
        # 補助Agentの中の Bash 呼び出しも数える
        _assistant(_tool("a1", "Agent")),
        _assistant(_tool("b6", "Bash", {"command": "/usr/bin/wget -q example.org"}), parent="a1"),
        # 大文字のスキームも数える
        _assistant(_tool("b7", "Bash", {"command": "echo HTTPS://EXAMPLE.COM"})),
        # 同じ id の後の行で command が埋まった場合も数える
        _assistant(_tool("b8", "Bash", {})),
        _assistant(_tool("b8", "Bash", {"command": "curl example.net"})),
        # 通信でない Bash 呼び出し（curl を含む単語 curly も除外）と Bash 以外のツールは数えない
        _assistant(_tool("b9", "Bash", {"command": "manim -ql scenes/s01_curly_brace.py"})),
        _assistant(_tool("b10", "Bash", {"command": "ls -la"})),
        _assistant(_tool("b11", "Bash", {})),
        _assistant(
            _tool("w1", "Write", {"file_path": "script/cues.json", "content": "https://arxiv.org/abs/2010.11929"})
        ),
        _assistant(_tool("r1", "Read", {"file_path": "curl_notes.md"})),
    ]
    summary = usage.summarize_stream_json(lines)
    assert summary["network_commands"] == 8
    assert summary["tool_calls"] == 14


def test_summarize_stream_json_without_result_after_timeout():
    summary = usage.summarize_stream_json([_assistant(_tool("t1", "Write"))])
    assert summary["result"] is None and summary["num_turns"] is None and summary["tool_calls"] == 1
    assert summary["network_commands"] == 0


def test_video_file_name_joins_weights_and_tts():
    name = drive.video_file_name("gemma4-26b-a4b-it-mxfp4", "irodori-v4.1-small")
    assert name == "gemma4-26b-a4b-it-mxfp4_irodori-v4.1-small.mp4"


def test_drive_skip_reason_for_each_missing_piece(tmp_path):
    config = tmp_path / "drive.json"
    kwargs = {"remote": "gdrive", "config_path": config}
    assert drive.skip_reason(rclone_exists=False, remotes=["gdrive"], folder_id="x", **kwargs) == "rclone が無い"
    assert drive.skip_reason(rclone_exists=True, remotes=None, folder_id="x", **kwargs) is not None
    assert drive.skip_reason(rclone_exists=True, remotes=["other"], folder_id="x", **kwargs) == (
        "rclone の remote gdrive が無い"
    )
    assert str(config) in drive.skip_reason(rclone_exists=True, remotes=["gdrive"], folder_id=None, **kwargs)
    assert drive.skip_reason(rclone_exists=True, remotes=["gdrive"], folder_id="x", **kwargs) is None


def test_read_folder_id_and_listremotes(tmp_path):
    path = tmp_path / "drive.json"
    assert drive.read_folder_id(path) is None
    path.write_text('{"folder_id": ""}')
    assert drive.read_folder_id(path) is None
    path.write_text('{"folder_id": "abc"}')
    assert drive.read_folder_id(path) == "abc"
    assert drive.parse_listremotes("gdrive:\nexplainer-drive:\n") == ["gdrive", "explainer-drive"]


def test_upload_video_checks_md5_and_keeps_folder_id_out_of_result(tmp_path):
    video = tmp_path / "final.mp4"
    video.write_bytes(b"movie")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1] == "md5sum":
            # b"movie" の md5
            return subprocess.CompletedProcess(command, 0, "aed34b9f60ee115dfa7918b742336277  w_t.mp4\n", "")
        return subprocess.CompletedProcess(command, 0, "", "")

    result = drive.upload_video(
        video, "w_t.mp4", rclone="rclone", remote="gdrive", folder_id="SECRET", log_path=tmp_path / "log", run=fake_run
    )
    assert result == {"file_name": "w_t.mp4", "uploaded": True, "md5_match": True, "reason": None}
    assert "gdrive:w_t.mp4" in calls[0] and calls[0][-2:] == ["--drive-root-folder-id", "SECRET"]
    assert "SECRET" not in json.dumps(result)


def test_upload_video_reports_md5_mismatch(tmp_path):
    video = tmp_path / "final.mp4"
    video.write_bytes(b"movie")

    def fake_run(command, **kwargs):
        stdout = "00000000000000000000000000000000  w_t.mp4\n" if command[1] == "md5sum" else ""
        return subprocess.CompletedProcess(command, 0, stdout, "")

    result = drive.upload_video(
        video, "w_t.mp4", rclone="rclone", remote="gdrive", folder_id="F", log_path=tmp_path / "log", run=fake_run
    )
    assert result["uploaded"] is True and result["md5_match"] is False


def _write_video_dir(video: Path) -> None:
    (video / "script").mkdir(parents=True)
    cues = {
        "scenes": [
            {"scene_id": "s01", "cues": [{"cue_id": "s01_c01"}, {"cue_id": "s01_c02"}]},
            {"scene_id": "s02", "cues": [{"cue_id": "s02_c01"}]},
            {"scene_id": "s03", "cues": [{"cue_id": "s03_c01"}]},
        ]
    }
    (video / "script/cues.json").write_text(json.dumps(cues))
    (video / "scenes").mkdir()
    (video / "scenes/s01_question.py").write_text('class S01(NarratedScene):\n    scene_id = "s01"\n')
    (video / "scenes/s02_patch.py").write_text('class S02(NarratedScene):\n    scene_id = "s02"\n')
    (video / "scenes/s09_broken.py").write_text("class (:\n")
    draft = video / "media/videos/s01_question/480p15"
    draft.mkdir(parents=True)
    (draft / "S01.mp4").write_bytes(b"")


def test_inspect_files_counts_scenes_cues_files_and_drafts(tmp_path):
    video = tmp_path / "video"
    _write_video_dir(video)
    result = outputs.inspect_files(video)
    assert result["report_md"] is False
    assert (result["n_scenes"], result["n_cues"]) == (3, 4)
    assert result["n_scenes_with_file"] == 2
    assert result["scenes_missing_file"] == ["s03"]
    assert result["unparsable_scene_files"] == ["s09_broken.py"]
    assert result["n_scenes_with_draft"] == 1


def test_parse_check_outputs():
    assert outputs.parse_estimate_seconds("文字数からの見積もり: 812.40 秒（13:32）、上限 15:00\n") == 812.4
    assert outputs.parse_estimate_seconds("台本がありません") is None
    assert outputs.parse_failed_cues("# 読み上げ文の検査\n\n検査に落ちたcue: 3件 / 120件\n") == (3, 120)


def test_render_prompt_fills_marks_and_keeps_other_braces(tmp_path):
    text = runner.render_prompt(
        "動画は {video_dir}、資料は {materials_dir}。{skill_dir} {env_dir} の dict は {'a': 1}",
        video_dir=Path("/r/video"),
        materials_dir=Path("/r/video/materials"),
        skill_dir=Path("/r/home/.claude/skills/explainer-video"),
        env_dir=Path("/b/env"),
    )
    expected = "動画は /r/video、資料は /r/video/materials。"
    expected += "/r/home/.claude/skills/explainer-video /b/env の dict は {'a': 1}"
    assert text == expected


def test_manim_server_config_binds_localhost_with_metrics_without_changing_original():
    original = {"engine": {"host": "0.0.0.0", "port": 18181, "binary": "b"}, "args": {"ctx-size": 81920}}
    copied = runner.manim_server_config(original)
    assert copied["engine"]["host"] == "127.0.0.1" and copied["engine"]["port"] == 0
    assert copied["args"] == {"ctx-size": 81920, "metrics": True}
    assert original["engine"]["port"] == 18181 and "metrics" not in original["args"]


def test_claude_invocation_streams_json_without_web_tools(tmp_path):
    inv = runner.claude_invocation(
        Path("/h/claude"), Path("/h"), tmp_path / "home", tmp_path / "video", "http://127.0.0.1:5", "本文", 81920
    )
    assert inv.command[:3] == ["/h/claude", "-p", "本文"]
    assert "stream-json" in inv.command and "--verbose" in inv.command
    assert inv.command[inv.command.index("--disallowedTools") + 1] == "WebSearch,WebFetch"
    assert inv.env["CLAUDE_CONFIG_DIR"] == str(tmp_path / "home/.claude")
    assert inv.env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "81920"
    assert inv.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "8192"


def test_claude_invocation_sets_max_output_tokens(tmp_path):
    inv = runner.claude_invocation(
        Path("/h/claude"),
        Path("/h"),
        tmp_path / "home",
        tmp_path / "video",
        "http://127.0.0.1:5",
        "本文",
        81920,
        max_output_tokens=16384,
    )
    assert inv.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "16384"


def test_resolve_max_output_tokens_uses_bench_value_or_fallback():
    assert runner.resolve_max_output_tokens({"max_output_tokens": 16384}) == 16384
    assert runner.resolve_max_output_tokens({}) == 8192
    assert runner.resolve_max_output_tokens({"max_output_tokens": None}) == 8192


def test_build_plan_reads_max_output_tokens_from_bench(tmp_path):
    common = [
        "weights=gemma4_26b_a4b_it_mxfp4",
        "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
        f"bench.bundle_dir={tmp_path / 'bundle'}",
        f"bench.drive_config={tmp_path / 'drive.json'}",
        f"host.rclone_bin={tmp_path / 'rclone'}",
    ]

    def fake_server(cfg, path, log_path):
        return _FakeServer()

    default_plan = runner.build_plan(common, None, skip_llm=None, server_factory=fake_server)
    assert default_plan.claude_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "16384"

    unset_plan = runner.build_plan(
        [*common, "bench.max_output_tokens=null"], None, skip_llm=None, server_factory=fake_server
    )
    assert unset_plan.claude_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "8192"

    custom_plan = runner.build_plan(
        [*common, "bench.max_output_tokens=24576"], None, skip_llm=None, server_factory=fake_server
    )
    assert custom_plan.claude_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "24576"


def test_prepare_workspace_ignores_pycache_and_pyc(tmp_path):
    bundle = runner.Bundle(tmp_path / "bundle")
    explainer = bundle.skill_dir / "scripts" / "explainer"
    (explainer / "__pycache__").mkdir(parents=True)
    (explainer / "style.py").write_text("VALUE = 1\n")
    (explainer / "orphan.pyc").write_bytes(b"pyc")
    (explainer / "__pycache__" / "style.cpython-312.pyc").write_bytes(b"pyc")

    materials_src = bundle.materials("vit")
    (materials_src / "__pycache__").mkdir(parents=True)
    (materials_src / "paper.pdf").write_bytes(b"%PDF")
    (materials_src / "extra.pyc").write_bytes(b"pyc")
    (materials_src / "__pycache__" / "cache.pyc").write_bytes(b"pyc")

    paths = runner.RunPaths(tmp_path / "run")
    runner.prepare_workspace(bundle, "vit", paths)
    copied_materials = paths.video / "materials"
    try:
        assert (paths.skill / "scripts" / "explainer" / "style.py").is_file()
        assert not (paths.skill / "scripts" / "explainer" / "__pycache__").exists()
        assert not (paths.skill / "scripts" / "explainer" / "orphan.pyc").exists()
        assert list(paths.skill.rglob("__pycache__")) == []
        assert list(paths.skill.rglob("*.pyc")) == []

        assert (copied_materials / "paper.pdf").is_file()
        assert not (copied_materials / "__pycache__").exists()
        assert not (copied_materials / "extra.pyc").exists()
        assert list(copied_materials.rglob("__pycache__")) == []
        assert list(copied_materials.rglob("*.pyc")) == []
    finally:
        # tmp_path の後片付けで読み取り専用の materials を消せるよう書き込み権限を戻す
        for path in [copied_materials, *sorted(copied_materials.rglob("*"))]:
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


def test_run_claude_stops_at_time_limit(tmp_path):
    inv = adapters.Invocation(["sleep", "30"], {})
    outcome = runner.run_claude(inv, {"PATH": "/usr/bin:/bin"}, tmp_path, tmp_path, time_limit_s=0.5)
    assert outcome["timed_out"] is True and outcome["exit_code"] is None
    assert outcome["elapsed_s"] < 10


def test_run_claude_records_exit_code(tmp_path):
    inv = adapters.Invocation(["sh", "-c", 'echo \'{"type":"system"}\'; exit 3'], {})
    outcome = runner.run_claude(inv, {"PATH": "/usr/bin:/bin"}, tmp_path, tmp_path, time_limit_s=10)
    assert (outcome["timed_out"], outcome["exit_code"]) == (False, 3)
    assert (tmp_path / "claude.jsonl").read_text() == '{"type":"system"}\n'


def _tts_setup(tmp_path):
    source = tmp_path / "run0/video"
    _write_video_dir(source)
    (source / "render.env").write_text("PYTHONPATH=/home/copy\n")
    paths = runner.RunPaths(tmp_path / "run1")
    paths.logs.mkdir(parents=True)
    return source, paths, runner.Bundle(tmp_path / "bundle")


def _tts_kwargs(source, paths, bundle, run_cmd, gpus):
    return {
        "source_video": source,
        "paths": paths,
        "bundle": bundle,
        "base_env": {"PATH": "/usr/bin"},
        "uv_bin": Path("/u/uv"),
        "render_jobs": 4,
        "run_cmd": run_cmd,
        "gpu_check": gpus.append,
    }


def test_run_tts_stage_makes_video_in_copy(tmp_path):
    source, paths, bundle = _tts_setup(tmp_path)
    calls, gpus = [], []
    work = paths.tts_video("tts-a")

    def fake_run(command, env, **kwargs):
        calls.append((command, env))
        if command[0] == "bash":
            return subprocess.CompletedProcess(command, 0, 'log\n{"tts_id": "tts-a", "n_cues": 4}\n', "")
        if "build" in command:
            (work / "build").mkdir()
            (work / "build/final.mp4").write_bytes(b"mp4")
            qa = {"passed": False, "checks": [{"name": "duration", "passed": True, "value": 754.2}]}
            qa["checks"].append({"name": "av_diff", "passed": False, "value": 0.3})
            (work / "build/qa.json").write_text(json.dumps(qa))
        return subprocess.CompletedProcess(command, 0, "", "")

    tts = {"id": "tts-a", "cuda_visible_devices": "1"}
    entry = runner.run_tts_stage(tts, **_tts_kwargs(source, paths, bundle, fake_run, gpus))
    assert entry["status"] == "ok"
    assert entry["synth"]["summary"] == {"tts_id": "tts-a", "n_cues": 4}
    assert entry["qa"] == {"passed": False, "failed_checks": ["av_diff"], "duration_s": 754.2}
    assert entry["video_s"] == 754.2
    assert gpus == ["1"]
    synth_command, synth_env = calls[0]
    assert synth_command == ["bash", str(tmp_path / "bundle/tts/tts-a/synthesize.sh"), str(work)]
    assert synth_env["CUDA_VISIBLE_DEVICES"] == "1"
    assert synth_env["MANIMBENCH_MATERIALS"] == str(work / "materials")
    assert calls[1][0][-3:] == [str(work), "--jobs", "4"]
    # 写しの render.env は消し、元の video/ は変えない
    assert not (work / "render.env").exists()
    assert (source / "render.env").exists() and not (source / "build").exists()


def test_run_tts_stage_stops_when_synthesis_fails(tmp_path):
    source, paths, bundle = _tts_setup(tmp_path)
    calls = []

    def fake_run(command, env, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 2, "", "err")

    entry = runner.run_tts_stage(
        {"id": "tts-a", "cuda_visible_devices": "0"}, **_tts_kwargs(source, paths, bundle, fake_run, [])
    )
    assert entry["status"] == "failed" and "終了コード 2" in entry["reason"]
    assert len(calls) == 1


def _ctx():
    return runner.RunContext(
        run_id="r1",
        created_at="2026-12-20T00:00:00+09:00",
        weights_id="w",
        base_model_id="b",
        engine_id="e",
        server_id="s",
        bench_id="manimbench",
        host_id="emma",
        production_paused=True,
        config={"bench": {"id": "manimbench"}},
        environment={"bundle_json_sha256": "abc"},
    )


def test_build_record_status_ok_incomplete_failed():
    llm = {"completed": True, "elapsed_s": 3600.0}
    ok_tts = {"t1": {"status": "ok"}, "t2": {"status": "failed", "reason": "x"}}
    record = runner.build_record(_ctx(), llm=llm, tts=ok_tts, engine_stats={"load_s": 3.0}, topic="vit")
    assert record.status == "ok"
    assert record.harness_id == "claude-code" and record.bench_id == "manimbench"
    assert record.metrics["n_videos"] == 1
    assert record.metrics["llm"]["elapsed_s"] == 3600.0
    assert record.metrics["tts"]["t2"]["reason"] == "x"
    assert record.environment == {"bundle_json_sha256": "abc"}
    assert record.engine_stats == {"load_s": 3.0}

    timed_out = {"completed": False, "timed_out": True}
    skipped = {"t1": {"status": "skipped", "reason": "時間切れ"}}
    assert runner.build_record(_ctx(), llm=timed_out, tts=skipped, engine_stats={}, topic="vit").status == "incomplete"
    no_video = {"t1": {"status": "failed"}}
    assert runner.build_record(_ctx(), llm=llm, tts=no_video, engine_stats={}, topic="vit").status == "incomplete"
    failed = runner.build_record(_ctx(), llm=None, tts={}, engine_stats={}, topic="vit", error="Traceback")
    assert failed.status == "failed" and failed.error == "Traceback"


def test_build_record_keeps_source_run_for_tts_only_rerun():
    record = runner.build_record(
        _ctx(),
        llm={"completed": True},
        tts={"t": {"status": "ok"}},
        engine_stats={},
        topic="vit",
        llm_source_run_id="r0",
    )
    assert record.metrics["llm_source_run_id"] == "r0"


def test_renderable_reason():
    assert runner.renderable_reason({"cues_json": False}) is not None
    assert runner.renderable_reason({"cues_json": True, "n_scenes_with_file": 0}) is not None
    assert runner.renderable_reason({"cues_json": True, "n_scenes_with_file": 2}) is None


class _FakeServer:
    base_url = "http://127.0.0.1:1"


def test_run_llm_stage_combines_time_tokens_and_stream(tmp_path):
    paths = runner.RunPaths(tmp_path)
    paths.video.mkdir()
    paths.logs.mkdir()
    line = _assistant(_tool("t1", "Agent")).replace("'", "")
    inv = adapters.Invocation(["sh", "-c", f"echo '{line}'"], {})
    pages = iter([METRICS_BEFORE, METRICS_AFTER])
    llm = runner.run_llm_stage(
        _FakeServer(),
        inv,
        {"PATH": "/usr/bin:/bin"},
        paths,
        10,
        fetch=lambda url: usage.parse_prometheus_counters(next(pages)),
    )
    assert llm["completed"] is True and llm["exit_code"] == 0
    assert llm["server_tokens"]["tokens_predicted"] == 900
    assert llm["claude"]["subagent_launches"] == 1
