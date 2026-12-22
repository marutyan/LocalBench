"""ManimBench の実行役の部品（使用量の集計、成果物の検査、TTS の工程、Drive への転送の判断、記録）を確かめる。

外部のプロセス（llama-server、claude、TTS、描画、rclone）は偽物に差し替える。
"""

import json
import os
import stat
import subprocess
import time
from pathlib import Path

import pytest

from localbench.manimbench import drive, outputs, runner, usage
from localbench.records import RunRecord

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
    (draft / "S01.mp4").write_bytes(b"mp4")
    # 別のクラスの mp4 や空のファイルは、その場面の試し描きとして数えない
    other = video / "media/videos/s02_patch/480p15"
    other.mkdir(parents=True)
    (other / "Other.mp4").write_bytes(b"mp4")
    (other / "S02.mp4").write_bytes(b"")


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
    assert result["scenes_missing_draft"] == ["s02"]


def test_missing_deliverables_lists_unfinished_steps_in_order(tmp_path):
    video = tmp_path / "video"
    _write_video_dir(video)
    assert outputs.missing_deliverables(outputs.inspect_files(video)) == [
        "構文エラーの無い場面のファイル（s09_broken.py）",
        "場面のコード（s03）",
        "試し描きの mp4（s02）",
        "REPORT.md",
    ]
    assert outputs.missing_deliverables({"cues_json": False, "report_md": True}) == ["台本 script/cues.json"]
    done = {"cues_json": True, "n_scenes": 2, "report_md": True, "scenes_missing_file": [], "scenes_missing_draft": []}
    assert outputs.missing_deliverables(done) == []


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
    outcome = runner.run_claude(
        ["sleep", "30"],
        tmp_path,
        time_limit_s=0.5,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
        grace_s=0.2,
    )
    assert outcome["timed_out"] is True and outcome["exit_code"] is None
    assert outcome["elapsed_s"] < 10


def test_run_claude_records_exit_code(tmp_path):
    outcome = runner.run_claude(
        ["sh", "-c", 'echo \'{"type":"system"}\'; exit 3'],
        tmp_path,
        time_limit_s=10,
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert (outcome["timed_out"], outcome["exit_code"]) == (False, 3)
    assert (tmp_path / "claude.jsonl").read_text() == '{"type":"system"}\n'


class _FakeProcess:
    def __init__(self, returncode: int = 0, *, timeout: bool = False, interrupt: bool = False):
        self.pid = -1
        self.returncode = None if (timeout or interrupt) else returncode
        self._timeout = timeout
        self._interrupt = interrupt
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self._interrupt:
            self._interrupt = False
            raise KeyboardInterrupt()
        if self._timeout:
            self._timeout = False
            raise subprocess.TimeoutExpired(["docker"], timeout or 1)
        if self.returncode is None:
            raise subprocess.TimeoutExpired(["docker"], timeout or 1)
        return self.returncode

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True
        self.returncode = -9


def test_run_claude_kills_docker_container_and_client_on_timeout(tmp_path):
    kills = []
    proc = _FakeProcess(timeout=True)

    def fake_popen(command, **kwargs):
        return proc

    def fake_run(command, **kwargs):
        kills.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    outcome = runner.run_claude(
        ["docker", "run", "ubuntu:24.04", "claude"],
        tmp_path,
        time_limit_s=1.0,
        container_name="localbench-manim-run42-llm",
        popen=fake_popen,
        run_cmd=fake_run,
        grace_s=0.05,
    )
    assert outcome["timed_out"] is True and outcome["exit_code"] is None
    assert kills == [
        ["docker", "kill", "localbench-manim-run42-llm"],
        ["docker", "ps", "-q", "--filter", "name=^/localbench-manim-run42-llm$"],
    ]
    assert proc.terminated is True and proc.killed is True


def test_run_claude_kills_docker_container_on_exception(tmp_path):
    kills = []
    proc = _FakeProcess(interrupt=True)

    def fake_popen(command, **kwargs):
        return proc

    def fake_run(command, **kwargs):
        kills.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    with pytest.raises(KeyboardInterrupt):
        runner.run_claude(
            ["docker", "run", "ubuntu:24.04", "claude"],
            tmp_path,
            time_limit_s=10.0,
            container_name="localbench-manim-run42-llm",
            popen=fake_popen,
            run_cmd=fake_run,
            grace_s=0.05,
        )
    assert kills == [
        ["docker", "kill", "localbench-manim-run42-llm"],
        ["docker", "ps", "-q", "--filter", "name=^/localbench-manim-run42-llm$"],
    ]
    assert proc.terminated is True and proc.killed is True


def test_run_claude_does_not_docker_kill_on_normal_exit(tmp_path):
    kills = []
    proc = _FakeProcess(returncode=0)

    def fake_popen(command, **kwargs):
        return proc

    def fake_run(command, **kwargs):
        kills.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    outcome = runner.run_claude(
        ["docker", "run", "ubuntu:24.04", "claude"],
        tmp_path,
        time_limit_s=10.0,
        container_name="localbench-manim-run42-llm",
        popen=fake_popen,
        run_cmd=fake_run,
        grace_s=0.05,
    )
    assert outcome["timed_out"] is False and outcome["exit_code"] == 0
    assert kills == []


def test_stop_process_group_sigkills_surviving_child_even_after_parent_exits(tmp_path):
    """親が SIGTERM で先に終了しても、SIGTERM を無視する子プロセスが猶予後に SIGKILL されることを確かめる。"""
    pid_file = tmp_path / "child.pid"
    script = (
        f"sh -c 'trap \"\" TERM; echo $$ > {pid_file}; sleep 30' &\n"
        f"while [ ! -s {pid_file} ]; do sleep 0.02; done\n"
        "trap 'exit 0' TERM\n"
        "sleep 30 &\n"
        "wait $!\n"
    )
    proc = subprocess.Popen(
        ["sh", "-c", script],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 5.0
    while not pid_file.is_file() or not pid_file.read_text().strip():
        assert time.monotonic() < deadline, "子プロセスが PID を書かなかった"
        time.sleep(0.02)
    child_pid = int(pid_file.read_text().strip())
    # 子プロセスが生きていることを確認してから停止する
    os.kill(child_pid, 0)

    runner._stop_process_group(proc, grace_s=0.3, poll_interval_s=0.02)
    assert proc.poll() is not None
    # SIGKILL の反映を少し待ってから、子プロセスが存在しないことを確認する
    dead = False
    for _ in range(50):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            dead = True
            break
        time.sleep(0.02)
    assert dead is True


def test_venv_python_mounts_reads_pyvenv_cfg_and_skips_covered_paths(tmp_path):
    env_dir = tmp_path / "env"
    (env_dir / ".venv").mkdir(parents=True)
    # 存在しないパスでも home から Python のルートディレクトリを求める
    (env_dir / ".venv/pyvenv.cfg").write_text(
        "home = /home/emma/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin\nversion_info = 3.12\n"
    )
    assert runner.venv_python_mounts(env_dir, [Path("/usr"), Path("/etc")]) == [
        Path("/home/emma/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu")
    ]

    # シンボリックリンクの場合はリンク自身と実体の両方を返す
    uv_py = tmp_path / "uv/python"
    real_py = uv_py / "cpython-3.12.13-linux-x86_64-gnu"
    (real_py / "bin").mkdir(parents=True)
    link_py = uv_py / "cpython-3.12-linux-x86_64-gnu"
    link_py.symlink_to(real_py)
    (env_dir / ".venv/pyvenv.cfg").write_text(f"home = {link_py}/bin\n")
    assert runner.venv_python_mounts(env_dir, [Path("/usr"), Path("/etc")]) == [link_py, real_py.resolve()]

    # /usr/bin は既に /usr の ro マウントに含まれるので追加しない
    (env_dir / ".venv/pyvenv.cfg").write_text("home = /usr/bin\n")
    assert runner.venv_python_mounts(env_dir, [Path("/usr"), Path("/etc")]) == []


def test_docker_commands_isolate_llm_and_render_without_leaking_host_paths(tmp_path):
    real_home = tmp_path / "home/emma"
    bundle = runner.Bundle(real_home / ".local/share/localbench/manimbench")
    (bundle.env_dir / ".venv").mkdir(parents=True)
    py_root = real_home / ".local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu"
    (bundle.env_dir / ".venv/pyvenv.cfg").write_text(f"home = {py_root}/bin\n")
    paths = runner.RunPaths(bundle.root / "runs/run42")
    harness_prefix = real_home / ".local/share/localbench/harnesses/claude-code/2.1.353"
    node_dir = real_home / ".local/share/localbench/harnesses/_runtimes/node-v24.24.0-linux-x64"
    uv_bin = real_home / ".local/bin/uv"
    sandbox = runner.SandboxConfig(
        image="ubuntu:24.04",
        ro_mounts=(Path("/usr"), Path("/etc")),
        tmpfs_mounts=(real_home,),
    )

    llm_env = {
        "HOME": str(paths.home),
        "CLAUDE_CONFIG_DIR": str(paths.home / ".claude"),
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:9",
    }
    llm_cmd = runner.llm_docker_command(
        sandbox,
        container_name="localbench-manim-run42-llm",
        user="1000:1000",
        paths=paths,
        bundle=bundle,
        harness_prefix=harness_prefix,
        node_dir=node_dir,
        uv_bin=uv_bin,
        env=llm_env,
        inner_command=[str(harness_prefix / "node_modules/.bin/claude"), "-p", "本文"],
    )
    assert llm_cmd[:11] == [
        "docker",
        "run",
        "--rm",
        "--name",
        "localbench-manim-run42-llm",
        "--user",
        "1000:1000",
        "--network",
        "host",
        "-w",
        str(paths.video),
    ]
    mounts = [llm_cmd[i + 1] for i, tok in enumerate(llm_cmd) if tok == "-v"]
    tmpfs = [llm_cmd[i + 1] for i, tok in enumerate(llm_cmd) if tok == "--tmpfs"]
    env_args = [llm_cmd[i + 1] for i, tok in enumerate(llm_cmd) if tok == "-e"]
    assert tmpfs == [str(real_home)]
    assert mounts == [
        "/usr:/usr:ro",
        "/etc:/etc:ro",
        f"{paths.home}:{paths.home}",
        f"{paths.video}:{paths.video}",
        f"{bundle.env_dir}:{bundle.env_dir}:ro",
        f"{py_root}:{py_root}:ro",
        f"{harness_prefix}:{harness_prefix}:ro",
        f"{node_dir}:{node_dir}:ro",
        f"{uv_bin}:{uv_bin}:ro",
        f"{paths.bin}:{paths.bin}:ro",
    ]
    # 実行役のログと TTS の作業場所は見せない
    assert not any(str(paths.logs) in m for m in mounts)
    assert not any(m.startswith(f"{paths.root}:") for m in mounts)
    assert f"HOME={paths.home}" in env_args
    assert f"CLAUDE_CONFIG_DIR={paths.home / '.claude'}" in env_args
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:9" in env_args
    assert llm_cmd[-4:] == ["ubuntu:24.04", str(harness_prefix / "node_modules/.bin/claude"), "-p", "本文"]
    # drive.json、tts/、bundle の skill/、実ホーム本体や実 ~/.claude は -v マウントに入らない
    assert not any("drive.json" in m for m in mounts)
    assert not any(str(bundle.root / "tts") in m for m in mounts)
    assert not any(str(bundle.skill_dir) in m for m in mounts)
    assert not any(m.startswith(f"{real_home}:") for m in mounts)
    assert not any(str(real_home / ".claude") in m for m in mounts)

    work = paths.tts_video("irodori-v4.1-small")
    render_cmd = runner.render_docker_command(
        sandbox,
        container_name="localbench-manim-run42-render-irodori-v4.1-small",
        user="1000:1000",
        paths=paths,
        work=work,
        bundle=bundle,
        uv_bin=uv_bin,
        render_jobs=8,
        jp_font="Noto Sans CJK JP",
    )
    assert render_cmd[:11] == [
        "docker",
        "run",
        "--rm",
        "--name",
        "localbench-manim-run42-render-irodori-v4.1-small",
        "--user",
        "1000:1000",
        "--network",
        "none",
        "-w",
        str(work),
    ]
    render_mounts = [render_cmd[i + 1] for i, tok in enumerate(render_cmd) if tok == "-v"]
    render_tmpfs = [render_cmd[i + 1] for i, tok in enumerate(render_cmd) if tok == "--tmpfs"]
    render_envs = [render_cmd[i + 1] for i, tok in enumerate(render_cmd) if tok == "-e"]
    assert render_tmpfs == [str(real_home)]
    assert render_mounts == [
        "/usr:/usr:ro",
        "/etc:/etc:ro",
        f"{work}:{work}",
        f"{work.parent / 'home'}:{work.parent / 'home'}",
        f"{bundle.env_dir}:{bundle.env_dir}:ro",
        f"{py_root}:{py_root}:ro",
        f"{bundle.skill_dir}:{bundle.skill_dir}:ro",
        f"{uv_bin}:{uv_bin}:ro",
        f"{paths.bin}:{paths.bin}:ro",
    ]
    # 描画コンテナの HOME は LLM の一時ホームと分ける
    assert f"HOME={work.parent / 'home'}" in render_envs
    assert not any(str(paths.home) in m for m in render_mounts)
    assert f"MANIMBENCH_ENV={bundle.env_dir}" in render_envs
    assert f"MANIMBENCH_MATERIALS={work / 'materials'}" in render_envs
    assert "EXPLAINER_JP_FONT=Noto Sans CJK JP" in render_envs
    assert render_cmd[-6:] == [
        "ubuntu:24.04",
        "python3",
        str(bundle.skill_dir / "scripts/build/render_scenes.py"),
        str(work),
        "--jobs",
        "8",
    ]
    assert not any("drive.json" in m for m in render_mounts)
    assert not any(str(bundle.root / "tts") in m for m in render_mounts)
    assert not any(str(paths.logs) in m for m in render_mounts)
    assert not any(str(harness_prefix) in m for m in render_mounts)
    assert not any(m.startswith(f"{real_home}:") for m in render_mounts)


def test_dry_run_prints_full_docker_commands_without_secret_folder_id(tmp_path):
    bundle_dir = tmp_path / "bundle"
    (bundle_dir / "env/.venv").mkdir(parents=True)
    py_root = tmp_path / "uv-python/cpython-3.12"
    (bundle_dir / "env/.venv/pyvenv.cfg").write_text(f"home = {py_root}/bin\n")
    drive_cfg = tmp_path / "drive.json"
    drive_cfg.write_text('{"folder_id": "SECRET-FOLDER-ID"}')
    overrides = [
        "weights=gemma4_26b_a4b_it_mxfp4",
        "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
        f"bench.bundle_dir={bundle_dir}",
        f"bench.drive_config={drive_cfg}",
        f"host.rclone_bin={tmp_path / 'rclone'}",
    ]
    plan = runner.build_plan(overrides, None, skip_llm=None, server_factory=lambda *_: _FakeServer())
    text = runner.format_dry_run(plan)
    assert f"docker run --rm --name {plan.llm_container_name}" in text
    assert f"docker run --rm --name localbench-manim-{plan.short_id}-render-irodori-v5-small" in text
    assert "--user " in text
    assert "-v /usr:/usr:ro -v /etc:/etc:ro" in text
    assert f"-v {py_root}:{py_root}:ro" in text
    assert "ubuntu:24.04" in text
    assert "SECRET-FOLDER-ID" not in text


def _tts_setup(tmp_path):
    source = tmp_path / "run0/video"
    _write_video_dir(source)
    (source / "render.env").write_text("PYTHONPATH=/home/copy\n")
    paths = runner.RunPaths(tmp_path / "run1")
    paths.logs.mkdir(parents=True)
    paths.home.mkdir(parents=True)
    return source, paths, runner.Bundle(tmp_path / "bundle")


def _tts_kwargs(source, paths, bundle, run_cmd, gpus, popen=None):
    return {
        "source_video": source,
        "paths": paths,
        "bundle": bundle,
        "base_env": {"PATH": "/usr/bin"},
        "uv_bin": Path("/u/uv"),
        "render_jobs": 4,
        "sandbox": runner.SandboxConfig(
            image="ubuntu:24.04",
            ro_mounts=(Path("/usr"), Path("/etc")),
            tmpfs_mounts=(Path("/home/emma"),),
        ),
        "short_id": "run1",
        "docker_user": "1000:1000",
        "jp_font": "Noto Sans CJK JP",
        "run_cmd": run_cmd,
        "popen": popen or (lambda command, **kwargs: _FakeProcess(returncode=0)),
        "gpu_check": gpus.append,
        "grace_s": 0.05,
    }


def test_run_tts_stage_makes_video_in_copy(tmp_path):
    source, paths, bundle = _tts_setup(tmp_path)
    calls, popen_calls, gpus = [], [], []
    work = paths.tts_video("tts-a")

    def fake_run(command, env=None, **kwargs):
        calls.append((command, env))
        if command[0] == "/bin/bash":
            return subprocess.CompletedProcess(command, 0, 'log\n{"tts_id": "tts-a", "n_cues": 4}\n', "")
        if "build" in command:
            (work / "build").mkdir()
            (work / "build/final.mp4").write_bytes(b"mp4")
            qa = {"passed": False, "checks": [{"name": "duration", "passed": True, "value": 754.2}]}
            qa["checks"].append({"name": "av_diff", "passed": False, "value": 0.3})
            (work / "build/qa.json").write_text(json.dumps(qa))
        return subprocess.CompletedProcess(command, 0, "", "")

    def fake_popen(command, **kwargs):
        popen_calls.append(command)
        return _FakeProcess(returncode=0)

    tts = {"id": "tts-a", "cuda_visible_devices": "1"}
    entry = runner.run_tts_stage(tts, **_tts_kwargs(source, paths, bundle, fake_run, gpus, popen=fake_popen))
    assert entry["status"] == "ok"
    assert entry["synth"]["summary"] == {"tts_id": "tts-a", "n_cues": 4}
    assert entry["qa"] == {"passed": False, "failed_checks": ["av_diff"], "duration_s": 754.2}
    assert entry["video_s"] == 754.2
    assert gpus == ["1"]
    synth_command, synth_env = calls[0]
    assert synth_command == ["/bin/bash", str(tmp_path / "bundle/tts/tts-a/synthesize.sh"), str(work)]
    assert synth_env["CUDA_VISIBLE_DEVICES"] == "1"
    assert synth_env["MANIMBENCH_MATERIALS"] == str(work / "materials")
    assert len(popen_calls) == 1
    assert popen_calls[0][:6] == ["docker", "run", "--rm", "--name", "localbench-manim-run1-render-tts-a", "--user"]
    assert popen_calls[0][-6:] == [
        "ubuntu:24.04",
        "python3",
        str(bundle.skill_dir / "scripts/build/render_scenes.py"),
        str(work),
        "--jobs",
        "4",
    ]
    # 写しの render.env は消し、元の video/ は変えない
    assert not (work / "render.env").exists()
    assert (source / "render.env").exists() and not (source / "build").exists()


def test_run_tts_stage_stops_when_synthesis_fails(tmp_path):
    source, paths, bundle = _tts_setup(tmp_path)
    calls = []

    def fake_run(command, env=None, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 2, "", "err")

    entry = runner.run_tts_stage(
        {"id": "tts-a", "cuda_visible_devices": "0"}, **_tts_kwargs(source, paths, bundle, fake_run, [])
    )
    assert entry["status"] == "failed" and "終了コード 2" in entry["reason"]
    assert len(calls) == 1


def test_run_tts_stage_kills_render_container_on_interrupt(tmp_path):
    source, paths, bundle = _tts_setup(tmp_path)
    calls = []
    proc = _FakeProcess(interrupt=True)

    def fake_run(command, env=None, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    with pytest.raises(KeyboardInterrupt):
        runner.run_tts_stage(
            {"id": "tts-a", "cuda_visible_devices": "0"},
            **_tts_kwargs(source, paths, bundle, fake_run, [], popen=lambda *a, **kw: proc),
        )
    assert ["docker", "kill", "localbench-manim-run1-render-tts-a"] in calls
    assert proc.terminated is True and proc.killed is True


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

    def command(self):
        return ["llama-server", "--port", "1"]


def test_run_llm_stage_combines_time_tokens_and_stream(tmp_path):
    paths = runner.RunPaths(tmp_path)
    paths.video.mkdir()
    paths.logs.mkdir()
    line = _assistant(_tool("t1", "Agent")).replace("'", "")
    pages = iter([METRICS_BEFORE, METRICS_AFTER])
    llm = runner.run_llm_stage(
        _FakeServer(),
        ["sh", "-c", f"echo '{line}'"],
        paths,
        10,
        cwd=paths.video,
        env={"PATH": "/usr/bin:/bin"},
        fetch=lambda url: usage.parse_prometheus_counters(next(pages)),
    )
    assert llm["completed"] is True and llm["exit_code"] == 0
    assert llm["server_tokens"]["tokens_predicted"] == 900
    assert llm["claude"]["subagent_launches"] == 1


def test_run_tts_stage_ignores_stale_final_mp4_when_render_fails(tmp_path):
    source, paths, bundle = _tts_setup(tmp_path)
    # 元の video/ に前の結合の成果物と仕上げの描画が残っていても、この実行の動画とは扱わない
    (source / "build").mkdir()
    (source / "build/final.mp4").write_bytes(b"old")
    (source / "build/qa.json").write_text(json.dumps({"passed": True, "checks": []}))
    (source / "media/videos/s01_intro/1080p30").mkdir(parents=True)
    (source / "media/videos/s01_intro/1080p30/S01.mp4").write_bytes(b"old")
    work = paths.tts_video("tts-a")

    def fake_run(command, env=None, **kwargs):
        if command[0] == "/bin/bash":
            return subprocess.CompletedProcess(command, 0, '{"tts_id": "tts-a"}\n', "")
        return subprocess.CompletedProcess(command, 1, "", "")

    entry = runner.run_tts_stage(
        {"id": "tts-a", "cuda_visible_devices": "1"},
        **_tts_kwargs(source, paths, bundle, fake_run, [], popen=lambda *a, **kw: _FakeProcess(returncode=1)),
    )
    assert entry["status"] == "failed"
    assert entry["reason"] == "仕上げの描画が終了コード 1 で終わった"
    assert "local_video" not in entry
    assert not (work / "build").exists()
    assert not (work / "media/videos/s01_intro/1080p30").exists()
    # 元の video/ は変えない
    assert (source / "build/final.mp4").read_bytes() == b"old"


def test_video_failure_reason_for_each_case():
    passed = {"passed": True}
    failed_qa = {"passed": False}
    assert runner.video_failure_reason(render_code=0, build_code=0, qa=passed, final_exists=True) is None
    # 品質確認に不合格（結合の終了コード 1）でも動画は残す
    assert runner.video_failure_reason(render_code=0, build_code=1, qa=failed_qa, final_exists=True) is None
    assert runner.video_failure_reason(render_code=None, build_code=0, qa=passed, final_exists=True) == (
        "仕上げの描画が終了コード None で終わった"
    )
    assert runner.video_failure_reason(render_code=0, build_code=2, qa=None, final_exists=False) == (
        "結合が終了コード 2 で終わった"
    )
    assert runner.video_failure_reason(render_code=0, build_code=0, qa=None, final_exists=True) == (
        "build/qa.json ができなかった"
    )
    assert runner.video_failure_reason(render_code=0, build_code=1, qa=passed, final_exists=True) == (
        "結合が終了コード 1 で終わったのに品質確認が合格になっている"
    )
    assert runner.video_failure_reason(render_code=0, build_code=0, qa=passed, final_exists=False) == (
        "build/final.mp4 ができなかった"
    )


def _uploaded_record(run_id, weights_id, server_id, tts_id, uploaded):
    return RunRecord(
        run_id=run_id,
        created_at="2026-12-20T00:00:00+09:00",
        weights_id=weights_id,
        base_model_id="b",
        engine_id="e",
        server_id=server_id,
        bench_id="manimbench",
        host_id="emma",
        production_paused=True,
        status="ok",
        metrics={"tts": {tts_id: {"status": "ok", "drive": {"uploaded": uploaded}}}},
    )


def test_uploaded_by_other_server_blocks_overwrite_only_for_other_server_uploads():
    records = [
        _uploaded_record("r1", "w", "server-a", "tts-1", True),
        _uploaded_record("r2", "w", "server-b", "tts-2", False),
        _uploaded_record("r3", "other-w", "server-c", "tts-1", True),
    ]
    assert runner.uploaded_by_other_server(records, weights_id="w", server_id="server-b", tts_id="tts-1") == "server-a"
    # 同じ推論サーバ設定の測り直しは上書きしてよい
    assert runner.uploaded_by_other_server(records, weights_id="w", server_id="server-a", tts_id="tts-1") is None
    # 送っていない記録や、別の重みの記録は数えない
    assert runner.uploaded_by_other_server(records, weights_id="w", server_id="server-a", tts_id="tts-2") is None
    assert runner.uploaded_by_other_server(records, weights_id="w", server_id="server-z", tts_id="tts-3") is None


def test_inspect_files_records_malformed_script_without_raising(tmp_path):
    for doc, reason in (
        ([], "cues.json の最上位が辞書でない"),
        ({"scenes": {"s01": {}}}, "cues.json の scenes が配列でない"),
        ({"scenes": ["s01"]}, "cues.json の scenes に辞書でない要素がある"),
        ({"scenes": [{"scene_id": "s01", "cues": "c01"}]}, "cues.json の場面の cues が配列でない"),
    ):
        video = tmp_path / f"v{len(reason)}"
        (video / "script").mkdir(parents=True)
        (video / "script/cues.json").write_text(json.dumps(doc))
        checks = outputs.inspect_files(video)
        assert checks["cues_json_error"] == reason
        assert runner.renderable_reason(checks) == f"台本の形が不正: {reason}"


def test_inherit_llm_conditions_keeps_source_llm_conditions_and_separates_tts_stage():
    current = runner.RunContext(
        run_id="r2",
        created_at="2026-12-21T00:00:00+09:00",
        weights_id="w",
        base_model_id="b-new",
        engine_id="e-new",
        server_id="s",
        bench_id="manimbench",
        host_id="emma",
        production_paused=True,
        config={
            "bench": {"id": "manimbench", "render_jobs": 8},
            "tts": {"t2": {"id": "t2"}},
            "server": {"args": "new"},
        },
        environment={"bundle_json_sha256": "new", "harness_version": "9.9.9", "run_dir": "/runs/r2"},
    )
    source = RunRecord(
        run_id="r1",
        created_at="2026-12-20T00:00:00+09:00",
        weights_id="w",
        base_model_id="b-old",
        engine_id="e-old",
        server_id="s",
        bench_id="manimbench",
        host_id="emma",
        production_paused=False,
        status="ok",
        config={"server": {"args": "old"}},
        environment={"bundle_json_sha256": "old", "harness_version": "2.1.353", "run_dir": "/runs/r1"},
    )
    ctx = runner.inherit_llm_conditions(current, source)
    assert ctx.run_id == "r2" and ctx.created_at == "2026-12-21T00:00:00+09:00"
    assert (ctx.engine_id, ctx.base_model_id) == ("e-old", "b-old")
    assert ctx.config["server"] == {"args": "old"}
    assert ctx.config["tts_stage"]["config"] == {
        "bench": {"id": "manimbench", "render_jobs": 8},
        "tts": {"t2": {"id": "t2"}},
    }
    assert ctx.environment["bundle_json_sha256"] == "old"
    assert ctx.environment["harness_version"] == "2.1.353"
    assert ctx.environment["run_dir"] == "/runs/r1"
    # 本番を止めたかどうかも LLM の工程の値を引き継ぎ、今回の値は tts_stage に残す
    assert ctx.production_paused is False
    assert ctx.environment["tts_stage"] == {
        "bundle_json_sha256": "new",
        "harness_version": "9.9.9",
        "run_dir": "/runs/r2",
        "host_id": "emma",
        "production_paused": True,
    }


def test_kill_container_raises_when_container_still_running():
    def fake_run(command, **kwargs):
        if command[1] == "ps":
            return subprocess.CompletedProcess(command, 0, "3f2a1b\n", "")
        return subprocess.CompletedProcess(command, 1, "", "")

    with pytest.raises(runner.ContainerStopError, match="止められなかった"):
        runner._kill_container("localbench-manim-run42-llm", run_cmd=fake_run)

    def failing_ps(command, **kwargs):
        return subprocess.CompletedProcess(command, 1 if command[1] == "ps" else 0, "", "")

    with pytest.raises(runner.ContainerStopError, match="確かめられない"):
        runner._kill_container("localbench-manim-run42-llm", run_cmd=failing_ps)


def test_remove_symlinks_and_stale_outputs_in_copy(tmp_path):
    work = tmp_path / "work"
    (work / "scenes").mkdir(parents=True)
    (work / "scenes/s01.py").write_text("x")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("s")
    # モデルが置いたリンク（ディレクトリと個別のファイル）は消し、リンク先は消さない
    (work / "link_dir").symlink_to(outside)
    (work / "scenes/link_file.py").symlink_to(outside / "secret.txt")
    (work / "build").symlink_to(outside)
    assert runner.remove_symlinks(work) == 3
    assert not (work / "link_dir").exists() and not (work / "build").exists()
    assert (outside / "secret.txt").read_text() == "s"
    assert (work / "scenes/s01.py").exists()

    (work / "build").mkdir()
    (work / "build/final.mp4").write_bytes(b"old")
    (work / "media/videos/s01/1080p30").mkdir(parents=True)
    (work / "media/videos/s01/480p15").mkdir(parents=True)
    assert runner.remove_stale_outputs(work) is None
    assert not (work / "build").exists()
    assert not (work / "media/videos/s01/1080p30").exists()
    assert (work / "media/videos/s01/480p15").exists()


def test_drive_lock_is_separate_from_run_lock():
    assert runner.drive_lock_path("/home/emma/.local/share/localbench/run.lock") == Path(
        "/home/emma/.local/share/localbench/manimbench-drive.lock"
    )


def _init(session):
    return json.dumps({"type": "system", "subtype": "init", "session_id": session})


def _echo_command(*lines):
    # 渡した stream-json の行を標準出力へ書いて終わる偽の claude
    text = "\n".join(lines).replace("'", "")
    return ["sh", "-c", f"printf '%s\\n' '{text}'"]


def test_resume_command_replaces_prompt_and_resumes_session():
    base = ["/x/claude", "-p", "最初の指示", "--output-format", "stream-json"]
    assert runner.resume_command(base, "sess-1", "続けて") == [
        "/x/claude",
        "-p",
        "続けて",
        "--resume",
        "sess-1",
        "--output-format",
        "stream-json",
    ]
    with pytest.raises(ValueError):
        runner.resume_command(["/x/claude", "--version"], "s", "p")


def test_continuation_prompt_lists_missing_items_only():
    text = runner.continuation_prompt(["場面のコード（s03）", "REPORT.md"])
    assert "- 場面のコード（s03）\n- REPORT.md\n" in text
    assert "REPORT.md を書いて終えて" in text


def _stage_kwargs(paths, pages):
    return {
        "cwd": paths.video,
        "env": {"PATH": "/usr/bin:/bin"},
        "fetch": lambda url: usage.parse_prometheus_counters(next(pages)),
    }


def test_run_llm_stage_continues_stopped_model_until_deliverables_are_done(tmp_path):
    paths = runner.RunPaths(tmp_path)
    paths.video.mkdir()
    paths.logs.mkdir()
    checks = iter([["場面のコード（s03）"], []])
    calls = []

    def continue_command(session, prompt, container_name):
        calls.append((session, prompt, container_name))
        return _echo_command(_init("sess-2"), _assistant(_tool("t2", "Write")))

    llm = runner.run_llm_stage(
        _FakeServer(),
        _echo_command(_init("sess-1"), _assistant(_tool("t1", "Agent"))),
        paths,
        60,
        continue_command=continue_command,
        check_missing=lambda: next(checks),
        max_continuations=5,
        container_name="c-llm",
        **_stage_kwargs(paths, iter([METRICS_BEFORE, METRICS_AFTER])),
    )
    assert len(calls) == 1
    session, prompt, name = calls[0]
    assert session == "sess-1" and "場面のコード（s03）" in prompt and name == "c-llm-cont01"
    assert llm["completed"] is True and llm["continuations"] == 1 and llm["missing_deliverables"] == []
    assert [stop["missing"] for stop in llm["stops"]] == [["場面のコード（s03）"]]
    assert [(a["kind"], a["log"]) for a in llm["attempts"]] == [
        ("initial", "claude.jsonl"),
        ("continuation", "claude-cont01.jsonl"),
    ]
    assert llm["claude"]["tool_calls"] == 2 and llm["claude"]["subagent_launches"] == 1
    assert llm["server_tokens"]["tokens_predicted"] == 900
    assert runner.latest_session_id(paths.logs) == "sess-2"


def test_run_llm_stage_stops_continuing_at_the_limit(tmp_path):
    paths = runner.RunPaths(tmp_path)
    paths.video.mkdir()
    paths.logs.mkdir()
    llm = runner.run_llm_stage(
        _FakeServer(),
        _echo_command(_init("s")),
        paths,
        60,
        continue_command=lambda session, prompt, name: _echo_command(_init("s")),
        check_missing=lambda: ["REPORT.md"],
        max_continuations=2,
        **_stage_kwargs(paths, iter([METRICS_BEFORE, METRICS_AFTER])),
    )
    assert llm["continuations"] == 2 and len(llm["stops"]) == 3
    assert llm["missing_deliverables"] == ["REPORT.md"]
    # 上限まで促しても成果物がそろわなければ完走ではない
    assert llm["completed"] is False and llm["end_reason"] == "continuation_limit"


def test_run_llm_stage_resumes_previous_session_without_initial_command(tmp_path):
    paths = runner.RunPaths(tmp_path)
    paths.video.mkdir()
    paths.logs.mkdir()
    (paths.logs / "claude.jsonl").write_text(_init("old") + "\n")
    prompts = []

    def continue_command(session, prompt, name):
        prompts.append((session, prompt))
        return _echo_command(_init("old"))

    llm = runner.run_llm_stage(
        _FakeServer(),
        None,
        paths,
        600,
        continue_command=continue_command,
        check_missing=lambda: [],
        max_continuations=3,
        resume_session="old",
        resume_missing=["場面のコード（s01, s02）"],
        prior_elapsed_s=253.4,
        **_stage_kwargs(paths, iter([METRICS_BEFORE, METRICS_AFTER])),
    )
    assert prompts[0][0] == "old" and "場面のコード（s01, s02）" in prompts[0][1]
    assert [a["kind"] for a in llm["attempts"]] == ["continuation"]
    assert llm["stops"] == [] and llm["continuations"] == 1
    # 前の実行のログを上書きしない
    assert (paths.logs / "claude.jsonl").read_text() == _init("old") + "\n"


def test_merge_continued_llm_keeps_previous_stop_and_sums_usage():
    previous = {
        "elapsed_s": 253.4,
        "completed": True,
        "server_tokens": {
            "prompt_tokens": 100,
            "prompt_tokens_cached": 10,
            "tokens_predicted": 50,
            "prompt_seconds": 1.0,
            "tokens_predicted_seconds": 2.0,
            "counters": {"a_total": 1.0},
        },
        "claude": {"tool_calls": 29, "subagent_launches": 2, "tool_calls_by_name": {"Read": 29}},
    }
    continued = {
        "elapsed_s": 3600.0,
        "completed": True,
        "continuations": 1,
        "stops": [{"after_s": 1000.0, "missing": ["REPORT.md"]}],
        "attempts": [{"kind": "continuation"}],
        "missing_deliverables": [],
        "server_tokens": {
            "prompt_tokens": 5,
            "prompt_tokens_cached": 1,
            "tokens_predicted": 7,
            "prompt_seconds": 0.5,
            "tokens_predicted_seconds": 0.5,
            "counters": {"a_total": 2.0},
        },
        "claude": {"tool_calls": 100, "subagent_launches": 3, "tool_calls_by_name": {"Read": 40, "Write": 60}},
    }
    merged = runner.merge_continued_llm(
        previous, continued, previous_run_id="r-old", previous_missing=["場面のコード（s01）"]
    )
    assert merged["elapsed_s"] == 3853.4 and merged["continuations"] == 1
    assert merged["stops"] == [
        {"after_s": 253.4, "missing": ["場面のコード（s01）"], "run_id": "r-old"},
        {"after_s": 1000.0, "missing": ["REPORT.md"]},
    ]
    assert merged["attempts"][0]["run_id"] == "r-old" and merged["attempts"][0]["log"] == "claude.jsonl"
    assert merged["attempts"][0]["missing_after"] == ["場面のコード（s01）"]
    assert runner.known_logs(merged) == {"claude.jsonl"}
    assert merged["server_tokens"]["tokens_predicted"] == 57
    assert merged["server_tokens"]["counters"] == {"a_total": 3.0}
    assert merged["claude"]["tool_calls"] == 129 and merged["claude"]["tool_calls_by_name"] == {"Read": 69, "Write": 60}


def test_build_record_keeps_the_run_it_continued():
    record = runner.build_record(
        _ctx(), llm={"completed": True}, tts={}, engine_stats={}, topic="vit", llm_continued_from_run_id="r-old"
    )
    assert record.metrics["llm_continued_from_run_id"] == "r-old"


def test_continuation_blocker_reasons():
    base = {
        "last": {"exit_code": 0, "timed_out": False},
        "missing": ["REPORT.md"],
        "can_continue": True,
        "session": "s",
        "used_continuations": 0,
        "max_continuations": 2,
        "remaining_s": 10.0,
    }
    assert runner.continuation_blocker(**base) is None
    cases = {
        "timed_out": {"last": {"exit_code": None, "timed_out": True}},
        "error": {"last": {"exit_code": 1, "timed_out": False}},
        "deliverables_done": {"missing": []},
        "continuation_disabled": {"can_continue": False},
        "no_session": {"session": None},
        "continuation_limit": {"used_continuations": 2},
        "time_limit": {"remaining_s": 0.0},
    }
    for reason, change in cases.items():
        assert runner.continuation_blocker(**{**base, **change}) == reason


def test_run_llm_stage_does_not_continue_after_error_and_does_not_count_it_as_stop(tmp_path):
    paths = runner.RunPaths(tmp_path)
    paths.video.mkdir()
    paths.logs.mkdir()
    calls = []
    llm = runner.run_llm_stage(
        _FakeServer(),
        ["sh", "-c", f"echo '{_init('s')}'; exit 2"],
        paths,
        60,
        continue_command=lambda *args: calls.append(args) or _echo_command(_init("s")),
        check_missing=lambda: ["REPORT.md"],
        max_continuations=5,
        **_stage_kwargs(paths, iter([METRICS_BEFORE, METRICS_AFTER])),
    )
    assert calls == [] and llm["end_reason"] == "error"
    assert llm["stops"] == [] and llm["completed"] is False and llm["exit_code"] == 2


def test_run_llm_stage_resume_respects_previous_continuations_and_time(tmp_path):
    paths = runner.RunPaths(tmp_path)
    paths.video.mkdir()
    paths.logs.mkdir()
    calls = []
    common = {
        "continue_command": lambda *args: calls.append(args) or _echo_command(_init("s")),
        "check_missing": lambda: ["REPORT.md"],
        "resume_session": "s",
        "resume_missing": ["REPORT.md"],
    }
    by_count = runner.run_llm_stage(
        _FakeServer(),
        None,
        paths,
        60,
        max_continuations=20,
        prior_continuations=20,
        **common,
        **_stage_kwargs(paths, iter([METRICS_BEFORE, METRICS_AFTER])),
    )
    by_time = runner.run_llm_stage(
        _FakeServer(),
        None,
        paths,
        60,
        max_continuations=20,
        prior_elapsed_s=60.0,
        **common,
        **_stage_kwargs(paths, iter([METRICS_BEFORE, METRICS_AFTER])),
    )
    assert calls == []
    assert by_count["end_reason"] == "continuation_limit" and by_count["attempts"] == []
    assert by_time["end_reason"] == "time_limit" and by_time["completed"] is False


def test_merge_continued_llm_keeps_older_run_ids_in_chain():
    previous = {
        "elapsed_s": 500.0,
        "continuations": 1,
        "stops": [{"run_id": "r0", "after_s": 250.0, "missing": ["a"]}, {"after_s": 400.0, "missing": ["b"]}],
        "attempts": [
            {"run_id": "r0", "kind": "initial", "log": "claude.jsonl"},
            {"kind": "continuation", "log": "claude-cont01.jsonl"},
        ],
    }
    continued = {
        "elapsed_s": 10.0,
        "continuations": 1,
        "stops": [],
        "attempts": [{"kind": "continuation", "log": "claude-cont02.jsonl"}],
    }
    merged = runner.merge_continued_llm(previous, continued, previous_run_id="r1", previous_missing=["b"])
    assert [stop["run_id"] for stop in merged["stops"]] == ["r0", "r1"]
    assert [a.get("run_id") for a in merged["attempts"]] == ["r0", "r1", None]
    assert merged["continuations"] == 2
    assert runner.known_logs(merged) == {"claude.jsonl", "claude-cont01.jsonl", "claude-cont02.jsonl"}


def test_latest_claude_log_and_known_logs(tmp_path):
    assert runner.latest_claude_log(tmp_path) is None
    (tmp_path / "claude.jsonl").write_text("")
    assert runner.latest_claude_log(tmp_path) == "claude.jsonl"
    (tmp_path / "claude-cont01.jsonl").write_text("")
    (tmp_path / "claude-cont02.jsonl").write_text("")
    assert runner.latest_claude_log(tmp_path) == "claude-cont02.jsonl"
    # 続きを促す仕組みの前の記録は claude.jsonl だけを知っている。先に別の続きが動いていれば食い違う
    assert runner.latest_claude_log(tmp_path) not in runner.known_logs({"elapsed_s": 1.0})


def test_continuation_condition_mismatches_compare_llm_conditions_only():
    environment = {"engine_commit": "e1", "harness_version": "2.1", "bundle_json_sha256": "b", "sandbox_image": "u"}
    config = {"server": {"id": "s", "args": {"ctx-size": 81920}}, "bench": {"topic": "vit", "llm_time_limit_s": 28800}}
    source = RunRecord(
        **{
            **{k: v for k, v in vars(_ctx()).items() if k not in ("config", "environment")},
            "status": "incomplete",
            "environment": {**environment, "localbench_commit": "old"},
            "config": config,
        }
    )
    ctx = runner.RunContext(
        **{
            **vars(_ctx()),
            "environment": {**environment, "localbench_commit": "new"},
            "config": {**config, "bench": {**config["bench"], "llm_max_continuations": 20}},
        }
    )
    assert runner.continuation_condition_mismatches(source, ctx) == []
    changed = runner.RunContext(
        **{
            **vars(ctx),
            "engine_id": "other",
            "environment": {**environment, "harness_version": "2.2"},
            "config": {
                **ctx.config,
                "weights": {"id": "w", "path": "/mnt/models/other"},
                "server": {"id": "s", "args": {"ctx-size": 65536}},
            },
        }
    )
    assert runner.continuation_condition_mismatches(source, changed) == [
        "engine_id",
        "environment.harness_version",
        "config.weights",
        "config.server",
    ]


def test_run_llm_stage_treats_time_limit_between_attempts_as_timed_out(tmp_path):
    paths = runner.RunPaths(tmp_path)
    paths.video.mkdir()
    paths.logs.mkdir()

    def slow_check():
        time.sleep(0.6)
        return ["REPORT.md"]

    llm = runner.run_llm_stage(
        _FakeServer(),
        _echo_command(_init("s")),
        paths,
        0.5,
        continue_command=lambda *args: _echo_command(_init("s")),
        check_missing=slow_check,
        max_continuations=5,
        **_stage_kwargs(paths, iter([METRICS_BEFORE, METRICS_AFTER])),
    )
    assert llm["end_reason"] == "time_limit" and llm["timed_out"] is True and llm["completed"] is False
    # 止まった時点は claude が終わった時点で、その後の検査（0.6 秒）を含まない
    assert llm["stops"][0]["after_s"] < 0.6


def test_run_llm_stage_over_time_limit_is_never_completed(tmp_path):
    paths = runner.RunPaths(tmp_path)
    paths.video.mkdir()
    paths.logs.mkdir()

    def slow_done():
        time.sleep(0.6)
        return []

    llm = runner.run_llm_stage(
        _FakeServer(),
        _echo_command(_init("s")),
        paths,
        0.5,
        check_missing=slow_done,
        **_stage_kwargs(paths, iter([METRICS_BEFORE, METRICS_AFTER])),
    )
    # 成果物がそろっても、上限を超えていれば時間切れ
    assert llm["end_reason"] == "time_limit" and llm["timed_out"] is True and llm["completed"] is False


def test_merge_stream_summaries_keeps_unknown_turns_unknown():
    known = {"num_turns": 3, "tool_calls": 1}
    assert usage.merge_stream_summaries([known, {"num_turns": 2}])["num_turns"] == 5
    assert usage.merge_stream_summaries([known, {"num_turns": None}])["num_turns"] is None


def test_complete_video_uploaded_protects_finished_video_from_partial_one():
    finished = _uploaded_record("r1", "w", "s", "t", True)
    partial = _uploaded_record("r2", "w", "s", "t", True)
    partial.status = "incomplete"
    assert runner.complete_video_uploaded([finished], weights_id="w", server_id="s", tts_id="t") == "r1"
    assert runner.complete_video_uploaded([partial], weights_id="w", server_id="s", tts_id="t") is None
    assert runner.complete_video_uploaded([finished], weights_id="w", server_id="other", tts_id="t") is None
