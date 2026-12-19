"""接続確認の課題と、ハーネスごとの起動方法が一時ホームの中だけを使うことを確かめる。"""

from pathlib import Path

from localbench.harness import adapters, smoke


def test_smoke_task_fails_before_fix_and_passes_after(tmp_path):
    sha = smoke.create(tmp_path)
    assert smoke.verify(tmp_path, sha)[0] is False
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    assert smoke.verify(tmp_path, sha) == (True, "テストが通った")


def test_smoke_task_rejects_edited_test(tmp_path):
    sha = smoke.create(tmp_path)
    (tmp_path / "test_calc.py").write_text('print("OK")\n')
    assert smoke.verify(tmp_path, sha) == (False, "test_calc.py が変更された")


def _ctx(tmp_path: Path) -> adapters.RunContext:
    return adapters.RunContext(
        bin_path=Path("/h/bin/x"),
        prefix=Path("/h"),
        run_home=tmp_path / "home",
        workdir=tmp_path / "work",
        base_url="http://127.0.0.1:5555",
        model="local",
        prompt=smoke.PROMPT,
        context_window=81920,
    )


def test_claude_code_points_config_dir_into_run_home(tmp_path):
    inv = adapters.ADAPTERS["claude-code"](_ctx(tmp_path))
    assert inv.env["CLAUDE_CONFIG_DIR"] == str(tmp_path / "home/.claude")
    # Anthropic Messages API はクライアントが /v1/messages を付けるので、根の URL を渡す
    assert inv.env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:5555"
    assert "--dangerously-skip-permissions" not in inv.command


def test_codex_writes_its_config_only_under_run_home(tmp_path):
    inv = adapters.ADAPTERS["codex"](_ctx(tmp_path))
    config = tmp_path / "home/.codex/config.toml"
    assert inv.env == {"CODEX_HOME": str(config.parent)}
    text = config.read_text()
    assert 'base_url = "http://127.0.0.1:5555/v1"' in text and 'wire_api = "responses"' in text
    # codex exec は承認の依頼を自動で却下するので、依頼を出さない設定にする
    assert text.index('approval_policy = "never"') < text.index("[model_providers.localbench]")


def test_every_adapter_keeps_its_files_and_env_inside_run_home(tmp_path):
    home = tmp_path / "home"
    for harness_id, adapter in adapters.ADAPTERS.items():
        home.mkdir(exist_ok=True)
        before = set(tmp_path.rglob("*"))
        inv = adapter(_ctx(tmp_path))
        created = set(tmp_path.rglob("*")) - before
        assert all(home in p.parents for p in created), harness_id
        for key, value in inv.env.items():
            if value.startswith("/"):
                assert value.startswith(str(home)), (harness_id, key)
        assert smoke.PROMPT in inv.command or smoke.PROMPT in inv.command[-5:], harness_id
