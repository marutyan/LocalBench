"""ハーネスの導入が dotfiles と切り離された場所だけを使い、版を固定することを確かめる。"""

from pathlib import Path

from omegaconf import OmegaConf

from localbench.harness import install as inst

CONF = Path(__file__).resolve().parents[1] / "conf"
ROOT = Path("/home/emma/.local/share/localbench/harnesses")
# dotfiles で管理している場所。導入でも実行でもここを HOME や設定の置き場にしてはいけない
DOTFILES = ["/home/emma/.claude", "/home/emma/.codex", "/home/emma/.gemini", "/home/emma/.agents"]


def _harness(name):
    return OmegaConf.to_container(OmegaConf.load(CONF / "harness" / f"{name}.yaml"), resolve=True)


def test_every_harness_pins_a_version_and_installs_under_its_own_prefix():
    for path in sorted((CONF / "harness").glob("*.yaml")):
        harness = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        spec = harness["install"]
        assert spec["kind"] in {"npm", "pip"} and spec["version"], path.name
        where = inst.layout(ROOT, harness)
        assert where.prefix == ROOT / harness["id"] / str(spec["version"])
        for command in inst.install_commands(ROOT, harness, "uv"):
            # npm の -g（全体への導入）は使わない
            assert "-g" not in command and "--global" not in command


def test_harbor_agents_use_the_same_versions_as_harness_installs():
    # 接続確認（conf/harness）とコードベンチ（conf/harbor/agents）で、別の版のハーネスを測らないようにする
    installed = {
        data["id"]: str(data["install"]["version"])
        for data in (OmegaConf.load(p) for p in (CONF / "harness").glob("*.yaml"))
    }
    in_containers = {
        data["id"]: str(data["kwargs"]["version"])
        for data in (OmegaConf.load(p) for p in (CONF / "harbor" / "agents").glob("*.yaml"))
    }
    # Hermes Agent だけは Harbor が git tag で導入する。PyPI の 0.19.0 に当たる tag が v2026.7.20（agents の注記を参照）
    assert (installed.pop("hermes-agent"), in_containers.pop("hermes-agent")) == ("0.19.0", "v2026.7.20")
    assert in_containers == installed


def test_npm_install_uses_prefix_and_exact_version():
    commands = inst.install_commands(ROOT, _harness("codex"), "uv")
    assert commands == [
        ["npm", "install", "--prefix", str(ROOT / "codex/0.179.0"), "--no-fund", "--no-audit", "@openai/codex@0.179.0"]
    ]
    assert inst.layout(ROOT, _harness("codex")).bin_path == ROOT / "codex/0.179.0/node_modules/.bin/codex"


def test_pip_install_uses_a_dedicated_venv():
    commands = inst.install_commands(ROOT, _harness("mini_swe_agent"), "/usr/bin/uv")
    prefix = ROOT / "mini-swe-agent/3.1.0"
    assert commands[0] == ["/usr/bin/uv", "venv", "--python", "3.12", str(prefix)]
    assert commands[1][-1] == "mini-swe-agent==3.1.0" and str(prefix / "bin/python") in commands[1]


def test_sandbox_env_never_points_at_the_real_home_or_dotfiles():
    env = inst.sandbox_env(ROOT, ROOT / "_runtimes/node-v24.24.0-linux-x64")
    assert env["HOME"] == str(ROOT / "_home")
    for key, value in env.items():
        if key == "PATH":
            assert "/home/emma/.local/bin" not in value.split(":")
            continue
        assert not any(value.startswith(d) for d in DOTFILES), key
        if value.startswith("/home/emma"):
            assert value.startswith(str(ROOT)), key


def test_harbor_tool_installs_into_isolated_venv_without_uv_tool_install():
    harbor = OmegaConf.to_container(OmegaConf.load(CONF / "tool/harbor.yaml"), resolve=True)
    where = inst.layout(ROOT, harbor)
    assert where.prefix == Path("/home/emma/.local/share/localbench/harnesses/harbor/0.30.0")
    assert where.bin_path == Path("/home/emma/.local/share/localbench/harnesses/harbor/0.30.0/bin/harbor")
    commands = inst.install_commands(ROOT, harbor, "/usr/bin/uv")
    assert commands == [
        ["/usr/bin/uv", "venv", "--python", "3.12", "/home/emma/.local/share/localbench/harnesses/harbor/0.30.0"],
        [
            "/usr/bin/uv",
            "pip",
            "install",
            "--python",
            "/home/emma/.local/share/localbench/harnesses/harbor/0.30.0/bin/python",
            "harbor==0.30.0",
        ],
    ]
    # ~/.local/bin へ書き込む uv tool install は使わない
    assert all("tool" not in cmd for cmd in commands)


def test_harness_cli_loads_both_harnesses_and_tools():
    from localbench.harness.cli import load_installables

    ids = [item["id"] for item in load_installables(CONF)]
    assert "harbor" in ids
    assert "claude-code" in ids
    assert len(ids) == 9


def test_probe_disables_harbor_telemetry(monkeypatch):
    import subprocess

    from localbench.harness import cli as harness_cli

    seen_env = {}

    def fake_run(cmd, *, env, capture_output, text, timeout):
        seen_env.update(env)
        return subprocess.CompletedProcess(cmd, 0, stdout="0.30.0\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    version = harness_cli._probe(Path("/x/bin/harbor"), {"HOME": "/x/_home"})
    assert version == "0.30.0"
    assert seen_env["HARBOR_TELEMETRY"] == "off"
