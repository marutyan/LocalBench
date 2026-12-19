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
