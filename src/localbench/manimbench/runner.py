"""ManimBench の1回の実行。

排他ロック → 本番停止 → llama-server 起動 → 作業場所の用意 → claude-code に解説動画の工程（手順7の見た目の確認まで）を
Docker コンテナの中で通しで行わせる → llama-server 停止 → LLM の成果物の検査 → TTS ごとに音声合成・仕上げの描画
（Docker コンテナの中）・結合 → 本番復帰 → Drive への転送 → 記録の保存、の順に進める。
モデルが成果物（台本、全場面のコードと試し描き、REPORT.md）をそろえずに返答を終えたら、同じ会話を
claude --resume で引き継いで続きを促す（全モデルで同じ回数の上限と、全体で数える時間の上限）。止まった時点と
そのとき足りなかった成果物は記録の llm.stops に残す。
--skip-llm では前の実行の <動画> を使い、TTS 以降だけを行う。
--continue-run では、途中で止まった前の実行の作業場所と会話を引き継いで続きを促し、別の記録として残す。

作業場所は課題一式の置き場の runs/<短い実行ID>/ に作る（記録の environment.run_dir）:
  home/      コンテナ内の一時ホーム（CLAUDE_CONFIG_DIR=home/.claude、Skill は home/.claude/skills/explainer-video）
  video/     Skill の <動画>。materials/ に一次資料の読み取り専用の写しを置く
  bin/       モデルと描画コンテナに見せるコマンド（uv だけ）
  logs/      claude の stream-json（最初の回は claude.jsonl、続きを促した回は claude-contNN.jsonl）、
             llama-server、検査、TTS、描画、結合、転送のログ
  tts/<TTS ID>/video/  video/ の写し。その TTS の音声、仕上げの描画、build/final.mp4 を作る
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from omegaconf import OmegaConf

from localbench import cli as bench_cli
from localbench import hostinfo, lock
from localbench.codebench.runner import DEFAULT_MAX_OUTPUT_TOKENS, new_run_id
from localbench.engines import build_server
from localbench.engines.base import InferenceServer
from localbench.harness import adapters
from localbench.harness import check as harness_check
from localbench.harness import install as inst
from localbench.manimbench import drive, outputs, usage
from localbench.production import ProductionPause
from localbench.records import RunRecord, save_record

log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONF_DIR = _REPO_ROOT / "conf"
# ベンチ設定の kind。conf/bench/*.yaml のうち、このベンチの実行役が扱うもの
BENCH_KIND = "manim"
# ベンチの指定が無いときに使う conf/bench/ の設定名
DEFAULT_BENCH = "manim_vit"
# 使うハーネス（ユーザーの決定: 補助Agentを起動できる Claude Code）。stream-json の集計もこのハーネスの形式に合わせる
HARNESS_ID = "claude-code"
# Claude Code に渡すモデル名。llama-server は読み込んだ1つのモデルで答える（接続確認と同じ値）
MODEL_ALIAS = "local"
# モデルに Web を使わせないため、Claude Code から外すツール（一次資料は手元の論文 PDF とページの画像だけ）
DISALLOWED_TOOLS = ("WebSearch", "WebFetch")
# 時間切れでプロセスグループを止めるとき、SIGTERM の後に SIGKILL を送るまで待つ秒数
_KILL_GRACE_S = 30
# docker kill が返るのを待つ上限（秒）。応答が無くてもホスト側の docker run を止められるようにする
_DOCKER_KILL_TIMEOUT_S = 30
# Docker コンテナ隔離の既定値（ベンチ設定に無い場合の補完。本番の値は conf/bench/manim_vit.yaml に置く）
DEFAULT_SANDBOX_IMAGE = "ubuntu:24.04"
DEFAULT_SANDBOX_RO_MOUNTS = ("/usr", "/etc")
DEFAULT_SANDBOX_TMPFS_MOUNTS = ("~",)
# コンテナ名に使える文字以外を置き換えるためのパターン
_CONTAINER_NAME_UNSAFE_RE = re.compile(r"[^a-zA-Z0-9_.-]")
# 仕上げの描画の画質のフォルダ名（render_scenes.py が -qh --fps 30 で media/videos/<モジュール名>/ の下に作る）
FINAL_QUALITY_DIR = "1080p30"
# prompt.md の中で実行役が埋める目印
_PROMPT_KEYS = ("video_dir", "materials_dir", "skill_dir", "env_dir")
# 途中で止まったモデルに続きを促す回数の既定の上限（ベンチ設定の llm_max_continuations が無い場合）。
# 時間の上限（llm_time_limit_s）は最初の回と続きの回を合わせて数える
DEFAULT_MAX_CONTINUATIONS = 20
# 続きを促した回の stream-json のファイル名の頭（claude-cont01.jsonl のように番号を付ける）
_CONTINUATION_LOG_PREFIX = "claude-cont"
# 作業場所へ写すときに除く Python のバイトコード（古いキャッシュを渡さず、bundle.json の sha256 と中身をそろえるため）
_COPY_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")

CommandRunner = Callable[..., subprocess.CompletedProcess]


# 課題一式（担当が emma に作る非公開の置き場）の中の各部分の場所
@dataclass(frozen=True)
class Bundle:
    root: Path

    @property
    def bundle_json(self) -> Path:
        return self.root / "bundle.json"

    @property
    def prompt(self) -> Path:
        return self.root / "prompt.md"

    @property
    def skill_dir(self) -> Path:
        return self.root / "skill" / "explainer-video"

    @property
    def env_dir(self) -> Path:
        return self.root / "env"

    def materials(self, topic: str) -> Path:
        return self.root / "materials" / topic

    def synthesize(self, tts_id: str) -> Path:
        return self.root / "tts" / tts_id / "synthesize.sh"


# 1回の実行の作業場所（課題一式の置き場の runs/<実行ID>/）
@dataclass(frozen=True)
class RunPaths:
    root: Path

    @property
    def home(self) -> Path:
        return self.root / "home"

    @property
    def skill(self) -> Path:
        return self.home / ".claude" / "skills" / "explainer-video"

    @property
    def video(self) -> Path:
        return self.root / "video"

    @property
    def bin(self) -> Path:
        return self.root / "bin"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def tts_video(self, tts_id: str) -> Path:
        return self.root / "tts" / tts_id / "video"

    def tts_home(self, tts_id: str) -> Path:
        """仕上げの描画コンテナの HOME。LLM の一時ホームとは分け、描画コンテナに LLM の設定を見せない。"""
        return self.root / "tts" / tts_id / "home"


def missing_bundle_parts(bundle: Bundle, topic: str, tts_ids: Sequence[str], *, need_llm: bool) -> list[str]:
    """実行に要る課題一式の部分のうち、無いものを返す。TTS だけをやり直す場合は LLM の工程の部分を求めない。"""
    required = [bundle.bundle_json, bundle.skill_dir, bundle.env_dir, *(bundle.synthesize(t) for t in tts_ids)]
    if need_llm:
        required += [bundle.prompt, bundle.materials(topic)]
    return [str(p) for p in required if not p.exists()]


def sha256_file(path: Path) -> str:
    """ファイルの sha256。課題一式の版（bundle.json）の識別に使う。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tts_configs(conf_dir: Path = _CONF_DIR) -> dict[str, dict[str, Any]]:
    """conf/tts/*.yaml をすべて読み、TTS ID をキーにした辞書で返す。"""
    configs = {}
    for path in sorted((conf_dir / "tts").glob("*.yaml")):
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        configs[str(data["id"])] = data
    return configs


def select_tts(configs: Mapping[str, dict[str, Any]], tts_ids: Sequence[str]) -> list[dict[str, Any]]:
    """指定された TTS ID の設定を、重複を除いて指定の順に返す。"""
    unknown = [t for t in tts_ids if t not in configs]
    if unknown:
        raise ValueError(f"TTS ID が無い: {', '.join(unknown)}（あるもの: {', '.join(sorted(configs))}）")
    return [configs[t] for t in dict.fromkeys(tts_ids)]


def render_prompt(template: str, **values: Path) -> str:
    """prompt.md の {video_dir} などの目印を絶対パスで埋める。

    本文に Python の波括弧が含まれてもよいよう、str.format ではなく目印ごとの置き換えにする。
    """
    text = template
    for key in _PROMPT_KEYS:
        text = text.replace("{" + key + "}", str(values[key]))
    return text


def manim_server_config(server_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """推論サーバ設定の写しを作り、127.0.0.1 の空きポートで待ち受け、/metrics を有効にする。元の設定は変えない。"""
    copied = copy.deepcopy(dict(server_cfg))
    copied["engine"] = {**copied["engine"], "host": "127.0.0.1", "port": 0}
    copied["args"] = {**copied["args"], "metrics": True}
    return copied


def bench_env(env_dir: Path, materials_dir: Path, jp_font: str) -> dict[str, str]:
    """Skill の本文とスクリプトが読む環境変数（課題一式の取り決め）。"""
    return {
        "MANIMBENCH_ENV": str(env_dir),
        "MANIMBENCH_MATERIALS": str(materials_dir),
        "EXPLAINER_JP_FONT": jp_font,
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def resolve_max_output_tokens(bench: Mapping[str, Any]) -> int:
    """ベンチ設定の max_output_tokens を返す。設定に無ければコードベンチと同じ既定値を使う。"""
    value = bench.get("max_output_tokens")
    return DEFAULT_MAX_OUTPUT_TOKENS if value is None else int(value)


def claude_invocation(
    bin_path: Path,
    prefix: Path,
    run_home: Path,
    video_dir: Path,
    base_url: str,
    prompt: str,
    window: int,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> adapters.Invocation:
    """claude -p を stream-json で、権限の確認なしに動かすコマンドと、足す環境変数を作る。

    接続先と設定の置き場は接続確認の起動方法（adapters の claude-code）と同じ値を使い、
    認識しないモデル名に対する文脈長と出力上限はコードベンチ（Harbor）と同じ変数で渡す。
    """
    ctx = adapters.RunContext(
        bin_path, prefix, run_home, video_dir, base_url, MODEL_ALIAS, prompt, window, max_output_tokens
    )
    env = {
        **adapters.ADAPTERS[HARNESS_ID](ctx).env,
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(window),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_output_tokens),
    }
    command = [
        str(bin_path),
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        # -p で stream-json を出すには --verbose が要る
        "--verbose",
        # 作業場所は一時ホームと実行ごとのフォルダなので、確認なしで全ての操作を許す
        "--dangerously-skip-permissions",
        "--disallowedTools",
        ",".join(DISALLOWED_TOOLS),
    ]
    return adapters.Invocation(command, env)


def continuation_prompt(missing: Sequence[str]) -> str:
    """途中で止まったモデルへ送る、続きを促す文。実行役が調べて足りなかった成果物を並べ、それ以外の手がかりは足さない。"""
    items = "\n".join(f"- {item}" for item in missing)
    return (
        "作業がまだ終わっていません。実行役が動画の出力ディレクトリを調べたところ、次がまだできていません。\n"
        f"{items}\n"
        "最初の指示と Skill の手順に従って残りの工程を続け、最後に REPORT.md を書いて終えてください。"
        "ユーザーへの質問はせず、判断が要る所は自分で決めて進めてください。"
    )


def resume_command(command: Sequence[str], session: str, prompt: str) -> list[str]:
    """`claude -p <最初の指示> ...` のコマンドを、会話 session を引き継いで prompt を送る形に変える。"""
    if len(command) < 3 or command[1] != "-p":
        raise ValueError(f"claude -p のコマンドではない: {command[:2]}")
    return [command[0], "-p", prompt, "--resume", session, *command[3:]]


def make_read_only(root: Path) -> None:
    """root の下のファイルとフォルダから書き込みの権限を外す。モデルに一次資料を書き換えさせないため。"""
    for path in [*sorted(root.rglob("*"), reverse=True), root]:
        mode = path.stat().st_mode
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def prepare_workspace(bundle: Bundle, topic: str, paths: RunPaths) -> None:
    """一時ホームへ Skill を写し、<動画>/materials へ一次資料を読み取り専用で写す。

    古いバイトコードを渡さず bundle.json の sha256 と中身をそろえるため、__pycache__ と *.pyc は写さない。
    """
    shutil.copytree(bundle.skill_dir, paths.skill, ignore=_COPY_IGNORE)
    paths.video.mkdir(parents=True)
    shutil.copytree(bundle.materials(topic), paths.video / "materials", ignore=_COPY_IGNORE)
    make_read_only(paths.video / "materials")


# LLM の工程と仕上げの描画を隔離する Docker コンテナの共通設定
@dataclass(frozen=True)
class SandboxConfig:
    image: str
    ro_mounts: tuple[Path, ...]
    tmpfs_mounts: tuple[Path, ...]
    docker_bin: str = "docker"


def resolve_sandbox_config(bench: Mapping[str, Any]) -> SandboxConfig:
    """ベンチ設定から Docker コンテナの image とホスト側のマウント設定を読む。"""
    image = str(bench.get("sandbox_image") or DEFAULT_SANDBOX_IMAGE)
    raw_ro = bench.get("sandbox_ro_mounts")
    ro = tuple(Path(str(p)).expanduser() for p in (DEFAULT_SANDBOX_RO_MOUNTS if raw_ro is None else raw_ro))
    raw_tmpfs = bench.get("sandbox_tmpfs_mounts")
    tmpfs = tuple(Path(str(p)).expanduser() for p in (DEFAULT_SANDBOX_TMPFS_MOUNTS if raw_tmpfs is None else raw_tmpfs))
    return SandboxConfig(image=image, ro_mounts=ro, tmpfs_mounts=tmpfs)


def _container_token(text: str) -> str:
    return _CONTAINER_NAME_UNSAFE_RE.sub("-", text)


def llm_container_name(short_id: str) -> str:
    """LLM の工程を動かす Docker コンテナ名。時間切れや中断時の docker kill に使う。"""
    return f"localbench-manim-{_container_token(short_id)}-llm"


def render_container_name(short_id: str, tts_id: str) -> str:
    """仕上げの描画を動かす Docker コンテナ名。中断時の docker kill に使う。"""
    return f"localbench-manim-{_container_token(short_id)}-render-{_container_token(tts_id)}"


def current_docker_user() -> str:
    """ホストと同じ uid:gid。コンテナが作るファイルの所有者をホストのユーザーにそろえる。"""
    return f"{os.getuid()}:{os.getgid()}"


def read_venv_python_home(env_dir: Path) -> Path | None:
    """env/.venv/pyvenv.cfg の `home = ...` から Python の bin ディレクトリを読む。無ければ None。"""
    cfg = env_dir / ".venv" / "pyvenv.cfg"
    if not cfg.is_file():
        return None
    for line in cfg.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "home":
            raw = value.strip()
            return Path(raw) if raw else None
    return None


def _is_covered(path: Path, parents: Sequence[Path]) -> bool:
    return any(path == parent or path.is_relative_to(parent) for parent in parents)


def venv_python_mounts(env_dir: Path, covered_ro: Sequence[Path] = ()) -> list[Path]:
    """env/.venv が参照する Python 実行環境のディレクトリを返す（既に ro マウントに含まれる場所は除く）。

    uv 管理の Python は `<python_dir>/bin` が pyvenv.cfg の home に入り、`<python_dir>` 自体が
    バージョン固定ディレクトリへのシンボリックリンクのことがあるため、実体も合わせて返す。
    """
    py_home = read_venv_python_home(env_dir)
    if py_home is None:
        return []
    py_root = py_home.parent if py_home.name == "bin" else py_home
    candidates = [py_root]
    try:
        if py_root.is_symlink():
            candidates.append(py_root.resolve())
    except OSError:
        pass
    mounts: list[Path] = []
    for path in candidates:
        if _is_covered(path, covered_ro) or path in mounts:
            continue
        mounts.append(path)
    return mounts


def docker_run_command(
    sandbox: SandboxConfig,
    *,
    container_name: str,
    user: str,
    network: str,
    workdir: Path,
    rw_mounts: Sequence[Path],
    ro_mounts: Sequence[Path],
    env: Mapping[str, str],
    inner_command: Sequence[str],
) -> list[str]:
    """ホストと同じパス構成で隔離実行する `docker run` コマンドを組み立てる。"""
    command = [
        sandbox.docker_bin,
        "run",
        "--rm",
        "--name",
        container_name,
        "--user",
        user,
        "--network",
        network,
        "-w",
        str(workdir),
    ]
    base_ro = list(sandbox.ro_mounts)
    for path in base_ro:
        command += ["-v", f"{path}:{path}:ro"]
    for path in sandbox.tmpfs_mounts:
        command += ["--tmpfs", str(path)]
    seen_rw: list[Path] = []
    for path in rw_mounts:
        if path not in seen_rw:
            seen_rw.append(path)
            command += ["-v", f"{path}:{path}"]
    seen_ro: list[Path] = list(base_ro)
    for path in ro_mounts:
        if _is_covered(path, seen_ro):
            continue
        seen_ro.append(path)
        command += ["-v", f"{path}:{path}:ro"]
    for key, value in env.items():
        command += ["-e", f"{key}={value}"]
    command.append(sandbox.image)
    command.extend(inner_command)
    return command


def llm_docker_command(
    sandbox: SandboxConfig,
    *,
    container_name: str,
    user: str,
    paths: RunPaths,
    bundle: Bundle,
    harness_prefix: Path,
    node_dir: Path,
    uv_bin: Path,
    env: Mapping[str, str],
    inner_command: Sequence[str],
) -> list[str]:
    """LLM の工程（claude）を Docker コンテナの中で動かすコマンドを組み立てる。

    drive.json、課題一式の tts/ や skill/、実ホームのその他はマウントしない。書き込めるのは一時ホームと <動画> だけで、
    実行役のログ（logs/）と、モデルに見せる bin/ は書き換えさせない
    （ログは記録の元になり、bin/ はコマンドの選択に効くため）。
    """
    ro_mounts = [
        bundle.env_dir,
        *venv_python_mounts(bundle.env_dir, sandbox.ro_mounts),
        harness_prefix,
        node_dir,
        uv_bin,
        paths.bin,
    ]
    return docker_run_command(
        sandbox,
        container_name=container_name,
        user=user,
        network="host",
        workdir=paths.video,
        rw_mounts=[paths.home, paths.video],
        ro_mounts=ro_mounts,
        env=env,
        inner_command=inner_command,
    )


def render_container_env(
    paths: RunPaths, home: Path, env_dir: Path, materials_dir: Path, jp_font: str
) -> dict[str, str]:
    """仕上げの描画コンテナへ -e で渡す環境変数。ホストの環境変数や実ホームは渡さない。"""
    return {
        **inst.sandbox_env(paths.root, None, home=home, extra_path=paths.bin),
        **bench_env(env_dir, materials_dir, jp_font),
    }


def render_docker_command(
    sandbox: SandboxConfig,
    *,
    container_name: str,
    user: str,
    paths: RunPaths,
    work: Path,
    bundle: Bundle,
    uv_bin: Path,
    render_jobs: int,
    jp_font: str,
) -> list[str]:
    """仕上げの描画（render_scenes.py）を Docker コンテナの中で動かすコマンドを組み立てる。

    モデルが書いた場面のコードを実行するためネットワークを切り、必要な読み取り専用パスだけを見せる。
    """
    ro_mounts = [
        bundle.env_dir,
        *venv_python_mounts(bundle.env_dir, sandbox.ro_mounts),
        bundle.skill_dir,
        uv_bin,
        paths.bin,
    ]
    inner_command = [
        "python3",
        str(bundle.skill_dir / "scripts" / "build" / "render_scenes.py"),
        str(work),
        "--jobs",
        str(render_jobs),
    ]
    home = work.parent / "home"
    env = render_container_env(paths, home, bundle.env_dir, work / "materials", jp_font)
    return docker_run_command(
        sandbox,
        container_name=container_name,
        user=user,
        network="none",
        workdir=work,
        rw_mounts=[work, home],
        ro_mounts=ro_mounts,
        env=env,
        inner_command=inner_command,
    )


def run_in_container(
    command: Sequence[str],
    *,
    container_name: str | None,
    stdout_path: Path,
    stderr_path: Path | None = None,
    time_limit_s: float | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    docker_bin: str = "docker",
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    run_cmd: CommandRunner = subprocess.run,
    grace_s: float = _KILL_GRACE_S,
) -> tuple[int | None, bool, float]:
    """コマンドを別セッションで動かし、時間切れや例外では docker kill とプロセスグループ停止を行う。

    stderr_path が None のときは標準エラーを stdout_path へまとめて書く。
    戻り値は (終了コード または 時間切れ時 None, 時間切れか, 経過秒)。
    """
    started = time.monotonic()
    timed_out = False
    completed_normally = False
    with contextlib.ExitStack() as stack:
        out = stack.enter_context(stdout_path.open("w"))
        err = stack.enter_context(stderr_path.open("w")) if stderr_path is not None else subprocess.STDOUT
        process = popen(
            list(command),
            cwd=cwd,
            env=None if env is None else dict(env),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            process.wait(timeout=time_limit_s)
            completed_normally = True
        except subprocess.TimeoutExpired:
            timed_out = True
            log.warning("%s の実行が上限 %s 秒を超えたので止める", container_name or command[0], time_limit_s)
        finally:
            if not completed_normally and container_name:
                _kill_container(container_name, docker_bin=docker_bin, run_cmd=run_cmd)
            _stop_process_group(process, grace_s=grace_s)
    return (None if timed_out else process.returncode), timed_out, round(time.monotonic() - started, 1)


def _kill_container(
    container_name: str, *, docker_bin: str = "docker", run_cmd: CommandRunner = subprocess.run
) -> None:
    """時間切れや例外で止めた Docker コンテナを終了させ、残っていないことを確かめる。

    既に止まっていれば失敗にしない。止められたか確かめられない場合は ContainerStopError を出し、
    コンテナが動いたまま本番の復帰や後の工程へ進まないようにする（実行は failed として記録される）。
    """
    try:
        run_cmd(
            [docker_bin, "kill", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            timeout=_DOCKER_KILL_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("docker kill %s に失敗した: %s", container_name, exc)
    try:
        listed = run_cmd(
            [docker_bin, "ps", "-q", "--filter", f"name=^/{container_name}$"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=_DOCKER_KILL_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ContainerStopError(f"コンテナ {container_name} が止まったか確かめられない: {exc}") from exc
    if listed.returncode != 0:
        raise ContainerStopError(
            f"コンテナ {container_name} が止まったか確かめられない（docker ps の終了コード {listed.returncode}）"
        )
    if (listed.stdout or "").strip():
        raise ContainerStopError(f"コンテナ {container_name} を止められなかった")


class ContainerStopError(RuntimeError):
    """隔離に使った Docker コンテナを止められなかった、または止まったか確かめられなかったことを表す。"""


def run_claude(
    command: Sequence[str],
    logs_dir: Path,
    time_limit_s: float,
    *,
    container_name: str | None = None,
    docker_bin: str = "docker",
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    run_cmd: CommandRunner = subprocess.run,
    grace_s: float = _KILL_GRACE_S,
    log_stem: str = "claude",
) -> dict[str, Any]:
    """claude（Docker コンテナ内）を動かし、stream-json を logs/<log_stem>.jsonl へ書く。

    時間の上限を超えた場合や例外・シグナルで中断した場合は、docker kill とホスト側のプロセスグループ停止を行う。
    """
    exit_code, timed_out, elapsed_s = run_in_container(
        command,
        container_name=container_name,
        stdout_path=logs_dir / f"{log_stem}.jsonl",
        stderr_path=logs_dir / f"{log_stem}.stderr.txt",
        time_limit_s=time_limit_s,
        cwd=cwd,
        env=env,
        docker_bin=docker_bin,
        popen=popen,
        run_cmd=run_cmd,
        grace_s=grace_s,
    )
    return {"exit_code": exit_code, "timed_out": timed_out, "elapsed_s": elapsed_s}


def _pgid_alive(pgid: int) -> bool:
    """プロセスグループ pgid に生きているプロセスが1つ以上あるか。"""
    if pgid <= 0 or pgid == os.getpgrp():
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _signal_group(process: subprocess.Popen, sig: signal.Signals) -> None:
    pgid = process.pid
    if pgid > 0 and pgid != os.getpgrp():
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)
        return
    # 別セッションで動いていない偽プロセスなどの場合は対象プロセスだけへ送る
    if process.poll() is None:
        if sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()


def _stop_process_group(
    process: subprocess.Popen,
    *,
    grace_s: float = _KILL_GRACE_S,
    poll_interval_s: float = 0.05,
) -> None:
    """プロセスグループへ SIGTERM を送り、親と子プロセスがすべて終わるまで猶予を待ってから SIGKILL を送る。

    親が先に終わってもグループ内に残った子プロセスがいれば、猶予の後にグループ全体へ SIGKILL を送る。
    """
    pgid = process.pid
    if process.poll() is not None and not _pgid_alive(pgid):
        return
    _signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while True:
        if process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=min(remaining, poll_interval_s))
        if process.poll() is not None and not _pgid_alive(pgid):
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(min(poll_interval_s, max(0.0, deadline - time.monotonic())))
    _signal_group(process, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=5)


def fetch_metrics(base_url: str) -> dict[str, float]:
    """llama-server の /metrics を読む（起動オプション --metrics が要る）。"""
    response = httpx.get(f"{base_url}/metrics", timeout=30)
    response.raise_for_status()
    return usage.parse_prometheus_counters(response.text)


def next_continuation_stem(logs_dir: Path) -> str:
    """続きを促す回の stream-json のファイル名（拡張子なし）。前の回のログを上書きしないよう、空いた番号を使う。"""
    number = 1
    while (logs_dir / f"{_CONTINUATION_LOG_PREFIX}{number:02d}.jsonl").exists():
        number += 1
    return f"{_CONTINUATION_LOG_PREFIX}{number:02d}"


def latest_session_id(logs_dir: Path) -> str | None:
    """作業場所のログから、最後に動いた回の会話の ID を読む（claude.jsonl、claude-contNN.jsonl の順に見る）。"""
    session = None
    for path in [logs_dir / "claude.jsonl", *sorted(logs_dir.glob(f"{_CONTINUATION_LOG_PREFIX}[0-9]*.jsonl"))]:
        if path.is_file():
            with path.open() as lines:
                session = usage.session_id(lines) or session
    return session


# 続きの回のコマンドを作る関数: (会話の ID, 促す文, コンテナ名) → docker run のコマンド
ContinueCommand = Callable[[str, str, str], Sequence[str]]


def continuation_blocker(
    *,
    last: Mapping[str, Any] | None,
    missing: Sequence[str],
    can_continue: bool,
    session: str | None,
    used_continuations: int,
    max_continuations: int,
    remaining_s: float,
) -> str | None:
    """続きを促さずに LLM の工程を終える理由（記録の llm.end_reason）。続きを促せるなら None。

    続きを促すのは、モデルが自分で返答を終えた（終了コード 0）のに成果物が足りない場合だけにする。
    claude や Docker の異常終了は「モデルが途中で止まった」とは扱わず、そこで終える。
    """
    if last is not None and last.get("timed_out"):
        return "timed_out"
    if last is not None and last.get("exit_code") != 0:
        return "error"
    if not missing:
        return "deliverables_done"
    if not can_continue:
        return "continuation_disabled"
    if session is None:
        return "no_session"
    if used_continuations >= max_continuations:
        return "continuation_limit"
    if remaining_s <= 0:
        return "time_limit"
    return None


def run_llm_stage(
    server: InferenceServer,
    command: Sequence[str] | None,
    paths: RunPaths,
    time_limit_s: float,
    *,
    continue_command: ContinueCommand | None = None,
    check_missing: Callable[[], list[str]] | None = None,
    max_continuations: int = 0,
    resume_session: str | None = None,
    resume_missing: Sequence[str] = (),
    prior_elapsed_s: float = 0.0,
    prior_continuations: int = 0,
    container_name: str | None = None,
    docker_bin: str = "docker",
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    fetch: Callable[[str], dict[str, float]] = fetch_metrics,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    run_cmd: CommandRunner = subprocess.run,
    grace_s: float = _KILL_GRACE_S,
) -> dict[str, Any]:
    """LLM の工程を動かし、経過時間、llama-server の /metrics の前後差、stream-json の集計を返す。

    claude が終わるたびに check_missing で成果物を調べ、モデルが成果物をそろえずに返答を終えていれば、同じ会話を
    引き継いで続きを促す。続きを促す前に、毎回 continuation_blocker で時間と回数の上限を確かめる。時間の上限は
    prior_elapsed_s（前の実行で使った時間）と、回数の上限は prior_continuations（前の実行で促した回数）と合わせて
    数え、経過時間は回の間の検査も含む実時間で測る。resume_session を渡すと、最初の回（command）を動かさず、
    その会話へ resume_missing（前の実行で足りなかった成果物）を並べて続きを促すところから始める。
    """
    before = fetch(server.base_url)
    started = time.monotonic()
    attempts: list[dict[str, Any]] = []
    session = resume_session
    missing = list(resume_missing)
    end_reason: str | None = None

    def remaining_s() -> float:
        return time_limit_s - prior_elapsed_s - (time.monotonic() - started)

    while True:
        # 上限の確認と起動に同じ残り時間を使う（確認の後に期限を過ぎても負の時間で起動しない）
        remaining = remaining_s()
        if attempts or resume_session is not None:
            end_reason = continuation_blocker(
                last=attempts[-1] if attempts else None,
                missing=missing,
                can_continue=continue_command is not None,
                session=session,
                used_continuations=prior_continuations + sum(a["kind"] == "continuation" for a in attempts),
                max_continuations=max_continuations,
                remaining_s=remaining,
            )
            if end_reason is not None:
                break
            assert continue_command is not None and session is not None
            if attempts:
                log.warning("モデルが成果物をそろえずに止まった（足りないもの: %s）。続きを促す", "、".join(missing))
            stem = next_continuation_stem(paths.logs)
            name = f"{container_name or 'localbench-manim'}-{stem.removeprefix('claude-')}"
            current = list(continue_command(session, continuation_prompt(missing), name))
            kind = "continuation"
        else:
            assert command is not None
            stem, name, current, kind = "claude", container_name, list(command), "initial"
        # 起動の直前に残り時間を測り直し、使い切っていれば起動しない
        budget = remaining_s()
        if budget <= 0:
            end_reason = "time_limit"
            break
        log.info("LLM の工程（%s、%s）を始める。残りの時間 %.0f 秒", kind, stem, budget)
        outcome = run_claude(
            current,
            paths.logs,
            budget,
            container_name=name,
            docker_bin=docker_bin,
            cwd=cwd,
            env=env,
            popen=popen,
            run_cmd=run_cmd,
            grace_s=grace_s,
            log_stem=stem,
        )
        # 前の実行の分を含めた、claude が終わった時点の実時間（stops.after_s に使う）
        ended_after_s = round(prior_elapsed_s + time.monotonic() - started, 1)
        log_path = paths.logs / f"{stem}.jsonl"
        with log_path.open() as lines:
            claude = usage.summarize_stream_json(lines)
        with log_path.open() as lines:
            session = usage.session_id(lines) or session
        missing = check_missing() if check_missing else []
        attempts.append(
            {
                "kind": kind,
                "log": log_path.name,
                **outcome,
                "claude": claude,
                "missing_after": missing,
                "ended_after_s": ended_after_s,
            }
        )
    try:
        server_tokens: dict[str, Any] | None = usage.server_token_usage(before, fetch(server.base_url))
    except httpx.HTTPError as exc:
        # 工程の途中で llama-server が落ちた場合など。時間と stream-json の集計は残す
        log.error("工程の後の /metrics を読めなかった: %s", exc)
        server_tokens = None
    last: Mapping[str, Any] = attempts[-1] if attempts else {}
    # モデルが自分で返答を終えた（終了コード 0）のに成果物が足りなかった回を「途中で止まった」として残す
    stops = [
        {"after_s": a["ended_after_s"], "missing": a["missing_after"]}
        for a in attempts
        if a["exit_code"] == 0 and not a["timed_out"] and a["missing_after"]
    ]
    # 回の間の検査などで、前の実行の分を含めた実時間が上限に達した場合も時間切れとして扱い、完走にも描画にも進めない
    over_limit = prior_elapsed_s + (time.monotonic() - started) >= time_limit_s
    if over_limit and not last.get("timed_out"):
        end_reason = "time_limit"
    timed_out = bool(last.get("timed_out")) or end_reason == "time_limit"
    return {
        "exit_code": last.get("exit_code"),
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - started, 1),
        "time_limit_s": time_limit_s,
        # 完走は、時間切れでも異常終了でもなく、プロンプトが求める成果物がすべてそろったこと
        "completed": bool(attempts) and last.get("exit_code") == 0 and not timed_out and not missing,
        "missing_deliverables": missing,
        "end_reason": end_reason,
        "continuations": sum(a["kind"] == "continuation" for a in attempts),
        "max_continuations": max_continuations,
        "stops": stops,
        "attempts": [
            {**{k: v for k, v in a.items() if k != "claude"}, "result": a["claude"].get("result")} for a in attempts
        ],
        "server_tokens": server_tokens,
        "claude": usage.merge_stream_summaries([a["claude"] for a in attempts]),
    }


def merge_continued_llm(
    previous: Mapping[str, Any], continued: Mapping[str, Any], *, previous_run_id: str, previous_missing: Sequence[str]
) -> dict[str, Any]:
    """止まった前の実行の LLM の記録と、その続きを促した今回の記録を、1つの LLM の工程として合わせる。

    経過時間、促した回数、トークン数、ツール呼び出しは足し、終わり方（終了コード、完走したか、足りない成果物、
    終えた理由）は今回の値を使う。前の実行の stops と attempts には run_id を付けて先頭に残す（さらに前の実行の
    run_id が付いていれば保つ）。previous_missing は、続きを促す直前に実行役が調べた前の実行の足りない成果物で、
    続きを促す仕組みが入る前の記録（stops と attempts が無い）の止まった時点と最初の回に使う。
    """
    previous_stops = [{"run_id": previous_run_id, **stop} for stop in previous.get("stops") or []]
    previous_attempts = [{"run_id": previous_run_id, **a} for a in previous.get("attempts") or []]
    if "stops" not in previous:
        previous_stops = [
            {"run_id": previous_run_id, "after_s": previous.get("elapsed_s"), "missing": list(previous_missing)}
        ]
    if not previous_attempts:
        previous_attempts = [
            {
                "run_id": previous_run_id,
                "kind": "initial",
                "log": "claude.jsonl",
                "exit_code": previous.get("exit_code"),
                "timed_out": previous.get("timed_out"),
                "elapsed_s": previous.get("elapsed_s"),
                "missing_after": list(previous_missing),
                "ended_after_s": previous.get("elapsed_s"),
                "result": (previous.get("claude") or {}).get("result"),
            }
        ]
    claude_parts = [c for c in (previous.get("claude"), continued.get("claude")) if c]
    return {
        **continued,
        "elapsed_s": round(float(previous.get("elapsed_s") or 0.0) + float(continued.get("elapsed_s") or 0.0), 1),
        "continuations": int(previous.get("continuations") or 0) + int(continued.get("continuations") or 0),
        "stops": [*previous_stops, *continued.get("stops", [])],
        "attempts": [*previous_attempts, *continued.get("attempts", [])],
        "server_tokens": usage.add_token_usage(previous.get("server_tokens"), continued.get("server_tokens")),
        "claude": usage.merge_stream_summaries(claude_parts),
    }


def known_logs(llm: Mapping[str, Any]) -> set[str]:
    """記録の LLM の工程が使った claude のログのファイル名。続きを促す仕組みの前の記録は claude.jsonl だけ。"""
    logs = {str(a["log"]) for a in llm.get("attempts") or [] if a.get("log")}
    return logs or {"claude.jsonl"}


def latest_claude_log(logs_dir: Path) -> str | None:
    """作業場所で最後に動いた回の claude のログのファイル名（claude.jsonl、claude-contNN.jsonl の順）。"""
    paths = [logs_dir / "claude.jsonl", *sorted(logs_dir.glob(f"{_CONTINUATION_LOG_PREFIX}[0-9]*.jsonl"))]
    existing = [p.name for p in paths if p.is_file()]
    return existing[-1] if existing else None


# 続きを促す前の実行と今回とで一致していなければならない条件（ベンチ設定の項目）。続きを促す回数の上限は含めない
_CONTINUATION_BENCH_KEYS = (
    "topic",
    "llm_time_limit_s",
    "max_output_tokens",
    "sandbox_image",
    "sandbox_ro_mounts",
    "sandbox_tmpfs_mounts",
    "jp_font",
)
# 同じく、記録の environment の項目（エンジンの commit、Claude Code の版、課題一式の版、隔離の image）
_CONTINUATION_ENV_KEYS = ("engine_commit", "harness_version", "bundle_json_sha256", "sandbox_image")


def continuation_condition_mismatches(source: RunRecord, ctx: RunContext) -> list[str]:
    """前の実行と今回とで、LLM の工程の条件が違う項目の名前。トークンと時間を足すので、条件がそろう場合だけ続ける。"""
    mismatches = []
    if source.engine_id != ctx.engine_id:
        mismatches.append("engine_id")
    for key in _CONTINUATION_ENV_KEYS:
        if source.environment.get(key) != ctx.environment.get(key):
            mismatches.append(f"environment.{key}")
    for key in ("weights", "server"):
        if (source.config or {}).get(key) != ctx.config.get(key):
            mismatches.append(f"config.{key}")
    source_bench = (source.config or {}).get("bench") or {}
    bench = ctx.config.get("bench") or {}
    mismatches += [f"config.bench.{key}" for key in _CONTINUATION_BENCH_KEYS if source_bench.get(key) != bench.get(key)]
    return mismatches


def renderable_reason(checks: Mapping[str, Any]) -> str | None:
    """LLM の成果物から動画を作り始められない理由。作れるなら None。"""
    if not checks.get("cues_json"):
        return "台本（script/cues.json）が無い"
    if checks.get("cues_json_error"):
        return f"台本の形が不正: {checks['cues_json_error']}"
    if not checks.get("n_scenes_with_file"):
        return "場面のファイルが1つも無い"
    return None


def summarize_qa(qa_doc: Mapping[str, Any]) -> dict[str, Any]:
    """build/qa.json から、合否、不合格の項目、動画の長さ（秒）を取り出す。"""
    checks = qa_doc.get("checks") or []
    duration = next((c.get("value") for c in checks if c.get("name") == "duration"), None)
    return {
        "passed": bool(qa_doc.get("passed")),
        "failed_checks": [c.get("name") for c in checks if not c.get("passed")],
        "duration_s": duration,
    }


def _run_logged(
    run_cmd: CommandRunner, command: list[str], env: Mapping[str, str], log_path: Path
) -> tuple[int, float, str]:
    # 標準出力と標準エラーをログへ残し、(終了コード, 経過秒, 標準出力) を返す
    started = time.monotonic()
    result = run_cmd(command, env=dict(env), capture_output=True, text=True, stdin=subprocess.DEVNULL)
    elapsed = round(time.monotonic() - started, 1)
    log_path.write_text((result.stdout or "") + (result.stderr or ""))
    return result.returncode, elapsed, result.stdout or ""


def parse_last_json_line(stdout: str) -> dict[str, Any] | None:
    """標準出力の最後の空でない行を JSON として読む（synthesize.sh の要約）。読めなければ None。"""
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        value = json.loads(lines[-1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def run_tts_stage(
    tts: Mapping[str, Any],
    *,
    source_video: Path,
    paths: RunPaths,
    bundle: Bundle,
    base_env: Mapping[str, str],
    uv_bin: Path,
    render_jobs: int,
    sandbox: SandboxConfig,
    short_id: str,
    docker_user: str,
    jp_font: str,
    run_cmd: CommandRunner = subprocess.run,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    gpu_check: Callable[[str], None] = bench_cli._check_gpus_free,
    grace_s: float = _KILL_GRACE_S,
) -> dict[str, Any]:
    """1つの TTS で、<動画> の写しに音声を作り、1080p30 で描き（Docker 内）、1本につないで品質を確かめる。

    写しの render.env は消し、課題一式の Skill のスクリプトで作り直させる（PYTHONPATH を元の Skill へ向けるため）。
    """
    tts_id = str(tts["id"])
    work = paths.tts_video(tts_id)
    entry: dict[str, Any] = {"tts_id": tts_id, "status": "failed", "reason": None, "work_dir": str(work)}
    shutil.copytree(source_video, work, symlinks=True)
    paths.tts_home(tts_id).mkdir(parents=True, exist_ok=True)
    (work / "render.env").unlink(missing_ok=True)
    entry["removed_symlinks"] = remove_symlinks(work)
    stale = remove_stale_outputs(work)
    if stale:
        entry["reason"] = stale
        return entry
    env = {**base_env, "MANIMBENCH_MATERIALS": str(work / "materials")}
    scripts = bundle.skill_dir / "scripts" / "build"

    gpu = str(tts["cuda_visible_devices"])
    gpu_check(gpu)
    synth_env = {**env, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu}
    code, elapsed, stdout = _run_logged(
        run_cmd, ["/bin/bash", str(bundle.synthesize(tts_id)), str(work)], synth_env, paths.logs / f"tts-{tts_id}.log"
    )
    entry["synth"] = {"exit_code": code, "elapsed_s": elapsed, "summary": parse_last_json_line(stdout)}
    if code != 0:
        entry["reason"] = f"音声合成が終了コード {code} で終わった"
        return entry

    container_name = render_container_name(short_id, tts_id)
    render_cmd = render_docker_command(
        sandbox,
        container_name=container_name,
        user=docker_user,
        paths=paths,
        work=work,
        bundle=bundle,
        uv_bin=uv_bin,
        render_jobs=render_jobs,
        jp_font=jp_font,
    )
    code, _, elapsed = run_in_container(
        render_cmd,
        container_name=container_name,
        stdout_path=paths.logs / f"render-{tts_id}.log",
        docker_bin=sandbox.docker_bin,
        popen=popen,
        run_cmd=run_cmd,
        grace_s=grace_s,
    )
    entry["render"] = {"exit_code": code, "elapsed_s": elapsed}

    command = [str(uv_bin), "run", "--project", str(bundle.env_dir), "python", str(scripts / "build_video.py")]
    code, elapsed, _ = _run_logged(run_cmd, [*command, "build", str(work)], env, paths.logs / f"build-{tts_id}.log")
    entry["build"] = {"exit_code": code, "elapsed_s": elapsed}

    qa_path = work / "build" / "qa.json"
    entry["qa"] = summarize_qa(json.loads(qa_path.read_text())) if qa_path.is_file() else None
    final = work / "build" / "final.mp4"
    reason = video_failure_reason(
        render_code=entry["render"]["exit_code"], build_code=code, qa=entry["qa"], final_exists=final.is_file()
    )
    if reason:
        entry["reason"] = reason
        return entry
    entry.update({"status": "ok", "local_video": str(final), "video_s": (entry["qa"] or {}).get("duration_s")})
    return entry


def remove_symlinks(root: Path) -> int:
    """写しの中のシンボリックリンクをすべて消し、消した数を返す。

    モデルはコンテナの中で書いたので、リンクはホストでは別の場所（実ホームなど）を指しうる。ホストの工程
    （音声合成、結合）にリンクをたどらせないため、写しには通常のファイルとディレクトリだけを残す。
    """
    removed = 0
    for dirpath, dirnames, filenames in os.walk(root):
        for name in [*dirnames, *filenames]:
            path = Path(dirpath) / name
            if path.is_symlink():
                path.unlink()
                removed += 1
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
    return removed


def remove_stale_outputs(work: Path) -> str | None:
    """TTS 用の写しから、前に作られた結合の成果物（build/）と仕上げの描画（1080p30）を消す。消せなければ理由を返す。

    写しに残った古い final.mp4 や場面の mp4 を、この実行で作った動画と取り違えないため。試し描き（480p15）は残す。
    """
    targets = [work / "build", *(work / "media" / "videos").glob(f"*/{FINAL_QUALITY_DIR}")]
    for target in targets:
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        if target.exists() or target.is_symlink():
            return f"古い出力を消せなかった: {target}"
    return None


def video_failure_reason(
    *, render_code: int | None, build_code: int, qa: Mapping[str, Any] | None, final_exists: bool
) -> str | None:
    """仕上げの描画と結合の結果から、動画ができなかった理由を返す。できたなら None。

    build_video.py build の終了コード 1 は品質確認の不合格で、final.mp4 は作られている。その場合は
    「できたが品質確認に不合格」として動画を残し（qa.passed が false）、利用者が見て判断できるよう転送もする。
    """
    if render_code != 0:
        return f"仕上げの描画が終了コード {render_code} で終わった"
    if build_code not in (0, 1):
        return f"結合が終了コード {build_code} で終わった"
    if qa is None:
        return "build/qa.json ができなかった"
    if build_code == 1 and qa.get("passed"):
        return "結合が終了コード 1 で終わったのに品質確認が合格になっている"
    if not final_exists:
        return "build/final.mp4 ができなかった"
    return None


def decide_status(llm_completed: bool, n_videos: int) -> str:
    """記録の status。LLM の工程が完走し動画が1本以上できれば ok、それ以外（時間切れ、動画0本）は incomplete。"""
    return "ok" if llm_completed and n_videos > 0 else "incomplete"


# 記録の組み立てに要る、実行の条件（設定から決まる値）
@dataclass(frozen=True)
class RunContext:
    run_id: str
    created_at: str
    weights_id: str
    base_model_id: str
    engine_id: str
    server_id: str
    bench_id: str
    host_id: str
    production_paused: bool
    config: dict[str, Any]
    environment: dict[str, Any]


def build_record(
    ctx: RunContext,
    *,
    llm: Mapping[str, Any] | None,
    tts: Mapping[str, Mapping[str, Any]],
    engine_stats: Mapping[str, Any],
    topic: str,
    llm_source_run_id: str | None = None,
    llm_continued_from_run_id: str | None = None,
    error: str | None = None,
) -> RunRecord:
    """実行の条件と各工程の結果から記録を作る。error があれば実行役の失敗（failed）として残す。"""
    n_videos = sum(1 for entry in tts.values() if entry.get("status") == "ok")
    status = "failed" if error else decide_status(bool(llm and llm.get("completed")), n_videos)
    return RunRecord(
        **{k: v for k, v in asdict(ctx).items() if k not in ("config", "environment")},
        status=status,
        environment=dict(ctx.environment),
        engine_stats=dict(engine_stats),
        metrics={
            "topic": topic,
            "llm_source_run_id": llm_source_run_id,
            "llm_continued_from_run_id": llm_continued_from_run_id,
            "llm": dict(llm) if llm else None,
            "tts": {tts_id: dict(entry) for tts_id, entry in tts.items()},
            "n_videos": n_videos,
        },
        config=dict(ctx.config),
        error=error,
        harness_id=HARNESS_ID,
    )


def load_source_record(results_dir: Path, bench_id: str, run_id: str) -> RunRecord:
    """--skip-llm または --continue-run で指定した前の実行の記録を読む。"""
    path = results_dir / bench_id / f"{run_id}.json"
    if not path.is_file():
        raise SystemExit(f"前の実行の記録が無い: {path}")
    return RunRecord(**json.loads(path.read_text()))


# 1回の実行の計画。dry-run ではこれを表示し、実行ではこれに沿って動かす
@dataclass
class Plan:
    cfg: Any
    short_id: str
    run_id: str
    now: datetime
    bundle: Bundle
    paths: RunPaths
    topic: str
    jp_font: str
    tts: list[dict[str, Any]]
    harness: dict[str, Any]
    harness_layout: inst.HarnessLayout
    node_dir: Path
    uv_bin: Path
    rclone_bin: Path
    sandbox: SandboxConfig
    docker_user: str
    llm_container_name: str
    llm_docker_command: list[str]
    server: InferenceServer
    window: int
    invocation: adapters.Invocation
    claude_env: dict[str, str]
    runner_env: dict[str, str]
    drive_remote: str
    drive_config: Path
    drive_folder_id: str | None
    drive_skip_reason: str | None
    skip_llm: str | None
    max_continuations: int
    continue_source: RunRecord | None


def _load_harness(conf_dir: Path) -> dict[str, Any]:
    for path in sorted((conf_dir / "harness").glob("*.yaml")):
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        if data["id"] == HARNESS_ID:
            return data
    raise ValueError(f"conf/harness に {HARNESS_ID} が無い")


def build_plan(
    overrides: Sequence[str],
    tts_ids: Sequence[str] | None,
    *,
    skip_llm: str | None,
    continue_run: str | None = None,
    server_factory: Callable[[Mapping[str, Any], str, Path], InferenceServer] = build_server,
    rclone_run: CommandRunner = subprocess.run,
    now: datetime | None = None,
    conf_dir: Path = _CONF_DIR,
) -> Plan:
    """設定を合成して実行の計画を作る。ファイルは読むだけで、何も書かない（dry-run でも使う）。

    continue_run を渡すと、その前の実行の記録を読み、作業場所（video/、一時ホーム、logs/）を引き継ぐ。
    """
    if skip_llm and continue_run:
        raise ValueError("--skip-llm と --continue-run は一緒に使えない")
    # ベンチの指定が無ければ ViT の ManimBench を使う（Hydra は同じグループの二重指定を受け付けない）
    has_bench = any(o.startswith("bench=") for o in overrides)
    cfg = harness_check.load_config([*([] if has_bench else [f"bench={DEFAULT_BENCH}"]), *overrides])
    if cfg.bench.get("kind") != BENCH_KIND:
        raise ValueError(f"ManimBench のベンチ設定ではない: {cfg.bench.id}（kind={cfg.bench.get('kind')}）")
    bench_cli._check_server_fits_weights(cfg)
    bench = cfg.bench
    tts = select_tts(load_tts_configs(conf_dir), list(tts_ids or bench.tts_ids))
    bundle = Bundle(Path(bench.bundle_dir).expanduser())
    started = now or datetime.now().astimezone()
    short_id = new_run_id(started)
    run_id = "__".join([short_id, cfg.weights.id, cfg.server.id, HARNESS_ID, bench.id])
    # 作業場所の名前は短い ID にする（一時ホームの下のパスが長くなりすぎないように）。記録の environment.run_dir に残す
    paths = RunPaths(bundle.root / "runs" / short_id)
    continue_source = None
    if continue_run:
        continue_source = load_source_record(_REPO_ROOT / cfg.results_dir, bench.id, continue_run)
        paths = RunPaths(Path(continue_source.environment["run_dir"]))

    harness = _load_harness(conf_dir)
    root = Path(cfg.host.harness_root).expanduser()
    layout = inst.layout(root, harness)
    node_dir = root / inst.RUNTIMES / f"node-v{cfg.host.node_version}-linux-x64"
    server_cfg = manim_server_config(OmegaConf.to_container(cfg.server, resolve=True))
    # 前の実行を続ける場合は、前の llama-server のログを上書きしないよう今回の短い ID を付ける
    server_log = f"llama-server-{short_id}.log" if continue_source else "llama-server.log"
    server = server_factory(server_cfg, str(cfg.weights.path), paths.logs / server_log)
    window = harness_check.context_window(server_cfg["args"])

    topic = str(bench.topic)
    jp_font = str(bench.jp_font)
    materials = paths.video / "materials"
    env_values = bench_env(bundle.env_dir, materials, jp_font)
    prompt_template = bundle.prompt.read_text() if bundle.prompt.is_file() else "（prompt.md が無い）"
    prompt = render_prompt(
        prompt_template, video_dir=paths.video, materials_dir=materials, skill_dir=paths.skill, env_dir=bundle.env_dir
    )
    max_output_tokens = resolve_max_output_tokens(bench)
    assert layout.bin_path is not None
    invocation = claude_invocation(
        layout.bin_path, layout.prefix, paths.home, paths.video, server.base_url, prompt, window, max_output_tokens
    )
    claude_env = {
        **inst.sandbox_env(root, node_dir, home=paths.home, extra_path=paths.bin),
        **invocation.env,
        **env_values,
    }
    # 実行役のホスト工程（検査、音声合成、結合）は、TTS のモデルのキャッシュなどを使うため本物のホームのまま動かす
    # bin/ はモデルに見せる場所なので、ホストの工程の PATH には入れない（uv は絶対パスで呼ぶ）
    runner_env = {**os.environ, **env_values}

    uv_bin = Path(bench.uv_bin).expanduser()
    sandbox = resolve_sandbox_config(bench)
    docker_user = current_docker_user()
    container_name = llm_container_name(short_id)
    llm_cmd = llm_docker_command(
        sandbox,
        container_name=container_name,
        user=docker_user,
        paths=paths,
        bundle=bundle,
        harness_prefix=layout.prefix,
        node_dir=node_dir,
        uv_bin=uv_bin,
        env=claude_env,
        inner_command=invocation.command,
    )
    rclone_bin = Path(cfg.host.rclone_bin).expanduser()
    drive_config = Path(bench.drive_config).expanduser()
    folder_id = drive.read_folder_id(drive_config)
    remotes = drive.list_remotes(str(rclone_bin), rclone_run) if rclone_bin.exists() else None
    reason = drive.skip_reason(
        rclone_exists=rclone_bin.exists(),
        remotes=remotes,
        remote=str(bench.drive_remote),
        folder_id=folder_id,
        config_path=drive_config,
    )
    return Plan(
        cfg=cfg,
        short_id=short_id,
        run_id=run_id,
        now=started,
        bundle=bundle,
        paths=paths,
        topic=topic,
        jp_font=jp_font,
        tts=tts,
        harness=harness,
        harness_layout=layout,
        node_dir=node_dir,
        uv_bin=uv_bin,
        rclone_bin=rclone_bin,
        sandbox=sandbox,
        docker_user=docker_user,
        llm_container_name=container_name,
        llm_docker_command=llm_cmd,
        server=server,
        window=window,
        invocation=invocation,
        claude_env=claude_env,
        runner_env=runner_env,
        drive_remote=str(bench.drive_remote),
        drive_config=drive_config,
        drive_folder_id=folder_id,
        drive_skip_reason=reason,
        skip_llm=skip_llm,
        max_continuations=resolve_max_continuations(bench),
        continue_source=continue_source,
    )


def resolve_max_continuations(bench: Mapping[str, Any]) -> int:
    """ベンチ設定の llm_max_continuations（途中で止まったモデルに続きを促す回数の上限）。無ければ既定値。"""
    value = bench.get("llm_max_continuations")
    return DEFAULT_MAX_CONTINUATIONS if value is None else int(value)


def plan_llm_docker_command(plan: Plan, inner_command: Sequence[str], container_name: str) -> list[str]:
    """計画の隔離の設定で、LLM の工程のコンテナを動かすコマンドを作る（続きの回と dry-run の表示に使う）。"""
    return llm_docker_command(
        plan.sandbox,
        container_name=container_name,
        user=plan.docker_user,
        paths=plan.paths,
        bundle=plan.bundle,
        harness_prefix=plan.harness_layout.prefix,
        node_dir=plan.node_dir,
        uv_bin=plan.uv_bin,
        env=plan.claude_env,
        inner_command=inner_command,
    )


def check_missing_deliverables(video_dir: Path) -> list[str]:
    """<動画> を調べ、プロンプトが求める成果物のうちまだ無いものを返す（続きを促すかの判断）。"""
    return outputs.missing_deliverables(outputs.inspect_files(video_dir))


def format_dry_run(plan: Plan) -> str:
    """dry-run で表示する、起動するコマンド、作業場所、TTS ごとの手順、Drive への転送の判断。フォルダ ID は出さない。"""
    cfg = plan.cfg
    missing = missing_bundle_parts(plan.bundle, plan.topic, [t["id"] for t in plan.tts], need_llm=not plan.skip_llm)
    masked_inner = list(plan.invocation.command)
    masked_inner[2] = f"<prompt.md を埋めた本文 {len(masked_inner[2])} 文字>"
    llm_display_cmd = plan_llm_docker_command(plan, masked_inner, plan.llm_container_name)
    lines = [
        f"run_id: {plan.run_id}",
        f"作業場所: {plan.paths.root}",
        f"課題一式: {plan.bundle.root}（無い部分: {', '.join(missing) or 'なし'}）",
    ]
    if plan.skip_llm:
        lines.append(f"LLM の工程: 行わない（{plan.skip_llm} の video/ を使う）")
    elif plan.continue_source is not None:
        missing = check_missing_deliverables(plan.paths.video) if plan.paths.video.is_dir() else ["<動画> が無い"]
        lines += [
            "",
            "=== llama-server ===",
            " ".join(plan.server.command()),
            "",
            f"LLM の工程: {plan.continue_source.run_id} の作業場所と会話を引き継ぎ、続きを促す"
            f"（会話 {latest_session_id(plan.paths.logs)}、足りない成果物: {'、'.join(missing) or 'なし'}、"
            f"促す回数の上限 {plan.max_continuations}）",
        ]
    else:
        lines += [
            "",
            "=== llama-server ===",
            " ".join(plan.server.command()),
            "",
            f"=== {HARNESS_ID} {plan.harness_layout.version}"
            f"（Docker {plan.sandbox.image}、cwd {plan.paths.video}、上限 {cfg.bench.llm_time_limit_s} 秒、"
            f"途中で止まれば続きを {plan.max_continuations} 回まで促す）===",
            shlex.join(llm_display_cmd),
        ]
    for tts in plan.tts:
        work = plan.paths.tts_video(tts["id"])
        render_cmd = render_docker_command(
            plan.sandbox,
            container_name=render_container_name(plan.short_id, tts["id"]),
            user=plan.docker_user,
            paths=plan.paths,
            work=work,
            bundle=plan.bundle,
            uv_bin=plan.uv_bin,
            render_jobs=int(cfg.bench.render_jobs),
            jp_font=plan.jp_font,
        )
        lines += [
            "",
            f"=== TTS {tts['id']}（GPU {tts['cuda_visible_devices']}）===",
            f"CUDA_VISIBLE_DEVICES={tts['cuda_visible_devices']} bash {plan.bundle.synthesize(tts['id'])} {work}",
            shlex.join(render_cmd),
            f"{plan.uv_bin} run --project {plan.bundle.env_dir} python "
            f"{plan.bundle.skill_dir}/scripts/build/build_video.py build {work}",
            f"Drive: {drive.video_file_name(cfg.weights.id, tts['id'])} "
            + (
                f"へ転送しない（{plan.drive_skip_reason}）"
                if plan.drive_skip_reason
                else f"として {plan.drive_remote}: へ送る（フォルダ ID は {plan.drive_config}）"
            ),
        ]
    return "\n".join(lines)


def _preflight(plan: Plan) -> None:
    """本番を止める前に、重み、ハーネス、課題一式、版、uv、docker を確かめる。足りなければ記録を残さず止める。"""
    cfg = plan.cfg
    if not plan.skip_llm:
        bench_cli._require_weights_files(cfg.weights)
        if plan.harness_layout.bin_path is None or not plan.harness_layout.bin_path.exists():
            raise SystemExit(f"{HARNESS_ID} が導入されていない。先に `uv run localbench-harness install {HARNESS_ID}`")
    missing = missing_bundle_parts(plan.bundle, plan.topic, [t["id"] for t in plan.tts], need_llm=not plan.skip_llm)
    if missing:
        raise SystemExit("課題一式に無い部分がある: " + ", ".join(missing))
    expected = cfg.bench.get("bundle_sha256")
    actual = sha256_file(plan.bundle.bundle_json)
    if expected and expected != actual:
        raise SystemExit(f"課題一式の bundle.json の sha256 が設定と違う: 設定 {expected}、実際 {actual}")
    if not plan.uv_bin.exists():
        raise SystemExit(f"uv が無い: {plan.uv_bin}")
    if shutil.which(plan.sandbox.docker_bin) is None:
        raise SystemExit(f"docker が無い: {plan.sandbox.docker_bin}")
    if plan.continue_source is not None:
        _check_continuable(plan, plan.continue_source)


def _check_continuable(plan: Plan, source: RunRecord) -> None:
    """--continue-run の前の実行が、続きを促せる状態か確かめる。本番を止める前に行う。"""
    cfg = plan.cfg
    if (source.weights_id, source.server_id) != (cfg.weights.id, cfg.server.id):
        raise SystemExit(f"前の実行は {source.weights_id} / {source.server_id} で、指定の重みと推論サーバ設定と違う")
    llm = source.metrics.get("llm") or {}
    if source.status != "incomplete" or not llm:
        raise SystemExit(f"続きを促せるのは LLM の工程の記録がある incomplete の実行だけ（status={source.status}）")
    if llm.get("timed_out"):
        raise SystemExit("前の実行は時間切れで止めたので、続きを促さない")
    if llm.get("exit_code") != 0:
        raise SystemExit(f"前の実行は異常終了（終了コード {llm.get('exit_code')}）で、モデルが止まったのではない")
    if float(llm.get("elapsed_s") or 0.0) >= float(cfg.bench.llm_time_limit_s):
        raise SystemExit("前の実行で時間の上限を使い切っている")
    if int(llm.get("continuations") or 0) >= plan.max_continuations:
        raise SystemExit(f"前の実行で続きを促す回数の上限（{plan.max_continuations} 回）に達している")
    if not plan.paths.video.is_dir():
        raise SystemExit(f"前の実行の video/ が無い: {plan.paths.video}")
    if (plan.paths.root / "tts").exists():
        raise SystemExit(f"前の実行は TTS の工程まで進んでいる（{plan.paths.root / 'tts'}）。--skip-llm を使う")
    _check_workspace_matches(plan, source)
    if not check_missing_deliverables(plan.paths.video):
        raise SystemExit("前の実行の成果物はそろっている。続きは要らない（TTS は --skip-llm で行う）")


def _check_workspace_matches(plan: Plan, source: RunRecord) -> None:
    """作業場所で最後に動いた回が、指定した記録の回であり、その会話の ID が読めることを確かめる。

    同じ実行を二重に続けた場合、後の実行が先の続きの成果物と会話を使いながら古い記録の値と合算するのを防ぐ。
    本番を止める前と、計測のロックを取った後の2回行う。
    """
    latest = latest_claude_log(plan.paths.logs)
    if latest not in known_logs(source.metrics.get("llm") or {}):
        raise SystemExit(f"作業場所のログ {latest} が {source.run_id} の記録より新しい（別の続きが動いた）")
    session = latest_session_id(plan.paths.logs)
    if session is None:
        raise SystemExit(f"前の実行のログに会話の ID が無い: {plan.paths.logs}")
    # claude --resume は一時ホームの .claude/projects/<cwd>/<会話 ID>.jsonl を読む。無ければ起動前に止める
    if not any((plan.paths.home / ".claude" / "projects").glob(f"*/{session}.jsonl")):
        raise SystemExit(f"一時ホームに会話 {session} の履歴が無い: {plan.paths.home / '.claude' / 'projects'}")


def _run_context(plan: Plan, environment: dict[str, Any]) -> RunContext:
    cfg = plan.cfg
    config = OmegaConf.to_container(cfg, resolve=True)
    config["tts"] = {t["id"]: t for t in plan.tts}
    return RunContext(
        run_id=plan.run_id,
        created_at=plan.now.isoformat(timespec="seconds"),
        weights_id=cfg.weights.id,
        base_model_id=cfg.weights.base_model.id,
        engine_id=cfg.server.engine.id,
        server_id=cfg.server.id,
        bench_id=cfg.bench.id,
        host_id=cfg.host.id,
        production_paused=bool(cfg.pause_production),
        config=config,
        environment=environment,
    )


def run_manimbench(plan: Plan) -> RunRecord:
    """計画に沿って1回の実行を行い、記録を保存して返す。実行役の例外は failed の記録として残す。"""
    _preflight(plan)
    cfg = plan.cfg
    source = load_source_record(_REPO_ROOT / cfg.results_dir, cfg.bench.id, plan.skip_llm) if plan.skip_llm else None
    if source is not None and (source.weights_id, source.server_id) != (cfg.weights.id, cfg.server.id):
        raise SystemExit(f"前の実行は {source.weights_id} / {source.server_id} で、指定の重みと推論サーバ設定と違う")
    source_video = Path(source.environment["run_dir"]) / "video" if source else plan.paths.video
    if source and not source_video.is_dir():
        raise SystemExit(f"前の実行の video/ が無い: {source_video}")

    environment = {
        "gpus": hostinfo.gpu_inventory(),
        "engine_commit": hostinfo.git_commit(cfg.server.engine.source_dir),
        "localbench_commit": hostinfo.git_commit(_REPO_ROOT),
        "harness_version": plan.harness_layout.version,
        "bundle_json_sha256": sha256_file(plan.bundle.bundle_json),
        "bundle_version": json.loads(plan.bundle.bundle_json.read_text()).get("version"),
        "sandbox_image": plan.sandbox.image,
        "run_dir": str(plan.paths.root),
    }
    ctx = _run_context(plan, environment)
    if source is not None:
        ctx = inherit_llm_conditions(ctx, source)
    if plan.continue_source is not None and (
        mismatches := continuation_condition_mismatches(plan.continue_source, ctx)
    ):
        raise SystemExit("前の実行と条件が違うので続きを促さない: " + ", ".join(mismatches))
    llm: dict[str, Any] | None = dict(source.metrics.get("llm") or {}) if source else None
    engine_stats: dict[str, Any] = dict(source.engine_stats) if source else {}
    tts_entries: dict[str, dict[str, Any]] = {}
    error = None
    pause = ProductionPause(cfg.host.production_services) if cfg.pause_production else contextlib.nullcontext()
    try:
        continuing = plan.continue_source is not None
        plan.paths.logs.mkdir(parents=True, exist_ok=continuing)
        # --skip-llm でも描画コンテナの HOME として使えるよう一時ホームを先に作る
        plan.paths.home.mkdir(parents=True, exist_ok=True)
        # モデルと描画コンテナ（render_scenes.py は uv を名前で呼ぶ）に見せる uv。コンテナには読み取り専用で見せる
        plan.paths.bin.mkdir(exist_ok=continuing)
        if not (plan.paths.bin / "uv").is_symlink():
            (plan.paths.bin / "uv").symlink_to(plan.uv_bin)
        with lock.exclusive(cfg.host.lock_file), pause:
            if source is None:
                llm, engine_stats = _llm_stage(plan)
            assert llm is not None
            reason = _not_rendering_reason(llm, skip_llm=source is not None)
            for tts in plan.tts:
                if reason:
                    tts_entries[tts["id"]] = {"tts_id": tts["id"], "status": "skipped", "reason": reason}
                    continue
                log.info("TTS %s で動画を作る", tts["id"])
                tts_entries[tts["id"]] = run_tts_stage(
                    tts,
                    source_video=source_video,
                    paths=plan.paths,
                    bundle=plan.bundle,
                    base_env=plan.runner_env,
                    uv_bin=plan.uv_bin,
                    render_jobs=int(cfg.bench.render_jobs),
                    sandbox=plan.sandbox,
                    short_id=plan.short_id,
                    docker_user=plan.docker_user,
                    jp_font=plan.jp_font,
                    run_cmd=subprocess.run,
                )
    except Exception:
        error = traceback.format_exc()
        log.error("実行役が失敗した:\n%s", error)
    # 同じファイル名の動画を別の推論サーバ設定の実行が同時に送らないよう、送り済みの確認から記録の保存までを直列にする
    with lock.exclusive(drive_lock_path(cfg.host.lock_file)):
        if error is None:
            try:
                _upload_all(plan, tts_entries, llm_completed=bool(llm and llm.get("completed")))
            except Exception:
                error = traceback.format_exc()
                log.error("Drive への転送で実行役が失敗した:\n%s", error)
        record = build_record(
            ctx,
            llm=llm,
            tts=tts_entries,
            engine_stats=engine_stats,
            topic=plan.topic,
            llm_source_run_id=plan.skip_llm,
            llm_continued_from_run_id=plan.continue_source.run_id if plan.continue_source else None,
            error=error,
        )
        path = save_record(record, _REPO_ROOT / cfg.results_dir)
    log.info("結果を保存: %s (status=%s)", path, record.status)
    return record


def drive_lock_path(run_lock: str | Path) -> Path:
    """ManimBench の Drive への転送と記録の保存を直列にするロック。計測のロックとは別にし、転送中も計測を止めない。"""
    return Path(run_lock).expanduser().with_name("manimbench-drive.lock")


def inherit_llm_conditions(ctx: RunContext, source: RunRecord) -> RunContext:
    """--skip-llm の記録の条件を、LLM の工程は元の記録から引き継ぎ、今回の TTS の工程の条件を tts_stage に分けて残す。

    同じ ID のまま推論サーバ設定や課題一式を更新した後に TTS を足しても、
    過去の LLM の計測値に今の条件が付かないようにする。
    environment.run_dir は元の実行の作業場所（video/ がある場所）のままにし、続けて --skip-llm で使えるようにする。
    """
    tts_stage = {
        "environment": {**dict(ctx.environment), "host_id": ctx.host_id, "production_paused": ctx.production_paused},
        "config": {k: ctx.config.get(k) for k in ("bench", "tts")},
    }
    return replace(
        ctx,
        engine_id=source.engine_id,
        base_model_id=source.base_model_id,
        host_id=source.host_id,
        production_paused=source.production_paused,
        config={**dict(source.config), "tts_stage": tts_stage},
        environment={**dict(source.environment), "tts_stage": tts_stage["environment"]},
    )


def _not_rendering_reason(llm: Mapping[str, Any], *, skip_llm: bool) -> str | None:
    # 時間切れと異常終了の成果物は比べられないので描かない（--skip-llm で明示すれば描く）。
    # 続きを促す回数の上限まで成果物がそろわなかった場合は、描ける分を描き、記録は incomplete にする
    if not skip_llm and llm.get("timed_out"):
        return "LLM の工程が完走しなかった（時間切れ）"
    if not skip_llm and llm.get("exit_code") != 0:
        return "LLM の工程が完走しなかった（異常終了）"
    return renderable_reason(llm.get("checks") or {})


def _llm_stage(plan: Plan) -> tuple[dict[str, Any], dict[str, Any]]:
    """GPU の空きを確かめ、作業場所を用意し、llama-server を起動して LLM の工程を行い、成果物を検査する。

    --continue-run では作業場所を作らず、前の実行の会話へ続きを促し、前の記録の LLM の値と合わせる。
    """
    cfg = plan.cfg
    source = plan.continue_source
    bench_cli._check_gpus_free(str(cfg.server.cuda_visible_devices))
    previous_llm: dict[str, Any] = dict(source.metrics.get("llm") or {}) if source else {}
    if source is not None:
        # ロックを待つ間に同じ実行の続きが動いていないことを、ロックを取った後にもう一度確かめる
        _check_workspace_matches(plan, source)
    resume_session = latest_session_id(plan.paths.logs) if source else None
    resume_missing = check_missing_deliverables(plan.paths.video) if source else []
    if source is None:
        prepare_workspace(plan.bundle, plan.topic, plan.paths)

    def continue_command(session: str, prompt: str, container_name: str) -> list[str]:
        return plan_llm_docker_command(plan, resume_command(plan.invocation.command, session, prompt), container_name)

    try:
        plan.server.start()
        llm = run_llm_stage(
            plan.server,
            None if source else plan.llm_docker_command,
            plan.paths,
            float(cfg.bench.llm_time_limit_s),
            continue_command=continue_command,
            check_missing=lambda: check_missing_deliverables(plan.paths.video),
            max_continuations=plan.max_continuations,
            resume_session=resume_session,
            resume_missing=resume_missing,
            prior_elapsed_s=float(previous_llm.get("elapsed_s") or 0.0),
            prior_continuations=int(previous_llm.get("continuations") or 0),
            container_name=plan.llm_container_name,
            docker_bin=plan.sandbox.docker_bin,
        )
    finally:
        plan.server.stop()
    if source is not None:
        llm = merge_continued_llm(previous_llm, llm, previous_run_id=source.run_id, previous_missing=resume_missing)
    engine_stats = plan.server.stats()
    # 続きの実行では、前の実行の検査ログを上書きしないよう今回の短い ID のフォルダへ書く
    checks_logs = plan.paths.logs / f"checks-{plan.short_id}" if source else plan.paths.logs
    checks_logs.mkdir(exist_ok=True)
    try:
        llm["checks"] = {
            **outputs.inspect_files(plan.paths.video),
            **outputs.run_script_checks(
                plan.paths.video,
                skill_dir=plan.bundle.skill_dir,
                env_dir=plan.bundle.env_dir,
                uv_bin=str(plan.uv_bin),
                env=plan.runner_env,
                logs_dir=checks_logs,
            ),
        }
    except Exception as exc:  # 検査の失敗で、経過時間やトークン数などの LLM の記録を失わないため
        log.exception("LLM の成果物の検査に失敗した")
        llm["checks"] = {"cues_json": False, "checks_error": f"{type(exc).__name__}: {exc}"}
    return llm, engine_stats


def uploaded_by_other_server(
    records: Sequence[RunRecord], *, weights_id: str, server_id: str, tts_id: str
) -> str | None:
    """同じ重みと TTS の動画を、別の推論サーバ設定の実行が Drive へ送っていれば、その推論サーバ設定の ID を返す。

    Drive のファイル名は `<重みID>_<TTS ID>.mp4` で推論サーバ設定を含まないため、
    上書きで別の行の動画を消さないよう確かめる。
    """
    for record in records:
        if record.weights_id != weights_id or record.server_id == server_id:
            continue
        entry = ((record.metrics or {}).get("tts") or {}).get(tts_id) or {}
        if (entry.get("drive") or {}).get("uploaded"):
            return record.server_id
    return None


def complete_video_uploaded(
    records: Sequence[RunRecord], *, weights_id: str, server_id: str, tts_id: str
) -> str | None:
    """同じ重み・推論サーバ設定・TTS の、成果物がそろった（status ok）実行の動画が送り済みなら、その run_id を返す。

    成果物が足りないまま作った動画で、同じファイル名の完成版を Drive 上で置き換えないために使う。
    """
    for record in records:
        if (record.weights_id, record.server_id, record.status) != (weights_id, server_id, "ok"):
            continue
        entry = ((record.metrics or {}).get("tts") or {}).get(tts_id) or {}
        if (entry.get("drive") or {}).get("uploaded"):
            return record.run_id
    return None


def load_bench_records(results_dir: Path, bench_id: str) -> list[RunRecord]:
    """results/<bench_id>/ の記録をすべて読む。"""
    return [RunRecord(**json.loads(p.read_text())) for p in sorted((results_dir / bench_id).glob("*.json"))]


def _upload_all(plan: Plan, entries: dict[str, dict[str, Any]], *, llm_completed: bool) -> None:
    """できた動画を Drive へ送る。送れない場合は理由を残す。本番を戻した後に行う。

    ManimBench は重みごとに推論サーバ設定を1つに決める方針で、別の設定で送り済みのファイル名は上書きしない。
    LLM の工程が完走しなかった（成果物が足りない）動画は、完成版が送り済みなら上書きしない。
    """
    cfg = plan.cfg
    weights_id = cfg.weights.id
    records = load_bench_records(_REPO_ROOT / cfg.results_dir, cfg.bench.id)
    for tts_id, entry in entries.items():
        if entry.get("status") != "ok":
            continue
        name = drive.video_file_name(weights_id, tts_id)
        other = uploaded_by_other_server(records, weights_id=weights_id, server_id=cfg.server.id, tts_id=tts_id)
        if other is not None:
            reason = f"同じ名前の動画を別の推論サーバ設定 {other} の実行が送り済みなので上書きしない"
            entry["drive"] = {"file_name": name, "uploaded": False, "md5_match": None, "reason": reason}
            continue
        complete = (
            None
            if llm_completed
            else complete_video_uploaded(records, weights_id=weights_id, server_id=cfg.server.id, tts_id=tts_id)
        )
        if complete is not None:
            reason = f"成果物が足りない実行の動画なので、送り済みの完成版（{complete}）を上書きしない"
            entry["drive"] = {"file_name": name, "uploaded": False, "md5_match": None, "reason": reason}
            continue
        if plan.drive_skip_reason or plan.drive_folder_id is None:
            entry["drive"] = {"file_name": name, "uploaded": False, "md5_match": None, "reason": plan.drive_skip_reason}
            continue
        entry["drive"] = drive.upload_video(
            Path(entry["local_video"]),
            name,
            rclone=str(plan.rclone_bin),
            remote=plan.drive_remote,
            folder_id=plan.drive_folder_id,
            log_path=plan.paths.logs / f"drive-{tts_id}.log",
        )
        if entry["drive"].get("uploaded"):
            entry["video_file"] = name
