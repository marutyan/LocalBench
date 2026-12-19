"""Harbor によるコードベンチの実行計画とオーケストレーション。

ロック → 本番サービス停止 → Docker bridge 待ち受けの llama-server 起動 →
ハーネスごとの harbor run と結果取り込み → サーバ停止 → 本番サービス復帰、の順に進める。
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from localbench import cli as bench_cli
from localbench import lock
from localbench.engines import build_server
from localbench.engines.base import InferenceServer
from localbench.harness import check as harness_check
from localbench.harness import install as inst
from localbench.production import ProductionPause

log = logging.getLogger(__name__)

# リポジトリの根と設定・ソースの置き場所（Harbor へ渡す Compose ファイルと PYTHONPATH に使う）
_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONF_DIR = _REPO_ROOT / "conf"
_SRC_DIR = _REPO_ROOT / "src"

# 課題コンテナから host.docker.internal でホストの llama-server へ届くようにする Compose 上書き
HOSTGW_COMPOSE_PATH = _CONF_DIR / "harbor" / "hostgw.yaml"
# 1回の応答の出力上限トークン。harness/adapters.py の既定値とそろえる
DEFAULT_MAX_OUTPUT_TOKENS = 8192
# 全インターフェース待ち受け（tailscale 側へ開く）を防ぐために拒否するホスト指定
_DISALLOWED_BIND_HOSTS = frozenset({"0.0.0.0", "::", ""})

# 各ジョブ完了後に結果を LocalBench 形式へ取り込む関数の型。
# 引数は (job_dir, weights_id, server_id, engine_id, bench_id, harness_id) の順。
ResultImporter = Callable[[Path, str, str, str, str, str], Any]
# subprocess.run と同じ呼び出しの型。テストで差し替えるために受け取る
CommandRunner = Callable[..., subprocess.CompletedProcess]


def noop_importer(
    job_dir: Path,
    weights_id: str,
    server_id: str,
    engine_id: str,
    bench_id: str,
    harness_id: str,
) -> None:
    """取り込み関数が渡されないときに使う既定の何もしない関数。"""
    del job_dir, weights_id, server_id, engine_id, bench_id, harness_id


# 1ハーネス分の Harbor 実行計画（コマンド、隔離環境変数、ジョブ出力先）
@dataclass(frozen=True)
class HarborJobPlan:
    harness_id: str
    job_name: str
    job_dir: Path
    command: list[str]
    env: dict[str, str]


# 1ハーネス分の Harbor 実行結果。dry-run では returncode が None になる
@dataclass(frozen=True)
class HarborJobOutcome:
    plan: HarborJobPlan
    returncode: int | None
    error: str | None = None


def load_harbor_agents(conf_dir: Path = _CONF_DIR) -> dict[str, dict[str, Any]]:
    """conf/harbor/agents/*.yaml をすべて読み、ハーネス ID をキーにした辞書で返す。"""
    agents: dict[str, dict[str, Any]] = {}
    for path in sorted((conf_dir / "harbor" / "agents").glob("*.yaml")):
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        agents[str(data["id"])] = data
    return agents


def load_harbor_tool(conf_dir: Path = _CONF_DIR) -> dict[str, Any]:
    """conf/tool/harbor.yaml を読み、Harbor の導入先と版の設定を返す。"""
    return OmegaConf.to_container(OmegaConf.load(conf_dir / "tool" / "harbor.yaml"), resolve=True)


def select_harbor_agents(agents: Mapping[str, dict[str, Any]], harness_ids: Sequence[str]) -> list[dict[str, Any]]:
    """指定されたハーネス ID の設定を順に返す。空なら全ハーネスを ID 昇順で返す。"""
    if not harness_ids:
        return [agents[key] for key in sorted(agents)]
    unknown = [hid for hid in harness_ids if hid not in agents]
    if unknown:
        raise ValueError(f"ハーネス ID が無い: {', '.join(unknown)}（あるもの: {', '.join(sorted(agents))}）")
    return [agents[hid] for hid in harness_ids]


def build_code_server_config(server_cfg: Mapping[str, Any], host: str, port: int) -> dict[str, Any]:
    """推論サーバ設定の写しを作り、コードベンチ用の待ち受け host と port だけを上書きする。

    元の conf/server の設定は変更せず、0.0.0.0 など全インターフェースへの待ち受けは拒否する。
    """
    cleaned_host = host.strip()
    if cleaned_host in _DISALLOWED_BIND_HOSTS:
        raise ValueError(f"推論サーバの待ち受け先に {host!r} は使えない（Docker bridge のアドレスを指定する）")
    if port <= 0:
        raise ValueError(f"推論サーバの待ち受けポートは正の整数にする必要がある: {port}")
    copied = copy.deepcopy(dict(server_cfg))
    copied["engine"] = {**copied["engine"], "host": cleaned_host, "port": int(port)}
    return copied


def build_harbor_env(
    *,
    harbor_home: Path,
    harbor_bin_dir: Path,
    docker_config: Path,
    pythonpath_src: Path,
) -> dict[str, str]:
    """Harbor を隔離して呼ぶための環境変数を組み立てる。

    本物のホームの dotfiles を読ませないよう HOME・XDG_* を harbor_home 配下へ向け、
    HARBOR_TELEMETRY=off と独自エージェント読込用の PYTHONPATH を必ず付ける。
    """
    return {
        "HOME": str(harbor_home),
        "XDG_CONFIG_HOME": str(harbor_home / ".config"),
        "XDG_CACHE_HOME": str(harbor_home / ".cache"),
        "XDG_DATA_HOME": str(harbor_home / ".local/share"),
        "XDG_STATE_HOME": str(harbor_home / ".local/state"),
        "UV_CACHE_DIR": str(harbor_home / ".cache/uv"),
        "UV_PYTHON_INSTALL_DIR": str(harbor_home / ".local/share/uv/python"),
        "HARBOR_TELEMETRY": "off",
        "DOCKER_CONFIG": str(docker_config),
        "PYTHONPATH": str(pythonpath_src),
        "PATH": f"{harbor_bin_dir}:/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
    }


def _render_kwarg_value(value: Any, *, context_window: int, max_output: int) -> Any:
    """agent 設定の kwargs 内のプレースホルダを、推論サーバの文脈長と出力上限へ置き換える。"""
    if value == "{context_window}":
        return int(context_window)
    if value == "{max_output}":
        return int(max_output)
    if isinstance(value, Mapping):
        return {
            k: _render_kwarg_value(v, context_window=context_window, max_output=max_output) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_render_kwarg_value(v, context_window=context_window, max_output=max_output) for v in value]
    return value


def _format_kwarg_value(value: Any) -> str:
    """Harbor の --ak key=value に渡す値文字列へ整形する。dict・list・bool は JSON にする。"""
    if isinstance(value, (dict, list, bool)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def build_harbor_command(
    *,
    harbor_bin: str | Path,
    agent_cfg: Mapping[str, Any],
    bench_cfg: Mapping[str, Any],
    host_gateway_compose: str | Path,
    jobs_dir: str | Path,
    job_name: str,
    server_port: int,
    context_window: int,
    max_output: int = DEFAULT_MAX_OUTPUT_TOKENS,
    limit: int | None = None,
) -> list[str]:
    """1ハーネス・1ベンチ分の `harbor run` コマンド列を組み立てる純粋関数。

    task_ids が未設定かつ limit も無い場合は、全問を誤って実行するのを防ぐため例外を送出する。
    """
    if bench_cfg.get("kind") != "code":
        raise ValueError(f"コードベンチ以外の設定は実行できない: {bench_cfg.get('id')} (kind={bench_cfg.get('kind')})")
    if server_port <= 0:
        raise ValueError(f"推論サーバのポートは正の整数にする必要がある: {server_port}")

    dataset = bench_cfg.get("harbor_dataset")
    dataset_path = bench_cfg.get("harbor_path")
    if bool(dataset) == bool(dataset_path):
        raise ValueError(
            f"ベンチ {bench_cfg.get('id')} は harbor_dataset か harbor_path のどちらか一方だけを指定する必要がある"
        )

    raw_task_ids = bench_cfg.get("task_ids")
    task_ids = [str(tid) for tid in raw_task_ids] if raw_task_ids else []
    if not task_ids and limit is None:
        raise ValueError(
            f"ベンチ {bench_cfg.get('id')} は task_ids が未設定で --limit も無いため実行できない"
            "（task_ids を設定するか --limit N を指定する）"
        )
    if limit is not None and limit <= 0:
        raise ValueError(f"--limit は 1 以上の整数にする必要がある: {limit}")

    multiplier = bench_cfg.get("agent_timeout_multiplier", 1.0)
    if multiplier is not None and float(multiplier) <= 0:
        raise ValueError(f"agent_timeout_multiplier は正の数にする必要がある: {multiplier}")

    command = [
        str(harbor_bin),
        "run",
        "-y",
        "-n",
        "1",
        "-o",
        str(jobs_dir),
        "--job-name",
        job_name,
        "--extra-docker-compose",
        str(host_gateway_compose),
    ]
    if dataset:
        command.extend(["-d", str(dataset)])
    else:
        command.extend(["-p", str(Path(str(dataset_path)).expanduser())])

    for task_id in task_ids:
        command.extend(["-i", task_id])
    if limit is not None:
        command.extend(["-l", str(limit)])
    if multiplier is not None:
        command.extend(["--agent-timeout-multiplier", str(multiplier)])

    suffix = str(agent_cfg.get("base_url_suffix") or "")
    base_url = f"http://host.docker.internal:{server_port}{suffix}"
    command.extend(
        [
            "-a",
            str(agent_cfg["agent"]),
            "-m",
            str(agent_cfg["model"]),
            "--base-url",
            base_url,
        ]
    )
    if agent_cfg.get("api_format"):
        command.extend(["--api-format", str(agent_cfg["api_format"])])
    if agent_cfg.get("api_key_name"):
        command.extend(["--api-key-name", str(agent_cfg["api_key_name"])])

    rendered_kwargs = _render_kwarg_value(
        agent_cfg.get("kwargs") or {},
        context_window=context_window,
        max_output=max_output,
    )
    for key, value in rendered_kwargs.items():
        if value is None:
            continue
        command.extend(["--ak", f"{key}={_format_kwarg_value(value)}"])

    for key, value in (agent_cfg.get("env") or {}).items():
        command.extend(["--ae", f"{key}={value}"])

    return command


def run_codebench(
    harness_ids: Sequence[str],
    overrides: Sequence[str],
    *,
    limit: int | None = None,
    dry_run: bool = False,
    on_job_complete: ResultImporter = noop_importer,
    run_cmd: CommandRunner = subprocess.run,
    server_factory: Callable[[Mapping[str, Any], str, Path], InferenceServer] = build_server,
    pause_factory: Callable[[Sequence[str]], contextlib.AbstractContextManager[Any]] = ProductionPause,
    gpu_check: Callable[[str], None] = bench_cli._check_gpus_free,
    now: datetime | None = None,
    conf_dir: Path = _CONF_DIR,
) -> tuple[list[str], list[HarborJobOutcome]]:
    """設定を合成してコードベンチの実行計画を作り、dry-run でなければ順に実行して取り込み関数を呼ぶ。"""
    cfg = harness_check.load_config(list(overrides))
    bench_cli._check_server_fits_weights(cfg)

    server_dict = OmegaConf.to_container(cfg.server, resolve=True)
    bench_dict = OmegaConf.to_container(cfg.bench, resolve=True)
    bridge_host = str(cfg.host.docker_bridge_host)
    server_port = int(cfg.host.code_server_port)
    code_server_cfg = build_code_server_config(server_dict, bridge_host, server_port)

    agents = select_harbor_agents(load_harbor_agents(conf_dir), harness_ids)
    harness_root = Path(cfg.host.harness_root).expanduser()
    harbor_layout = inst.layout(harness_root, load_harbor_tool(conf_dir))
    if harbor_layout.bin_path is None:
        raise ValueError("conf/tool/harbor.yaml に bin が設定されていない")
    harbor_bin = harbor_layout.bin_path

    harbor_home = Path(cfg.host.harbor_home).expanduser()
    jobs_dir = Path(cfg.host.harbor_jobs_dir).expanduser()
    docker_config = Path(cfg.host.docker_config).expanduser()
    env = build_harbor_env(
        harbor_home=harbor_home,
        harbor_bin_dir=harbor_layout.prefix / "bin",
        docker_config=docker_config,
        pythonpath_src=_SRC_DIR,
    )

    stamp = (now or datetime.now().astimezone()).strftime("%Y%m%dT%H%M%S")
    window = harness_check.context_window(code_server_cfg["args"])
    hostgw_path = conf_dir / "harbor" / "hostgw.yaml"

    plans: list[HarborJobPlan] = []
    for agent_cfg in agents:
        harness_id = str(agent_cfg["id"])
        job_name = f"{stamp}-{harness_id}-{cfg.bench.id}"
        command = build_harbor_command(
            harbor_bin=harbor_bin,
            agent_cfg=agent_cfg,
            bench_cfg=bench_dict,
            host_gateway_compose=hostgw_path,
            jobs_dir=jobs_dir,
            job_name=job_name,
            server_port=server_port,
            context_window=window,
            limit=limit,
        )
        plans.append(
            HarborJobPlan(
                harness_id=harness_id,
                job_name=job_name,
                job_dir=jobs_dir / job_name,
                command=command,
                env=dict(env),
            )
        )

    server = server_factory(code_server_cfg, str(cfg.weights.path), jobs_dir / "_logs" / f"{stamp}-llama-server.log")
    server_command = server.command()

    if dry_run:
        return server_command, [HarborJobOutcome(plan=plan, returncode=None) for plan in plans]

    # 実実行では、本番サービスを止める前に重み・Harbor 本体・自前課題ディレクトリの有無を確かめる
    bench_cli._require_weights_files(cfg.weights)
    if not harbor_bin.exists():
        raise SystemExit(
            f"Harbor が導入されていない: {harbor_bin}\n先に `uv run localbench-harness install harbor` を実行する。"
        )
    if bench_dict.get("harbor_path"):
        own_tasks_dir = Path(str(bench_dict["harbor_path"])).expanduser()
        if not own_tasks_dir.is_dir():
            raise SystemExit(f"自前課題のディレクトリが無い: {own_tasks_dir}")

    harbor_home.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)

    pause = pause_factory(cfg.host.production_services) if cfg.pause_production else contextlib.nullcontext()
    outcomes: list[HarborJobOutcome] = []
    with lock.exclusive(cfg.host.lock_file), pause:
        gpu_check(str(cfg.server.cuda_visible_devices))
        try:
            server.start()
            for plan in plans:
                log.info("コードベンチ実行: harness=%s job=%s", plan.harness_id, plan.job_name)
                result = run_cmd(plan.command, env=plan.env, stdin=subprocess.DEVNULL)
                error = None if result.returncode == 0 else f"harbor run が終了コード {result.returncode} で終了した"
                if error:
                    log.error("コードベンチ失敗: %s (%s)", plan.job_name, error)
                try:
                    on_job_complete(
                        plan.job_dir,
                        str(cfg.weights.id),
                        str(cfg.server.id),
                        str(cfg.server.engine.id),
                        str(cfg.bench.id),
                        plan.harness_id,
                    )
                except Exception as exc:
                    log.exception("ジョブ結果の取り込みに失敗した: %s", plan.job_name)
                    error = error or f"結果の取り込みに失敗した: {exc}"
                outcomes.append(HarborJobOutcome(plan=plan, returncode=result.returncode, error=error))
        finally:
            server.stop()

    return server_command, outcomes
