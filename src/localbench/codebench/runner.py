"""Harbor によるコードベンチの実行計画とオーケストレーション。

課題名の照合 → ロック → 本番サービス停止 → Docker bridge 待ち受けの llama-server 起動 →
ハーネスごとの harbor run と結果取り込み → サーバ停止 → 本番サービス復帰、の順に進める。
"""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import functools
import json
import logging
import secrets
import shutil
import subprocess
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from localbench import REPO_ROOT, hostinfo, lock, preflight
from localbench.engines import build_server
from localbench.engines.base import InferenceServer
from localbench.harness import check as harness_check
from localbench.harness import install as inst
from localbench.production import ProductionPause

log = logging.getLogger(__name__)

# 設定とソースの置き場所（Harbor へ渡す Compose ファイルと PYTHONPATH に使う）
_CONF_DIR = REPO_ROOT / "conf"
_SRC_DIR = REPO_ROOT / "src"

# 課題コンテナから host.docker.internal でホストの llama-server へ届くようにする Compose 上書き
HOSTGW_COMPOSE_PATH = _CONF_DIR / "harbor" / "hostgw.yaml"
# 1回の応答の出力上限トークン。harness/adapters.py の既定値とそろえる
DEFAULT_MAX_OUTPUT_TOKENS = 8192
# 課題コンテナへハーネスを導入する時間の制限に掛ける倍率。Harbor の既定は360秒だが、SWE-bench のコンテナへの Codex の
# 導入に345秒かかった実測があり、回線が遅いだけで時間切れの不合格になる。課題を解く時間の制限とは別に数えられる
AGENT_SETUP_TIMEOUT_MULTIPLIER = 4.0
# 全インターフェース待ち受け（tailscale 側へ開く）を防ぐために拒否するホスト指定
_DISALLOWED_BIND_HOSTS = frozenset({"0.0.0.0", "::", ""})

# subprocess.run と同じ呼び出しの型。テストで差し替えるために受け取る
CommandRunner = Callable[..., subprocess.CompletedProcess]

# harbor run の間、推論サーバのプロセスが動いているかを確かめる間隔（秒）。ハーネスが接続の再試行をあきらめて
# 次の課題へ進む前に止められるよう、短くする
SERVER_CHECK_INTERVAL_S = 1.0
# 推論サーバが落ちて harbor run を止めるとき、課題コンテナの片付けが終わるのを待つ上限（秒）
HARBOR_STOP_TIMEOUT_S = 120.0
# 推論サーバが途中で落ちた実行の記録とエラー表示に残す理由
SERVER_DIED = "推論サーバが途中で落ちた"


# 1ジョブの結果を取り込むときに渡す、実行条件と照合に必要な情報。
# 自動取り込みの記録に、手動取り込みと同じ ID と、実際の停止状態・解決済み設定・実行環境を残すために使う
@dataclass(frozen=True)
class HarborJobContext:
    job_dir: Path
    # 記録の run_id にもそのまま使う、実行ごとに一意なジョブ名
    job_name: str
    weights_id: str
    base_model_id: str
    engine_id: str
    server_id: str
    bench_id: str
    harness_id: str
    host_id: str
    # 実際に本番サービスを止めたか（pause_production=false なら False）
    production_paused: bool
    # harbor run の終了コード。0 以外なら正式な結果にしない
    harbor_returncode: int | None
    # --limit の値。指定があれば試走として記録する
    limit: int | None
    # ベンチ設定の task_ids と n_tasks。実際の試行の集合と照合する
    expected_task_ids: tuple[str, ...] | None
    expected_n_tasks: int | None
    # 課題集合や終了コードからは分からないが、正式な結果にできない理由（推論サーバが落ちたなど）
    incomplete_reason: str | None
    # Hydra で解決した設定の全体（秘密は含まない）
    config: dict[str, Any]
    # エンジンと LocalBench の commit、Harbor の版、データセットの参照、試走か、実行日時
    environment: dict[str, Any]


# 各ジョブ完了後に結果を LocalBench 形式へ取り込む関数の型。保存した記録の status を返す
ResultImporter = Callable[[HarborJobContext], str | None]


def noop_importer(context: HarborJobContext) -> None:
    """取り込み関数が渡されないときに使う既定の何もしない関数。"""
    del context


# 1ハーネス分の Harbor 実行計画（コマンド、隔離環境変数、ジョブ出力先）
@dataclass(frozen=True)
class HarborJobPlan:
    harness_id: str
    job_name: str
    job_dir: Path
    command: list[str]
    env: dict[str, str]


# 1ハーネス分の Harbor 実行結果。dry-run では returncode が None になる。
# record_status は取り込んだ記録の状態（ok / trial / incomplete）で、取り込まなかった場合は None
@dataclass(frozen=True)
class HarborJobOutcome:
    plan: HarborJobPlan
    returncode: int | None
    error: str | None = None
    record_status: str | None = None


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
    """agent 設定の kwargs・env 内のプレースホルダを、推論サーバの文脈長と出力上限へ置き換える。"""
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

    # 計画が bench.max_output_tokens を足したときだけ、全ハーネス共通の出力上限をその値に替える
    max_output = int(bench_cfg.get("max_output_tokens") or DEFAULT_MAX_OUTPUT_TOKENS)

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
    command.extend(["--agent-setup-timeout-multiplier", str(AGENT_SETUP_TIMEOUT_MULTIPLIER)])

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

    rendered_env = _render_kwarg_value(
        agent_cfg.get("env") or {},
        context_window=context_window,
        max_output=max_output,
    )
    for key, value in rendered_env.items():
        command.extend(["--ae", f"{key}={value}"])

    return command


def new_run_id(now: datetime) -> str:
    """実行ごとに一意な ID（秒までの日時と6桁の16進乱数）を作る。同じ秒に投入した別の実行とも衝突させない。"""
    return f"{now.strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(3)}"


def build_job_name(*, run_id: str, weights_id: str, server_id: str, harness_id: str, bench_id: str) -> str:
    """Harbor のジョブ名を作る。構成の ID をすべて含め、別の構成の完了済み試行を再利用させない。"""
    return "__".join([run_id, weights_id, server_id, harness_id, bench_id])


def dataset_export_dir(datasets_root: Path, dataset_ref: str) -> Path:
    """digest で固定したデータセット参照を、課題定義の取得先ディレクトリへ対応させる。

    取得先は `<datasets_root>/<名前>@sha256-<digest>/<名前>/<課題>/task.toml` になる（Harbor の export 形式）。
    digest をディレクトリ名に含め、別の版を取得した既存ディレクトリと取り違えないようにする。
    """
    name, _, version = dataset_ref.partition("@")
    if not version.startswith("sha256:"):
        raise ValueError(f"データセットの参照が sha256 の digest で固定されていない: {dataset_ref}")
    short = name.split("/")[-1]
    return datasets_root / f"{short}@sha256-{version.removeprefix('sha256:')}"


def read_dataset_task_names(task_root: Path) -> list[str]:
    """取得済みデータセットの各課題の task.toml から、Harbor が -i の照合に使う課題名（[task] name）を読む。"""
    names = []
    for task_toml in sorted(task_root.glob("*/task.toml")):
        with task_toml.open("rb") as f:
            names.append(str(tomllib.load(f)["task"]["name"]))
    return names


def find_task_id_problems(task_ids: Sequence[str], n_tasks: int | None, dataset_names: Sequence[str]) -> list[str]:
    """ベンチ設定の task_ids が、データセットの課題名とすべて1対1で一致するかを確かめ、問題の一覧を返す。

    Harbor は -i を fnmatch で照合し、一部が一致しなくても黙って残りだけを実行するため、事前に確かめる。
    """
    problems: list[str] = []
    if n_tasks is not None and len(task_ids) != n_tasks:
        problems.append(f"task_ids が {len(task_ids)} 件で、n_tasks={n_tasks} と合わない")
    duplicated = sorted({tid for tid in task_ids if list(task_ids).count(tid) > 1})
    if duplicated:
        problems.append(f"task_ids が重複している: {', '.join(duplicated)}")
    for task_id in task_ids:
        matched = [name for name in dataset_names if fnmatch.fnmatchcase(name, task_id)]
        if task_id not in dataset_names:
            problems.append(f"データセットに無い課題名: {task_id}")
        elif len(matched) != 1:
            problems.append(f"課題名 {task_id} が {len(matched)} 件の課題に一致する")
    return problems


def ensure_dataset_downloaded(
    dataset_ref: str,
    *,
    datasets_root: Path,
    harbor_bin: Path,
    env: Mapping[str, str],
    run_cmd: CommandRunner,
    run_id: str,
) -> Path:
    """固定したデータセットの課題定義が無ければ Harbor の datasets download で取得し、課題の親ディレクトリを返す。

    取得は一時ディレクトリへ行い、成功してから正式な名前へ移すので、途中で失敗した取得を使わない。
    """
    target = dataset_export_dir(datasets_root, dataset_ref)
    short = target.name.split("@")[0]
    if not (target / short).is_dir():
        partial = target.with_name(f"{target.name}.partial-{run_id}")
        command = [str(harbor_bin), "datasets", "download", dataset_ref, "-o", str(partial), "--export"]
        log.info("課題定義を取得する: %s", dataset_ref)
        result = run_cmd(command, env=dict(env), stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            raise SystemExit(f"データセットの取得に失敗した（終了コード {result.returncode}）: {dataset_ref}")
        if target.exists():
            # 別の実行が同時に取得を終えていれば、そちらを使い、この実行の一時ディレクトリは片付ける
            shutil.rmtree(partial)
        else:
            partial.rename(target)
    return target / short


def verify_bench_task_ids(
    bench_cfg: Mapping[str, Any],
    *,
    datasets_root: Path,
    harbor_bin: Path,
    env: Mapping[str, str],
    run_cmd: CommandRunner,
    run_id: str,
) -> None:
    """固定したデータセットの課題名とベンチ設定の task_ids を照合し、一致しなければ計測を始めない。

    自前課題（harbor_path）と task_ids の無いベンチは対象外とする。
    """
    dataset_ref = bench_cfg.get("harbor_dataset")
    task_ids = [str(tid) for tid in bench_cfg.get("task_ids") or []]
    if not dataset_ref or not task_ids:
        return
    task_root = ensure_dataset_downloaded(
        str(dataset_ref),
        datasets_root=datasets_root,
        harbor_bin=harbor_bin,
        env=env,
        run_cmd=run_cmd,
        run_id=run_id,
    )
    problems = find_task_id_problems(task_ids, bench_cfg.get("n_tasks"), read_dataset_task_names(task_root))
    if problems:
        raise SystemExit(
            f"ベンチ {bench_cfg.get('id')} の task_ids が {dataset_ref} の課題と一致しない:\n  " + "\n  ".join(problems)
        )


def build_run_environment(
    cfg: Any,
    *,
    harbor_version: str,
    limit: int | None,
    started_at: datetime,
    commit_reader: Callable[[str | Path], str | None],
) -> dict[str, Any]:
    """記録に残す実行環境を作る。

    エンジンと LocalBench の commit、Harbor の版、データセットの参照、試走かどうかと limit、実行日時を含む。
    """
    bench = cfg.bench
    return {
        "engine_commit": commit_reader(str(cfg.server.engine.source_dir)),
        "localbench_commit": commit_reader(REPO_ROOT),
        "harbor_version": harbor_version,
        "dataset_ref": str(bench.get("harbor_dataset") or bench.get("harbor_path")),
        "trial": limit is not None,
        "limit": limit,
        "started_at": started_at.isoformat(timespec="seconds"),
    }


def run_while_server_alive(
    command: Sequence[str], *, env: Mapping[str, str], stdin: int, server: InferenceServer
) -> subprocess.CompletedProcess:
    """command を実行し、途中で推論サーバが落ちたら SIGTERM で止める。

    推論サーバが無いまま残りの課題を解かせると、すべてが不合格として記録されるため。
    """
    process = subprocess.Popen(command, env=env, stdin=stdin)
    try:
        while True:
            try:
                return subprocess.CompletedProcess(command, process.wait(timeout=SERVER_CHECK_INTERVAL_S))
            except subprocess.TimeoutExpired:
                if server.is_running():
                    continue
            log.error("%s。harbor run を止める", SERVER_DIED)
            process.terminate()
            return subprocess.CompletedProcess(command, process.wait(timeout=HARBOR_STOP_TIMEOUT_S))
    except BaseException:
        # subprocess.run と同じく、割り込みや待ち時間切れでは子プロセスを残さず終わらせる
        process.kill()
        process.wait()
        raise


def server_log_path(logs_dir: Path, run_id: str) -> Path:
    """この実行の推論サーバのログの置き場所を返す。

    サーバは起動のたびにログを新しく書き始めるので、--resume で再開した実行では番号を付け、中断前のログを残す。
    """
    path = logs_dir / f"{run_id}-llama-server.log"
    number = 2
    while path.exists():
        path = logs_dir / f"{run_id}-llama-server-{number}.log"
        number += 1
    return path


def set_aside_cancelled_trials(job_dir: Path) -> list[Path]:
    """--resume の前に、中断で打ち切られた課題の記録をジョブの外へ移し、移した先を返す。

    Harbor は止められたときに実行中だった課題も CancelledError の結果として書き、同じジョブ名で流し直しても
    測り直さない。そのままだと、中断しただけの課題が不合格として正式な結果に入る。
    """
    moved: list[Path] = []
    for path in sorted(job_dir.glob("*/result.json")):
        exception = json.loads(path.read_text(encoding="utf-8")).get("exception_info") or {}
        if exception.get("exception_type") == "CancelledError":
            target = job_dir.parent / "_interrupted" / job_dir.name / path.parent.name
            target.parent.mkdir(parents=True, exist_ok=True)
            moved.append(path.parent.rename(target))
    return moved


# コードベンチ1回分の実行計画。dry-run と実実行が、同じ設定・コマンド・ジョブ名を使うためにまとめて渡す
@dataclass(frozen=True)
class CodebenchPlan:
    # Hydra で合成した設定の全体と、そのうちベンチ設定を dict にしたもの
    cfg: Any
    bench: dict[str, Any]
    # 待ち受け先をコードベンチ用に差し替えた推論サーバ設定
    server_cfg: dict[str, Any]
    harbor_bin: Path
    harbor_version: str
    harbor_home: Path
    harbor_env: dict[str, str]
    jobs_dir: Path
    run_id: str
    started_at: datetime
    # ハーネスごとのジョブ。この順に実行する
    jobs: list[HarborJobPlan]


def build_codebench_plan(
    harness_ids: Sequence[str],
    overrides: Sequence[str],
    *,
    limit: int | None,
    resume_run_id: str | None,
    run_id: str | None,
    now: datetime | None,
    conf_dir: Path,
) -> CodebenchPlan:
    """設定を合成し、ハーネスごとの Harbor のコマンドまで決めた実行計画を作る。サーバの起動やファイルの作成はしない。

    同名のジョブディレクトリが既にあれば、resume_run_id で再開を指定しない限り失敗させる。
    """
    cfg = harness_check.load_config(list(overrides))
    preflight.check_server_fits_weights(cfg)

    server_dict = OmegaConf.to_container(cfg.server, resolve=True)
    bench_dict = OmegaConf.to_container(cfg.bench, resolve=True)
    bridge_host = str(cfg.host.docker_bridge_host)
    server_port = int(cfg.host.code_server_port)
    code_server_cfg = build_code_server_config(server_dict, bridge_host, server_port)

    agents = select_harbor_agents(load_harbor_agents(conf_dir), harness_ids)
    harness_root = Path(cfg.host.harness_root).expanduser()
    harbor_tool = load_harbor_tool(conf_dir)
    harbor_layout = inst.layout(harness_root, harbor_tool)
    if harbor_layout.bin_path is None:
        raise ValueError("conf/tool/harbor.yaml に bin が設定されていない")
    harbor_bin = harbor_layout.bin_path

    harbor_home = Path(cfg.host.harbor_home).expanduser()
    jobs_dir = Path(cfg.host.harbor_jobs_dir).expanduser()
    env = build_harbor_env(
        harbor_home=harbor_home,
        harbor_bin_dir=harbor_layout.prefix / "bin",
        docker_config=Path(cfg.host.docker_config).expanduser(),
        pythonpath_src=_SRC_DIR,
    )

    started_at = now or datetime.now().astimezone()
    resolved_run_id = resume_run_id or run_id or new_run_id(started_at)
    window = harness_check.context_window(code_server_cfg["args"])
    hostgw_path = conf_dir / "harbor" / "hostgw.yaml"

    plans: list[HarborJobPlan] = []
    for agent_cfg in agents:
        harness_id = str(agent_cfg["id"])
        job_name = build_job_name(
            run_id=resolved_run_id,
            weights_id=str(cfg.weights.id),
            server_id=str(cfg.server.id),
            harness_id=harness_id,
            bench_id=str(cfg.bench.id),
        )
        job_dir = jobs_dir / job_name
        if job_dir.exists() and resume_run_id is None:
            raise ValueError(
                f"同名のジョブディレクトリが既にある: {job_dir}"
                f"（続きから実行する場合だけ --resume {resolved_run_id} を付ける）"
            )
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
                job_dir=job_dir,
                command=command,
                env=dict(env),
            )
        )

    return CodebenchPlan(
        cfg=cfg,
        bench=bench_dict,
        server_cfg=code_server_cfg,
        harbor_bin=harbor_bin,
        harbor_version=str(harbor_tool["install"]["version"]),
        harbor_home=harbor_home,
        harbor_env=env,
        jobs_dir=jobs_dir,
        run_id=resolved_run_id,
        started_at=started_at,
        jobs=plans,
    )


def run_codebench(
    harness_ids: Sequence[str],
    overrides: Sequence[str],
    *,
    limit: int | None = None,
    dry_run: bool = False,
    resume_run_id: str | None = None,
    on_job_complete: ResultImporter = noop_importer,
    run_cmd: CommandRunner | None = None,
    server_factory: Callable[[Mapping[str, Any], str, Path], InferenceServer] = build_server,
    pause_factory: Callable[[Sequence[str]], contextlib.AbstractContextManager[Any]] = ProductionPause,
    gpu_check: Callable[[str], None] = preflight.check_gpus_free,
    commit_reader: Callable[[str | Path], str | None] = hostinfo.git_commit,
    now: datetime | None = None,
    run_id: str | None = None,
    conf_dir: Path = _CONF_DIR,
) -> tuple[list[str], list[HarborJobOutcome]]:
    """設定を合成してコードベンチの実行計画を作り、dry-run でなければ順に実行して取り込み関数を呼ぶ。

    ジョブ名には実行ごとに一意な ID を入れ、同名のジョブディレクトリがあれば resume_run_id で
    明示的に再開を指定しない限り失敗させる（Harbor は既存ジョブの完了済み試行を再利用するため）。
    """
    plan = build_codebench_plan(
        harness_ids,
        overrides,
        limit=limit,
        resume_run_id=resume_run_id,
        run_id=run_id,
        now=now,
        conf_dir=conf_dir,
    )
    cfg, bench_cfg = plan.cfg, plan.bench

    server = server_factory(
        plan.server_cfg, str(cfg.weights.path), server_log_path(plan.jobs_dir / "_logs", plan.run_id)
    )
    server_command = server.command()

    if dry_run:
        return server_command, [HarborJobOutcome(plan=job, returncode=None) for job in plan.jobs]

    # 実実行では、本番サービスを止める前に重み・Harbor 本体・自前課題ディレクトリ・課題名を確かめる
    preflight.require_weights_files(cfg.weights)
    if not plan.harbor_bin.exists():
        raise SystemExit(
            f"Harbor が導入されていない: {plan.harbor_bin}\n"
            "先に `uv run localbench-harness install harbor` を実行する。"
        )
    if bench_cfg.get("harbor_path"):
        own_tasks_dir = Path(str(bench_cfg["harbor_path"])).expanduser()
        if not own_tasks_dir.is_dir():
            raise SystemExit(f"自前課題のディレクトリが無い: {own_tasks_dir}")

    plan.harbor_home.mkdir(parents=True, exist_ok=True)
    plan.jobs_dir.mkdir(parents=True, exist_ok=True)
    datasets_root = Path(cfg.host.harbor_datasets_dir).expanduser()
    datasets_root.mkdir(parents=True, exist_ok=True)
    verify_bench_task_ids(
        bench_cfg,
        datasets_root=datasets_root,
        harbor_bin=plan.harbor_bin,
        env=plan.harbor_env,
        run_cmd=run_cmd or subprocess.run,
        run_id=plan.run_id,
    )

    if resume_run_id is not None:
        for job in plan.jobs:
            for moved in set_aside_cancelled_trials(job.job_dir):
                log.info("中断された課題を測り直すため、前の記録を移した: %s", moved)

    production_paused = bool(cfg.pause_production)
    resolved_config = OmegaConf.to_container(cfg, resolve=True)
    environment = build_run_environment(
        cfg,
        harbor_version=plan.harbor_version,
        limit=limit,
        started_at=plan.started_at,
        commit_reader=commit_reader,
    )
    raw_task_ids = bench_cfg.get("task_ids")
    expected_task_ids = tuple(str(tid) for tid in raw_task_ids) if raw_task_ids else None

    pause = pause_factory(cfg.host.production_services) if production_paused else contextlib.nullcontext()
    run_harbor = run_cmd or functools.partial(run_while_server_alive, server=server)
    outcomes: list[HarborJobOutcome] = []
    with lock.exclusive(cfg.host.lock_file), pause:
        gpu_check(str(cfg.server.cuda_visible_devices))
        try:
            server.start()
            for job in plan.jobs:
                if not server.is_running():
                    error = f"{SERVER_DIED}ため実行していない"
                    outcomes.append(HarborJobOutcome(plan=job, returncode=None, error=error))
                    continue
                log.info("コードベンチ実行: harness=%s job=%s", job.harness_id, job.job_name)
                result = run_harbor(job.command, env=job.env, stdin=subprocess.DEVNULL)
                incomplete_reason = None if server.is_running() else SERVER_DIED
                error = incomplete_reason
                if error is None and result.returncode != 0:
                    error = f"harbor run が終了コード {result.returncode} で終了した"
                if error:
                    log.error("コードベンチ失敗: %s (%s)", job.job_name, error)
                context = HarborJobContext(
                    job_dir=job.job_dir,
                    job_name=job.job_name,
                    weights_id=str(cfg.weights.id),
                    base_model_id=str(cfg.weights.base_model.id),
                    engine_id=str(cfg.server.engine.id),
                    server_id=str(cfg.server.id),
                    bench_id=str(cfg.bench.id),
                    harness_id=job.harness_id,
                    host_id=str(cfg.host.id),
                    production_paused=production_paused,
                    harbor_returncode=result.returncode,
                    limit=limit,
                    expected_task_ids=expected_task_ids,
                    expected_n_tasks=bench_cfg.get("n_tasks"),
                    incomplete_reason=incomplete_reason,
                    config=resolved_config,
                    environment=dict(environment),
                )
                record_status = None
                try:
                    record_status = on_job_complete(context)
                except Exception as exc:
                    log.exception("ジョブ結果の取り込みに失敗した: %s", job.job_name)
                    error = error or f"結果の取り込みに失敗した: {exc}"
                outcomes.append(
                    HarborJobOutcome(plan=job, returncode=result.returncode, error=error, record_status=record_status)
                )
        finally:
            server.stop()

    return server_command, outcomes
