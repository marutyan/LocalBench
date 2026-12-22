"""順番待ちの計画ファイル（conf/queue/*.yaml）を読み、検証とコマンド組み立てを行う。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from hydra import compose, initialize_config_dir
from hydra.errors import HydraException

from localbench import cli as bench_cli
from localbench.codebench.runner import load_harbor_agents
from localbench.manimbench.runner import load_tts_configs

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONF_DIR = _REPO_ROOT / "conf"

# 計画ファイルで指定できる計測の種類。種類ごとに呼ぶ既存コマンドと既定のベンチが決まる
VALID_KINDS: tuple[str, ...] = ("speed", "paperapp", "paperbot", "code", "manim")

# ベンチ指定を省略したときに補う conf/bench/ の設定名。code は3種から明示する必要があるため既定を持たない
DEFAULT_BENCH_BY_KIND: dict[str, str] = {
    "speed": "speed",
    "paperapp": "paperapp_accuracy",
    "paperbot": "paperbot_dryrun",
    "manim": "manim_vit",
}

# 各項目種別と、解決後の conf/bench/*.yaml の kind の対応。種類とベンチの取り違えを防ぐ
EXPECTED_BENCH_KIND: dict[str, str] = {
    "speed": "speed",
    "paperapp": "paperapp_accuracy",
    "paperbot": "paperbot_dryrun",
    "code": "code",
    "manim": "manim",
}

# 項目や defaults で専用キーとしても overrides としても書ける Hydra 設定グループ
_GROUP_OVERRIDE_KEYS: tuple[str, ...] = ("host", "weights", "server", "bench")
# 計画ファイルの最上位で受け付けるキー。書き間違いを早期に見つけるため未知のキーは拒む
_TOP_LEVEL_KEYS: frozenset[str] = frozenset({"description", "defaults", "items"})
# defaults 節で受け付けるキー
_DEFAULTS_KEYS: frozenset[str] = frozenset(
    {"host", "weights", "server", "bench", "overrides", "harness", "harnesses", "tts", "limit"}
)
# items の各要素で受け付けるキー
_ITEM_KEYS: frozenset[str] = _DEFAULTS_KEYS | {"kind", "name"}


# 計画ファイルの1項目を Hydra の設定解決まで終えた表現。status 確認、dry-run、実行の共通入力になる
@dataclass(frozen=True)
class QueueItem:
    index: int
    kind: str
    name: str | None
    overrides: tuple[str, ...]
    harnesses: tuple[str, ...]
    explicit_tts: tuple[str, ...]
    tts_ids: tuple[str, ...]
    limit: int | None
    weights_id: str
    server_id: str
    bench_id: str
    results_dir: str
    command: tuple[str, ...]


# 計画ファイル全体を表すデータ構造。項目の並び順をそのまま実行順に使う
@dataclass(frozen=True)
class QueuePlan:
    path: Path
    description: str | None
    items: tuple[QueueItem, ...]


def build_command(
    kind: str,
    overrides: Sequence[str],
    *,
    harnesses: Sequence[str] = (),
    explicit_tts: Sequence[str] = (),
    limit: int | None = None,
) -> tuple[str, ...]:
    """項目の種類と引数から、既存の計測コマンドを子プロセスとして呼ぶ引数配列を組み立てる。"""
    if kind in ("speed", "paperapp", "paperbot"):
        return ("uv", "run", "localbench", *overrides)
    if kind == "code":
        cmd = ["uv", "run", "localbench-code", "run", *harnesses]
        for override in overrides:
            cmd.extend(["-o", override])
        if limit is not None:
            cmd.extend(["--limit", str(limit)])
        return tuple(cmd)
    if kind == "manim":
        cmd = ["uv", "run", "localbench-manim", "run"]
        for override in overrides:
            cmd.extend(["-o", override])
        for tts_id in explicit_tts:
            cmd.extend(["--tts", tts_id])
        return tuple(cmd)
    raise ValueError(f"知らない種類: {kind!r}（使える値: {', '.join(VALID_KINDS)}）")


def _require_non_empty_str(value: Any, label: str) -> str:
    """空でない文字列であることを確かめて返す。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} は空でない文字列で指定する")
    return value.strip()


def _parse_overrides_list(raw: Any, label: str) -> list[str]:
    """overrides 欄を文字列の並びとして検証して返す。"""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"{label} はリストで指定する")
    parsed: list[str] = []
    for pos, entry in enumerate(raw, start=1):
        parsed.append(_require_non_empty_str(entry, f"{label}[{pos}]"))
    return parsed


def _split_group_overrides(overrides: Sequence[str], label: str) -> tuple[dict[str, str], list[str]]:
    """overrides から host/weights/server/bench のグループ上書きと、その他の上書きを分ける。"""
    groups: dict[str, str] = {}
    extras: list[str] = []
    for entry in overrides:
        if "=" in entry:
            key, val = entry.split("=", 1)
            if key in _GROUP_OVERRIDE_KEYS:
                if not val.strip():
                    raise ValueError(f"{label}: {key}= の値が空")
                if key in groups:
                    raise ValueError(f"{label}: overrides に {key}= が重複している")
                groups[key] = val.strip()
                continue
        extras.append(entry)
    return groups, extras


def _extract_group_values(mapping: Mapping[str, Any], label: str) -> tuple[dict[str, str], list[str]]:
    """専用キー（weights 等）と overrides 欄からグループ上書きを抽出し、同一箇所での二重指定を拒む。"""
    override_list = _parse_overrides_list(mapping.get("overrides"), f"{label}.overrides")
    from_overrides, extras = _split_group_overrides(override_list, label)
    groups = dict(from_overrides)
    for key in _GROUP_OVERRIDE_KEYS:
        if key in mapping and mapping[key] is not None:
            val = _require_non_empty_str(mapping[key], f"{label}.{key}")
            if key in from_overrides:
                raise ValueError(f"{label}: {key} と overrides の {key}= を同時に指定できない")
            groups[key] = val
    return groups, extras


def _parse_str_list(raw: Any, label: str, *, allow_single_str: bool = True) -> tuple[str, ...]:
    """文字列または文字列リストを重複のないタプルへ正規化する。"""
    if isinstance(raw, str):
        if not allow_single_str:
            raise ValueError(f"{label} はリストで指定する")
        items = [_require_non_empty_str(raw, label)]
    elif isinstance(raw, list):
        if not raw:
            raise ValueError(f"{label} は1件以上指定する")
        items = [_require_non_empty_str(v, f"{label}[{i}]") for i, v in enumerate(raw, start=1)]
    else:
        raise ValueError(f"{label} は文字列または文字列のリストで指定する")
    if len(set(items)) != len(items):
        raise ValueError(f"{label} に重複した値がある: {items}")
    return tuple(items)


def _extract_harnesses(mapping: Mapping[str, Any], label: str) -> tuple[str, ...] | None:
    """harness / harnesses 欄を検証してタプルで返す。未指定なら None。"""
    has_single = "harness" in mapping and mapping["harness"] is not None
    has_multi = "harnesses" in mapping and mapping["harnesses"] is not None
    if has_single and has_multi:
        raise ValueError(f"{label}: harness と harnesses を同時に指定できない")
    if has_single:
        return (_require_non_empty_str(mapping["harness"], f"{label}.harness"),)
    if has_multi:
        return _parse_str_list(mapping["harnesses"], f"{label}.harnesses", allow_single_str=False)
    return None


def _parse_limit(raw: Any, label: str) -> int | None:
    """limit 欄が正の整数であることを確かめて返す。bool は整数扱いしない。"""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"{label}.limit は1以上の整数で指定する: {raw!r}")
    return raw


def _validate_unknown_keys(mapping: Mapping[str, Any], allowed: frozenset[str], label: str) -> None:
    """許可されていないキーがあれば、項目位置とキー名を示して止める。"""
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        raise ValueError(f"{label} に知らないキーがある: {', '.join(unknown)}")


def _read_yaml_dict(plan_path: Path) -> dict[str, Any]:
    """計画 YAML を dict として読む。ファイルが無い・YAML 構文エラー・最上位が辞書でない場合は失敗させる。"""
    if not plan_path.is_file():
        raise FileNotFoundError(f"計画ファイルが無い: {plan_path}")
    try:
        raw = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"計画ファイルの YAML 解析に失敗した: {plan_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"計画ファイルの最上位はマッピングで書く必要がある: {plan_path}")
    return raw


def load_plan(plan_path: Path, *, conf_dir: Path = _CONF_DIR) -> QueuePlan:
    """計画ファイルを読んで検証し、Hydra で各構成の ID を解決した QueuePlan を返す。"""
    raw = _read_yaml_dict(plan_path)
    _validate_unknown_keys(raw, _TOP_LEVEL_KEYS, "計画ファイル")

    description: str | None = None
    if "description" in raw and raw["description"] is not None:
        description = _require_non_empty_str(raw["description"], "description")

    defaults_raw = raw.get("defaults")
    if defaults_raw is None:
        defaults_raw = {}
    if not isinstance(defaults_raw, dict):
        raise ValueError("defaults はマッピングで指定する")
    _validate_unknown_keys(defaults_raw, _DEFAULTS_KEYS, "defaults")
    default_groups, default_extras = _extract_group_values(defaults_raw, "defaults")
    default_harnesses = _extract_harnesses(defaults_raw, "defaults")
    default_tts = (
        _parse_str_list(defaults_raw["tts"], "defaults.tts")
        if "tts" in defaults_raw and defaults_raw["tts"] is not None
        else None
    )
    default_limit = _parse_limit(defaults_raw.get("limit"), "defaults")

    raw_items = raw.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("items は1件以上のリストで指定する")

    known_harnesses = set(load_harbor_agents(conf_dir))
    known_tts = set(load_tts_configs(conf_dir))

    resolved_items: list[QueueItem] = []
    with initialize_config_dir(config_dir=str(conf_dir.resolve()), version_base=None):
        for idx, entry in enumerate(raw_items, start=1):
            label = f"項目 #{idx}"
            if not isinstance(entry, dict):
                raise ValueError(f"{label} はマッピングで指定する")
            _validate_unknown_keys(entry, _ITEM_KEYS, label)

            if "kind" not in entry or entry["kind"] is None:
                raise ValueError(f"{label}: kind が指定されていない")
            kind = _require_non_empty_str(entry["kind"], f"{label}.kind")
            if kind not in VALID_KINDS:
                raise ValueError(f"{label}: 知らない種類 {kind!r}（使える値: {', '.join(VALID_KINDS)}）")

            name: str | None = None
            if "name" in entry and entry["name"] is not None:
                name = _require_non_empty_str(entry["name"], f"{label}.name")

            item_groups, item_extras = _extract_group_values(entry, label)
            merged_groups = {**default_groups, **item_groups}

            if "weights" not in merged_groups:
                raise ValueError(f"{label}: weights が指定されていない")
            if "server" not in merged_groups:
                raise ValueError(f"{label}: server が指定されていない")

            if "bench" not in merged_groups:
                if kind in DEFAULT_BENCH_BY_KIND:
                    merged_groups["bench"] = DEFAULT_BENCH_BY_KIND[kind]
                else:
                    raise ValueError(f"{label}: {kind} 項目には bench の指定が必要")

            # 種別固有の項目を検証する（他種別での書き間違いもここで止める）
            item_harnesses = _extract_harnesses(entry, label)
            item_limit = _parse_limit(entry.get("limit"), label)
            item_tts = (
                _parse_str_list(entry["tts"], f"{label}.tts") if "tts" in entry and entry["tts"] is not None else None
            )

            harnesses: tuple[str, ...] = ()
            limit: int | None = None
            explicit_tts: tuple[str, ...] = ()

            if kind == "code":
                if item_tts is not None:
                    raise ValueError(f"{label}: code 項目では tts を指定できない")
                harnesses = item_harnesses if item_harnesses is not None else (default_harnesses or ())
                if not harnesses:
                    raise ValueError(f"{label}: code 項目には harness または harnesses の指定が必要")
                unknown_h = [h for h in harnesses if h not in known_harnesses]
                if unknown_h:
                    raise ValueError(
                        f"{label}: 知らないハーネス ID: {', '.join(unknown_h)}"
                        f"（使える値: {', '.join(sorted(known_harnesses))}）"
                    )
                limit = item_limit if item_limit is not None else default_limit
            elif kind == "manim":
                if item_harnesses is not None:
                    raise ValueError(f"{label}: manim 項目では harness / harnesses を指定できない")
                if item_limit is not None:
                    raise ValueError(f"{label}: manim 項目では limit を指定できない")
                explicit_tts = item_tts if item_tts is not None else (default_tts or ())
                unknown_t = [t for t in explicit_tts if t not in known_tts]
                if unknown_t:
                    raise ValueError(
                        f"{label}: 知らない TTS ID: {', '.join(unknown_t)}（使える値: {', '.join(sorted(known_tts))}）"
                    )
            else:
                if item_harnesses is not None:
                    raise ValueError(f"{label}: {kind} 項目では harness / harnesses を指定できない")
                if item_limit is not None:
                    raise ValueError(f"{label}: {kind} 項目では limit を指定できない")
                if item_tts is not None:
                    raise ValueError(f"{label}: {kind} 項目では tts を指定できない")

            overrides_list: list[str] = []
            for key in _GROUP_OVERRIDE_KEYS:
                if key in merged_groups:
                    overrides_list.append(f"{key}={merged_groups[key]}")
            overrides_list.extend(default_extras)
            overrides_list.extend(item_extras)

            try:
                cfg = compose(config_name="config", overrides=overrides_list)
            except HydraException as exc:
                raise ValueError(f"{label}: Hydra 設定の解決に失敗した: {exc}") from exc

            actual_bench_kind = cfg.bench.get("kind")
            if actual_bench_kind != EXPECTED_BENCH_KIND[kind]:
                raise ValueError(
                    f"{label}: kind={kind} にベンチ {merged_groups['bench']}（kind={actual_bench_kind}）は指定できない"
                )
            try:
                bench_cli._check_server_fits_weights(cfg)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc

            tts_ids: tuple[str, ...] = ()
            if kind == "manim":
                tts_ids = explicit_tts if explicit_tts else tuple(str(t) for t in (cfg.bench.get("tts_ids") or ()))
                if not tts_ids:
                    raise ValueError(f"{label}: manim 項目の TTS が解決できない")
                unknown_t = [t for t in tts_ids if t not in known_tts]
                if unknown_t:
                    raise ValueError(
                        f"{label}: 知らない TTS ID: {', '.join(unknown_t)}（使える値: {', '.join(sorted(known_tts))}）"
                    )

            overrides = tuple(overrides_list)
            command = build_command(
                kind,
                overrides,
                harnesses=harnesses,
                explicit_tts=explicit_tts,
                limit=limit,
            )
            resolved_items.append(
                QueueItem(
                    index=idx,
                    kind=kind,
                    name=name,
                    overrides=overrides,
                    harnesses=harnesses,
                    explicit_tts=explicit_tts,
                    tts_ids=tts_ids,
                    limit=limit,
                    weights_id=str(cfg.weights.id),
                    server_id=str(cfg.server.id),
                    bench_id=str(cfg.bench.id),
                    results_dir=str(cfg.results_dir),
                    command=command,
                )
            )

    return QueuePlan(path=plan_path, description=description, items=tuple(resolved_items))
