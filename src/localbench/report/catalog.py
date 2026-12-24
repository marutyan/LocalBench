"""conf/ にある重みと元モデルの一覧を読む。README の重み一覧と公称値の正本はここ。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


# README に出す重みの情報。conf/weights/*.yaml の1ファイルに対応する
@dataclass(frozen=True)
class WeightsInfo:
    id: str
    # 図と README の表に出す表示名。同じモデルの量子化違いも見分けられる名前にする
    name: str
    base_model_id: str
    hf_repo: str | None
    quant: str
    size_gb: float
    location: str
    sha256: str | None
    tags: list[str]


def _base_model_file(weights_yaml: dict[str, Any]) -> str:
    """重みの設定が defaults の "/base_model@base_model: <ファイル名>" で指す、元モデルのファイル名を返す。"""
    for entry in weights_yaml.get("defaults", []):
        if isinstance(entry, dict) and "/base_model@base_model" in entry:
            return entry["/base_model@base_model"]
    raise ValueError(f"元モデルの指定が無い: {weights_yaml.get('id')}")


def load_base_models(conf_dir: Path) -> dict[str, dict[str, Any]]:
    """元モデルの id から、その設定（公称値を含む）を引ける dict を返す。"""
    models = {}
    for path in sorted((conf_dir / "base_model").glob("*.yaml")):
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        models[data["id"]] = data
    return models


def load_weights(conf_dir: Path) -> list[WeightsInfo]:
    """conf/weights/*.yaml をすべて読み、元モデルの id を解決して返す。"""
    file_to_id = {p.stem: OmegaConf.load(p)["id"] for p in (conf_dir / "base_model").glob("*.yaml")}
    weights = []
    for path in sorted((conf_dir / "weights").glob("*.yaml")):
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        weights.append(
            WeightsInfo(
                id=data["id"],
                name=data["name"],
                base_model_id=file_to_id[_base_model_file(data)],
                hf_repo=data.get("hf_repo"),
                quant=data["quant"],
                size_gb=float(data["size_gb"]),
                location=data["location"],
                sha256=data.get("sha256"),
                tags=list(data.get("tags") or []),
            )
        )
    return weights


# README に出す推論サーバ設定の情報。conf/server/<元モデル>/<手法>.yaml の1ファイルに対応する
@dataclass(frozen=True)
class ServerInfo:
    id: str
    name: str
    status: str
    engine_id: str
    engine_kind: str
    for_weights: list[str] | None
    args: dict[str, Any]
    # リポジトリの根からの相対パス。README からこのファイルへリンクする
    rel_path: str
    decided_on: str | None
    report: str | None
    summary: str | None


def _engine_file(server_yaml: dict[str, Any]) -> str:
    """推論サーバ設定が defaults の "/engine@engine: <ファイル名>" で指す、エンジンのファイル名を返す。"""
    for entry in server_yaml.get("defaults", []):
        if isinstance(entry, dict) and "/engine@engine" in entry:
            return entry["/engine@engine"]
    raise ValueError(f"エンジンの指定が無い: {server_yaml.get('id')}")


def load_servers(conf_dir: Path) -> list[ServerInfo]:
    """conf/server/ 以下の推論サーバ設定をすべて読み、エンジンの id と種類を解決して返す。"""
    servers = []
    for path in sorted((conf_dir / "server").glob("*/*.yaml")):
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        engine = OmegaConf.load(conf_dir / "engine" / f"{_engine_file(data)}.yaml")
        provenance = data.get("provenance") or {}
        servers.append(
            ServerInfo(
                id=data["id"],
                name=data["name"],
                status=data["status"],
                engine_id=engine["id"],
                engine_kind=engine["kind"],
                for_weights=data.get("for_weights"),
                args=data.get("args") or {},
                rel_path=str(path.relative_to(conf_dir.parent)),
                decided_on=str(provenance["decided_on"]) if provenance.get("decided_on") else None,
                report=provenance.get("report"),
                summary=provenance.get("summary"),
            )
        )
    return servers


# README に出すハーネスの情報。conf/harness/*.yaml の1ファイルに対応する
@dataclass(frozen=True)
class HarnessInfo:
    id: str
    name: str
    homepage: str
    api: str
    connect: str
    status: str
    rel_path: str


def load_harnesses(conf_dir: Path) -> list[HarnessInfo]:
    """conf/harness/*.yaml をすべて読む。"""
    harnesses = []
    for path in sorted((conf_dir / "harness").glob("*.yaml")):
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        harnesses.append(
            HarnessInfo(
                id=data["id"],
                name=data["name"],
                homepage=data["homepage"],
                api=data["api"],
                connect=data["connect"],
                status=data["status"],
                rel_path=str(path.relative_to(conf_dir.parent)),
            )
        )
    return harnesses
