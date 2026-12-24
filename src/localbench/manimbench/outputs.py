"""LLM の工程が残した <動画> フォルダを、実行役が自分で検査する。モデルの申告（REPORT.md の中身）は使わない。

検査は、台本の検査（build_video.py check-script）、読み上げ文の検査（check_speech.py）、
台本の全場面に場面のファイルがあるか、試し描き（480p15）の mp4 がある場面の数、の4つ。
まだ無い成果物の一覧（missing_deliverables）は、途中で止まったモデルに続きを促すかの判断に使う。
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

# subprocess.run と同じ呼び方をする関数。テストで差し替えるために受け取る
CommandRunner = Callable[..., subprocess.CompletedProcess]
# 試し描きの画質のフォルダ名（Manim の -ql が media/videos/<モジュール名>/ の下に作る）
DRAFT_QUALITY_DIR = "480p15"
# build_video.py check-script が標準出力へ出す、読み上げの文字数からの長さの見積もりの行
_ESTIMATE_RE = re.compile(r"文字数からの見積もり:\s*([0-9]+(?:\.[0-9]+)?)\s*秒")
# check_speech.py が標準出力へ出す、落ちた cue の数の行（--out の JSON が無いときに使う）
_FAILED_CUES_RE = re.compile(r"検査に落ちたcue:\s*([0-9]+)件\s*/\s*([0-9]+)件")


def parse_estimate_seconds(stdout: str) -> float | None:
    """check-script の出力から、見積もりの長さ（秒）を読む。行が無ければ None。"""
    match = _ESTIMATE_RE.search(stdout)
    return float(match.group(1)) if match else None


def parse_failed_cues(stdout: str) -> tuple[int, int] | None:
    """check_speech.py の出力から、(落ちた cue の数, 検査した cue の数) を読む。行が無ければ None。"""
    match = _FAILED_CUES_RE.search(stdout)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _scenes(cues_doc: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """台本から場面の一覧を取り出す。

    形の崩れた台本でも検査を止めないよう、辞書の場面だけを残す（形の判定は script_shape_error が行う）。
    """
    scenes = cues_doc.get("scenes") if isinstance(cues_doc, Mapping) else None
    return [scene for scene in scenes if isinstance(scene, Mapping)] if isinstance(scenes, list) else []


def script_shape_error(cues_doc: Any) -> str | None:
    """台本（cues.json）の形が、最上位が辞書で scenes が場面（辞書）の配列、になっていなければ理由を返す。"""
    if not isinstance(cues_doc, Mapping):
        return "cues.json の最上位が辞書でない"
    scenes = cues_doc.get("scenes")
    if not isinstance(scenes, list):
        return "cues.json の scenes が配列でない"
    if any(not isinstance(scene, Mapping) for scene in scenes):
        return "cues.json の scenes に辞書でない要素がある"
    if any(not isinstance(scene.get("cues", []), list) for scene in scenes):
        return "cues.json の場面の cues が配列でない"
    return None


def script_scene_ids(cues_doc: Mapping[str, Any]) -> list[str]:
    """台本（cues.json）の場面の順の scene_id。"""
    return [str(scene.get("scene_id")) for scene in _scenes(cues_doc)]


def count_cues(cues_doc: Mapping[str, Any]) -> int:
    """台本の cue の総数。"""
    return sum(len(cues) for scene in _scenes(cues_doc) if isinstance(cues := scene.get("cues", []), list))


def _class_scene_ids(tree: ast.AST) -> list[tuple[str, str]]:
    """`scene_id = "s01"` を本体に持つクラスの (クラス名, scene_id) を集める（render_scenes.py と同じ読み方）。"""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            if (
                isinstance(statement, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "scene_id" for t in statement.targets)
                and isinstance(statement.value, ast.Constant)
                and isinstance(statement.value.value, str)
            ):
                found.append((node.name, statement.value.value))
    return found


def scene_files_by_id(scenes_dir: Path) -> tuple[dict[str, list[tuple[Path, str]]], list[str]]:
    """scenes/*.py の構文を読み、scene_id ごとの (場面のファイル, クラス名) と、構文を読めなかったファイル名を返す。

    コードは実行しない。
    """
    by_id: dict[str, list[tuple[Path, str]]] = {}
    unparsable: list[str] = []
    for path in sorted(scenes_dir.glob("*.py")) if scenes_dir.is_dir() else []:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError, ValueError):
            unparsable.append(path.name)
            continue
        for class_name, scene_id in _class_scene_ids(tree):
            by_id.setdefault(scene_id, []).append((path, class_name))
    return by_id, unparsable


def has_draft(video_dir: Path, scene_classes: list[tuple[Path, str]]) -> bool:
    """その場面のクラスの試し描き（media/videos/<モジュール名>/480p15/<クラス名>.mp4）が、空でないファイルとしてあるか。

    1つのファイルに複数の場面があっても、場面ごとに自分のクラスの mp4 を確かめる。
    """
    for path, class_name in scene_classes:
        draft = video_dir / "media/videos" / path.stem / DRAFT_QUALITY_DIR / f"{class_name}.mp4"
        if draft.is_file() and draft.stat().st_size > 0:
            return True
    return False


def inspect_files(video_dir: Path) -> dict[str, Any]:
    """台本、場面のファイル、試し描き、REPORT.md の有無を調べる（外部のコマンドを使わない部分）。"""
    cues_path = video_dir / "script" / "cues.json"
    result: dict[str, Any] = {"report_md": (video_dir / "REPORT.md").is_file(), "cues_json": cues_path.is_file()}
    try:
        cues_doc = json.loads(cues_path.read_text(encoding="utf-8")) if cues_path.is_file() else {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        cues_doc = {}
        result["cues_json_error"] = "cues.json を JSON として読めない"
    if cues_path.is_file() and "cues_json_error" not in result and (shape_error := script_shape_error(cues_doc)):
        result["cues_json_error"] = shape_error
    scene_ids = script_scene_ids(cues_doc)
    files, unparsable = scene_files_by_id(video_dir / "scenes")
    with_file = [sid for sid in scene_ids if sid in files]
    result.update(
        {
            "n_scenes": len(scene_ids),
            "n_cues": count_cues(cues_doc),
            "n_scenes_with_file": len(with_file),
            "scenes_missing_file": [sid for sid in scene_ids if sid not in files],
            "unparsable_scene_files": unparsable,
            "n_scenes_with_draft": sum(has_draft(video_dir, files[sid]) for sid in with_file),
            "scenes_missing_draft": [sid for sid in with_file if not has_draft(video_dir, files[sid])],
        }
    )
    return result


def missing_deliverables(checks: Mapping[str, Any]) -> list[str]:
    """inspect_files の結果から、プロンプトが求める LLM の工程の成果物のうち、まだ無いものを工程の順に返す。

    台本、全場面のコード、全場面の試し描き、REPORT.md がそろえば空になる。モデルが途中で作業を止めたとき、
    実行役が続きを促すかどうかの判断と、促す文に並べる内容に使う。
    """
    missing: list[str] = []
    if not checks.get("cues_json"):
        missing.append("台本 script/cues.json")
    elif checks.get("cues_json_error"):
        missing.append(f"形の正しい台本 script/cues.json（{checks['cues_json_error']}）")
    elif not checks.get("n_scenes"):
        missing.append("台本 script/cues.json の場面")
    if checks.get("unparsable_scene_files"):
        missing.append("構文エラーの無い場面のファイル（" + ", ".join(checks["unparsable_scene_files"]) + "）")
    if checks.get("scenes_missing_file"):
        missing.append("場面のコード（" + ", ".join(checks["scenes_missing_file"]) + "）")
    if checks.get("scenes_missing_draft"):
        missing.append("試し描きの mp4（" + ", ".join(checks["scenes_missing_draft"]) + "）")
    if not checks.get("report_md"):
        missing.append("REPORT.md")
    return missing


def run_script_checks(
    video_dir: Path,
    *,
    skill_dir: Path,
    env_dir: Path,
    uv_bin: str,
    env: Mapping[str, str],
    logs_dir: Path,
    run_cmd: CommandRunner = subprocess.run,
) -> dict[str, Any]:
    """台本の検査と読み上げ文の検査を、課題一式の元の Skill のスクリプトで行い、終了コードと要点を返す。

    モデルが一時ホームの Skill の写しを書き換えても結果が変わらないよう、課題一式の側のスクリプトを使う。
    """
    scripts = skill_dir / "scripts"
    uv_python = [uv_bin, "run", "--project", str(env_dir), "python"]
    check_script = run_cmd(
        [*uv_python, str(scripts / "build/build_video.py"), "check-script", str(video_dir)],
        env=dict(env),
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    (logs_dir / "check_script.txt").write_text(check_script.stdout + check_script.stderr)
    speech_out = logs_dir / "check_speech"
    check_speech = run_cmd(
        [*uv_python, str(scripts / "script_check/check_speech.py"), str(video_dir), "--out", str(speech_out)],
        env=dict(env),
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    (logs_dir / "check_speech.txt").write_text(check_speech.stdout + check_speech.stderr)
    failed = parse_failed_cues(check_speech.stdout)
    return {
        "check_script": {
            "exit_code": check_script.returncode,
            "estimated_s": parse_estimate_seconds(check_script.stdout),
        },
        "check_speech": {
            "exit_code": check_speech.returncode,
            "failed_cues": failed[0] if failed else None,
            "checked_cues": failed[1] if failed else None,
        },
    }
