"""Pi と OpenCode が標準出力へ書いた記録から、課題の終わり方と失敗したツール呼び出しを数える。

どちらも、空の応答や出力上限で止まったときに終了コード0で終わる。Pi は推論サーバのエラーが続いても0で終わる。
Harbor の結果ではふつうの不合格と区別できないので、ハーネス自身の記録を読む。Harbor の軌跡（trajectory.json）には、
応答が終わった理由と、OpenCode のコマンドの終了コードが残らない。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 課題の終わり方の区分。最後の応答だけで決める
END_NORMAL = "通常"
END_EMPTY = "空の応答"
END_LENGTH = "出力上限"
END_CONTEXT = "文脈長の超過"
END_DOWN = "推論サーバの故障"
END_ERROR = "その他のエラー"
END_CUT = "打ち切り"

# 会話が文脈長を超えた要求に、llama-server が返す文の一部。会話を縮められなかったハーネスの側の停止なので、故障と分ける
_CONTEXT_EXCEEDED = "exceeds the available context size"
# モデルの出力をツール呼び出しとして読めないときに、llama-server が 500 で返す文の一部。故障ではなくモデルが原因
_OUTPUT_MISMATCH = "does not match the expected"
# 状態コードが無いエラーのうち、推論サーバの故障と分かる文。応答の途中で届いたエラーは、Pi の記録に
# 状態コードが残らないので、どちらのハーネスも文で見分ける
_DOWN_WITHOUT_STATUS = re.compile(
    # 接続の失敗、途中で切れた通信、応答なしのときに、ハーネスが書く文
    r"connection.?(error|refused|reset|closed)|(cannot|unable to) connect|other side closed|socket hang up"
    r"|fetch failed|ECONN(REFUSED|RESET|ABORTED)|EPIPE|\bterminated|timed? ?out|stream ended without"
    # 応答の途中で、llama-server が 500 として送る文
    r"|^Compute error\.|^Invalid input batch\.|^Context size has been exceeded\.|^got exception: ",
    re.IGNORECASE,
)
# Pi が、要約の応答が出力上限で切れたときに書く文の一部
_PI_SUMMARY_CUT = "hit the token cap"

# Harbor の接続部が、標準出力を保存するファイル名（agent/ の下）
LOG_NAMES = {"pi": "pi.txt", "opencode": "opencode.txt"}

# Pi が、引数の欠けた呼び出しと、出力上限で切れた呼び出しを、実行せずに返す文の書き出し
_PI_MALFORMED = ("Invalid arguments for tool ", "Validation failed for tool ", 'Tool call "')


# 1課題の記録から読んだ、終わり方と失敗したツール呼び出しの数。
# malformed は引数の欠けや無いツール名で実行されなかったもの、failed は実行してエラーか 0 以外の終了コードになったもの
@dataclass
class HarnessLog:
    end: str = END_CUT
    malformed: int = 0
    failed: int = 0
    # 出力上限で切れた応答の数。切れた後に続いた分と、要約の応答も含む
    cut_replies: int = 0
    # OpenCode が補助Agentを呼んだ数。その中のツール呼び出しは標準出力にも軌跡にも残らず、ほかの数に入らない
    subagents: int = 0
    # エラーで終わったときの文。状態コードが分かれば「500: 」のように先頭に付く
    error: str = ""


def _events(path: Path) -> Iterator[dict[str, Any]]:
    """1行1件の JSON を順に返す。混ざった文字だけの行と、打ち切りで途中までになった行は飛ばす。"""
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event


def _error_end(error: str) -> str:
    """エラーの文から、文脈長の超過、推論サーバの故障、その他（壊れた要求、モデルの出力、原因の分からないもの）を分ける。"""
    if _CONTEXT_EXCEEDED in error:
        return END_CONTEXT
    if _OUTPUT_MISMATCH in error:
        return END_ERROR
    if status := re.match(r"\d{3}\b", error):
        return END_DOWN if status[0] >= "500" else END_ERROR
    return END_DOWN if _DOWN_WITHOUT_STATUS.search(error) else END_ERROR


def _reply_error(message: str) -> str:
    """OpenCode が JSON のまま残した、応答の途中で届いたエラーから文だけを取り出し、Pi の記録とそろえる。"""
    try:
        body = json.loads(message)
    except ValueError:
        return message
    return str(body.get("message") or message) if isinstance(body, dict) else message


def _read_pi(events: Iterator[dict[str, Any]]) -> HarnessLog:
    """Pi の記録を読む。終わり方は最後の応答の stopReason で決め、agent_settled が無ければ打ち切りとする。"""
    log = HarnessLog()
    last = END_CUT
    for event in events:
        if event.get("type") == "agent_settled":
            log.end = last
        if event.get("type") == "compaction_end":
            log.cut_replies += _PI_SUMMARY_CUT in (event.get("errorMessage") or "")
        if event.get("type") != "message_end":
            continue
        message = event["message"]
        texts = [part.get("text") or "" for part in message.get("content") or [] if part.get("type") == "text"]
        if message["role"] == "assistant":
            log.error = message.get("errorMessage") or ""
            log.cut_replies += message.get("stopReason") == "length"
            ends = {"length": END_LENGTH, "error": _error_end(log.error)}
            ends["stop"] = END_NORMAL if any(text.strip() for text in texts) else END_EMPTY
            last = ends.get(message.get("stopReason"), END_CUT)
        elif message["role"] == "toolResult" and message.get("isError"):
            text = "".join(texts)
            unknown_tool = text == f"Tool {message.get('toolName')} not found"
            if unknown_tool or text.startswith(_PI_MALFORMED):
                log.malformed += 1
            else:
                log.failed += 1
    return log


def _read_opencode(events: Iterator[dict[str, Any]]) -> HarnessLog:
    """OpenCode の記録を読む。応答は step_start から step_finish までで、終わりの行が無い応答は打ち切りとする。"""
    log = HarnessLog()
    has_text = False
    for event in events:
        part = event.get("part") or {}
        match event.get("type"):
            case "step_start":
                log.end, log.error, has_text = END_CUT, "", False
            case "text":
                has_text = has_text or bool((part.get("text") or "").strip())
            case "step_finish":
                ends = {"length": END_LENGTH, "stop": END_NORMAL if has_text else END_EMPTY}
                log.end = ends.get(part.get("reason"), END_CUT)
                log.cut_replies += part.get("reason") == "length"
            case "error":
                error = event.get("error") or {}
                data = error.get("data") or {}
                log.error = _reply_error(str(data.get("message") or error.get("name") or ""))
                if status := data.get("statusCode"):
                    log.error = f"{status}: {log.error}"
                log.end = _error_end(log.error)
            case "tool_use":
                state = part.get("state") or {}
                log.subagents += part.get("tool") == "task"
                # 引数が JSON として読めない呼び出しと無いツール名は、invalid という名前のツールの成功として残る
                if part.get("tool") == "invalid" or "was called with invalid arguments" in (state.get("error") or ""):
                    log.malformed += 1
                # 時間切れで止めたコマンドは exit が null になる
                elif state.get("status") == "error" or (state.get("metadata") or {}).get("exit", 0) != 0:
                    log.failed += 1
    return log


def read_harness_log(agent_dir: Path, harness_id: str) -> HarnessLog | None:
    """1課題の agent/ にある標準出力の記録を読む。対応していないハーネスか、記録が無ければ None。"""
    name = LOG_NAMES.get(harness_id)
    if name is None or not (agent_dir / name).is_file():
        return None
    events = _events(agent_dir / name)
    return _read_pi(events) if harness_id == "pi" else _read_opencode(events)
