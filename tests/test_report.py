"""記録と conf から README の表が作れること、総合と並び順の規則を確かめる。"""

import dataclasses
import re
from pathlib import Path

import pytest

from localbench.records import RunRecord
from localbench.report import figures, overview, tables, upstream
from localbench.report.catalog import WeightsInfo, load_base_models, load_servers, load_weights
from localbench.report.cli import END_MARKER, START_MARKER, replace_between_markers

CONF = Path(__file__).resolve().parents[1] / "conf"
REPORT_CFG = {
    "composite_weights": {"code": 1, "paperapp": 1, "paperbot": 1},
    "headline_speed": {"input_tokens": 4096, "concurrency": 1},
    "published_columns": [{"key": "livecodebench_v6", "label": "LCB v6"}],
}


def _record(weights_id, bench, metrics, created_at="2026-12-19T00:00:00+09:00", status="ok", harness=None):
    return RunRecord(
        run_id=f"{weights_id}-{bench}-{created_at}",
        created_at=created_at,
        status=status,
        weights_id=weights_id,
        base_model_id="",
        engine_id="eng",
        server_id="srv",
        bench_id=bench,
        host_id="emma",
        production_paused=True,
        metrics=metrics,
        harness_id=harness,
    )


def _speed(decode):
    point = {
        "input_tokens": 4096,
        "concurrency": 1,
        "status": "ok",
        "prefill_tps": 1000.0,
        "decode_tps": decode,
        "ttft_s": 0.5,
        "aggregate_output_tps": decode,
    }
    return {"points": [point]}


def test_catalog_resolves_base_model_and_published_scores():
    weights = {w.id: w for w in load_weights(CONF)}
    bases = load_base_models(CONF)
    w = weights["gemma4-26b-a4b-it-mxfp4"]
    assert w.base_model_id == "gemma4-26b-a4b-it"
    assert bases[w.base_model_id]["published"]["scores"]["livecodebench_v6"] == 77.1


def test_group_keeps_latest_ok_record_per_bench():
    rows = tables.group_by_config(
        [
            _record("a", "speed", _speed(10.0), created_at="2026-12-01T00:00:00+09:00"),
            _record("a", "speed", _speed(20.0), created_at="2026-12-02T00:00:00+09:00"),
            _record("a", "speed", _speed(99.0), created_at="2026-12-03T00:00:00+09:00", status="failed"),
        ]
    )
    assert len(rows) == 1
    assert rows[0].latest["speed"].metrics["points"][0]["decode_tps"] == 20.0


CODE_IDS = ["code-a", "code-b"]


def _code(harness, bench, passed, total=20):
    return _record("a", bench, {"pass_rate": passed / total, "passed": passed, "total": total}, harness=harness)


def test_code_columns_reference_all_mean_and_best():
    rows = tables.group_by_config(
        [
            _code("h1", "code-a", 10),
            _code("h1", "code-b", 14),  # 平均 60%
            _code("h2", "code-a", 16),
            _code("h2", "code-b", 18),  # 平均 85%
            _code("h3", "code-a", 20),  # code-b が無いので、どの値にも使わない
        ]
    )
    row = rows[0]
    # 基準のハーネス（主表の code）は、他のハーネスの方が高くてもその値を使う
    ctx = tables.ScoreContext(code_bench_ids=tuple(CODE_IDS), reference_harness="h1")
    assert tables._column_score(row, "code", ctx) == pytest.approx(60)
    # 最良は名前とそろった数を添える。h3 はそろっていないので数えない
    assert tables.code_best(row, CODE_IDS) == (pytest.approx(85), "h2", 2)
    assert tables._best_cell(tables.code_best(row, CODE_IDS), 3) == "85.0（h2、2/3）"
    # 全ハーネス平均は、1つでも欠けていれば出さない
    assert tables.code_all_mean(row, CODE_IDS, ["h1", "h2"]) == pytest.approx(72.5)
    assert tables.code_all_mean(row, CODE_IDS, ["h1", "h2", "h3"]) is None


def test_composite_requires_all_scores():
    full = [
        _code("h1", "code-a", 12),
        _code("h1", "code-b", 12),
        _record("a", "paperapp", {"score": 90}),
        _record("a", "paperbot", {"score": 30}),
    ]
    ctx = tables.ScoreContext(code_bench_ids=tuple(CODE_IDS), reference_harness="h1")
    row = tables.group_by_config(full)[0]
    assert tables.composite_score(row, REPORT_CFG["composite_weights"], ctx) == pytest.approx(60)
    partial = tables.group_by_config(full[:3])[0]
    assert tables.composite_score(partial, REPORT_CFG["composite_weights"], ctx) is None


def test_coding_table_shows_unmeasured_configs_as_blank_and_one_row_per_harness():
    cfg = {**REPORT_CFG, "code_benches": [{"id": "code-a", "label": "A"}, {"id": "code-b", "label": "B"}]}
    unmeasured = tables.group_by_config([_record("x", "speed", _speed(50.0))])
    text = tables.coding_table(unmeasured, {}, {}, {}, cfg)
    assert text.splitlines()[2].startswith("| `x` |") and "| — | — | — |" in text
    measured = tables.group_by_config([_code("h1", "code-a", 10), _code("h2", "code-a", 5)])
    lines = tables.coding_table(measured, {}, {}, {}, cfg).splitlines()
    assert len(lines) == 4
    assert "50% (10/20)" in lines[2] and "25% (5/20)" in lines[3]


def test_split_code_rows_puts_measured_first_by_total_passed():
    cfg = {**REPORT_CFG, "code_benches": [{"id": "code-a", "label": "A"}, {"id": "code-b", "label": "B"}]}

    def code(weights_id, bench, passed):
        return _record(weights_id, bench, {"pass_rate": passed / 20, "passed": passed, "total": 20}, harness="h1")

    rows = tables.group_by_config(
        [
            _record("none", "speed", _speed(50.0)),
            code("partial", "code-a", 19),  # 1種だけ測った構成は合計 19
            code("full", "code-a", 12),
            code("full", "code-b", 10),  # 合計 22
        ]
    )
    measured, unmeasured = tables.split_code_rows(rows, cfg)
    assert [r.weights_id for r in measured] == ["full", "partial"]
    assert [r.weights_id for r in unmeasured] == ["none"]


def test_coding_table_weights_time_per_task_by_measured_trials():
    cfg = {**REPORT_CFG, "code_benches": [{"id": "code-a", "label": "A"}, {"id": "code-b", "label": "B"}]}
    # code-a は20件すべて実測で平均10分、code-b は19件が欠損し実測1件で1分。
    # 単純平均なら 5.5 分だが、実測21件の加重平均は (10*20 + 1*1) / 21 = 9.571… → 9.6 分
    records = [
        _record(
            "a",
            "code-a",
            {"pass_rate": 0.5, "passed": 10, "total": 20, "time_per_task_min": 10.0, "time_missing": 0},
            harness="h1",
        ),
        _record(
            "a",
            "code-b",
            {"pass_rate": 0.0, "passed": 0, "total": 20, "time_per_task_min": 1.0, "time_missing": 19},
            harness="h1",
        ),
    ]
    lines = tables.coding_table(tables.group_by_config(records), {}, {}, {}, cfg).splitlines()
    assert "| 50% (10/20) | 0% (0/20) | 9.6 |" in lines[2]


def test_group_by_config_ignores_trial_and_incomplete_records():
    records = [
        _code("h1", "code-a", 10),
        _record(
            "a",
            "code-a",
            {"pass_rate": 1.0, "passed": 1, "total": 1},
            created_at="2026-12-20T00:00:00+09:00",
            status="trial",
            harness="h1",
        ),
        _record(
            "a",
            "code-a",
            {"pass_rate": 1.0, "passed": 3, "total": 3},
            created_at="2026-12-21T00:00:00+09:00",
            status="incomplete",
            harness="h1",
        ),
    ]
    rows = tables.group_by_config(records)
    assert rows[0].code[("h1", "code-a")].metrics["passed"] == 10


def test_coding_table_distinguishes_tool_error_rate_unsupported_and_unmeasured():
    cfg = {**REPORT_CFG, "code_benches": [{"id": "code-a", "label": "A"}]}
    records = [
        _record(
            "a",
            "code-a",
            {
                "pass_rate": 0.5,
                "passed": 10,
                "total": 20,
                "tool_error_rate": 0.125,
                "tool_error_rule": "claude-code",
            },
            harness="h-rate",
        ),
        _record(
            "a",
            "code-a",
            {
                "pass_rate": 0.5,
                "passed": 10,
                "total": 20,
                "tool_error_rate": 0.0,
                "tool_error_rule": "pi",
            },
            harness="h-zero",
        ),
        _record(
            "a",
            "code-a",
            {
                "pass_rate": 0.5,
                "passed": 10,
                "total": 20,
                "tool_error_rate": None,
                "tool_error_rule": "codex",
            },
            harness="h-no-calls",
        ),
        _record(
            "a",
            "code-a",
            {
                "pass_rate": 0.5,
                "passed": 10,
                "total": 20,
                "tool_error_rate": None,
                "tool_error_rule": "unsupported",
            },
            harness="h-unsupported",
        ),
        _record("b", "speed", _speed(50.0)),
    ]
    lines = tables.coding_table(tables.group_by_config(records), {}, {}, {}, cfg).splitlines()
    by_harness = {line.split("|")[4].strip(): line for line in lines[2:]}
    assert "| 50% (10/20) | — | 12.5% | — |" in by_harness["`h-rate`"]
    assert "| 50% (10/20) | — | 0.0% | — |" in by_harness["`h-zero`"]
    assert "| 50% (10/20) | — | — | — |" in by_harness["`h-no-calls`"]
    assert "| 50% (10/20) | — | 判定不可 | — |" in by_harness["`h-unsupported`"]
    assert "| — | — | — | 50.0 |" in by_harness["—"]


def test_leaderboard_orders_by_decode_when_no_composite_and_shows_published():
    weights = {w.id: w for w in load_weights(CONF)}
    bases = load_base_models(CONF)
    rows = tables.group_by_config(
        [
            _record("gemma4-26b-a4b-it-mxfp4", "speed", _speed(50.0)),
            _record("qwen38-flash-next-ud-iq4_xs", "speed", _speed(25.0)),
        ]
    )
    text = tables.leaderboard(rows, weights, {}, bases, REPORT_CFG)
    lines = text.splitlines()
    assert "Gemma 4 26B-A4B-it" in lines[2] and "77.1" in lines[2]
    assert "Qwen3.8-Flash-Next" in lines[3] and "91.9" in lines[3]


def test_replace_between_markers_keeps_surrounding_text_and_rejects_missing_markers():
    text = f"前\n{START_MARKER}\n古い表\n{END_MARKER}\n後\n"
    out = replace_between_markers(text, "新しい表")
    assert out == f"前\n{START_MARKER}\n新しい表\n{END_MARKER}\n後\n"
    with pytest.raises(ValueError):
        replace_between_markers("目印なし", "表")


def test_servers_link_to_their_config_files_and_resolve_engines():
    servers = {s.id: s for s in load_servers(CONF)}
    prod = servers["gemma4-llamacpp-mxfp4-np16"]
    assert prod.status == "production"
    assert prod.engine_id == "llamacpp-20261207"
    assert (CONF.parent / prod.rel_path).is_file()
    weights = {w.id: w for w in load_weights(CONF)}
    text = tables.servers_table(list(servers.values()), weights)
    assert f"]({prod.rel_path})" in text
    # 不採用の手法も経緯とともに残る
    assert "| 不採用 |" in text


def test_every_server_targets_existing_weights():
    weight_ids = {w.id for w in load_weights(CONF)}
    for server in load_servers(CONF):
        assert set(server.for_weights or []) <= weight_ids, server.id


def test_config_details_handles_rows_with_only_harness_records():
    rows = tables.group_by_config([_code("h1", "harness-smoke", 1, total=1)])
    assert "| `a` | `srv` |" in tables.config_details(rows)


def test_score_keys_select_metric_per_column():
    rows = tables.group_by_config([_record("a", "paperapp", {"score": 97.2, "llm_score": 93.0})])
    assert tables._column_score(rows[0], "paperapp", tables.ScoreContext(score_keys={"paperapp": "llm_score"})) == 93.0
    assert tables._column_score(rows[0], "paperapp", tables.ScoreContext()) == 97.2


def _make_record(
    weights_id,
    server_id,
    bench,
    metrics,
    created_at="2026-12-20T00:00:00+09:00",
    harness=None,
    vram=None,
):
    rec = _record(weights_id, bench, metrics, created_at=created_at, harness=harness)
    rec.server_id = server_id
    if vram is not None:
        rec.engine_stats = {"gpu_memory_used_mib_after_load": vram}
    return rec


def test_has_code_bench_results():
    cfg = {**REPORT_CFG, "code_benches": [{"id": "code-a", "label": "A"}]}
    only_smoke = tables.group_by_config(
        [_make_record("w", "s", "harness-smoke", {"passed": 1, "total": 1}, harness="codex")]
    )
    assert tables.has_code_bench_results(only_smoke, cfg) is False
    with_code = tables.group_by_config(
        [_make_record("w", "s", "code-a", {"pass_rate": 0.5, "passed": 1, "total": 2}, harness="codex")]
    )
    assert tables.has_code_bench_results(with_code, cfg) is True


def test_model_summary_table_picks_best_per_weight_and_does_not_mix_configs():
    def speed_metrics(dec4, dec32=None, c4=None):
        points = [
            {
                "input_tokens": 4096,
                "concurrency": 1,
                "status": "ok",
                "prefill_tps": 1000.0,
                "decode_tps": dec4,
                "ttft_s": 1.0,
                "aggregate_output_tps": dec4,
            }
        ]
        if dec32 is not None:
            points.append(
                {
                    "input_tokens": 32768,
                    "concurrency": 1,
                    "status": "ok",
                    "prefill_tps": 900.0,
                    "decode_tps": dec32,
                    "ttft_s": 2.0,
                    "aggregate_output_tps": dec32,
                }
            )
        if c4 is not None:
            points.append(
                {
                    "input_tokens": 4096,
                    "concurrency": 4,
                    "status": "ok",
                    "prefill_tps": 500.0,
                    "decode_tps": c4 / 4,
                    "ttft_s": 3.0,
                    "aggregate_output_tps": c4,
                }
            )
        return {"points": points}

    records = [
        # 重み w1 の遅い構成（接続確認に合格しているが選ばれない）
        _make_record("w1", "srv-slow", "speed", speed_metrics(50.0, dec32=40.0, c4=80.0), vram={"0": 5000}),
        _make_record("w1", "srv-slow", "harness-smoke", {"passed": 1, "total": 1}, harness="claude-code"),
        # 重み w1 の最良構成（接続確認なし → 別構成の CC ○ を混ぜない）
        _make_record("w1", "srv-fast", "speed", speed_metrics(150.0, dec32=140.0), vram={"0": 8000, "1": 16000}),
        # 重み w2（CC ○ / CX ×、c4 あり）
        _make_record("w2", "srv-w2", "speed", speed_metrics(100.0, dec32=95.0, c4=110.0), vram={"0": 6000, "1": 12000}),
        _make_record("w2", "srv-w2", "harness-smoke", {"passed": 1, "total": 1}, harness="claude-code"),
        _make_record("w2", "srv-w2", "harness-smoke", {"passed": 0, "total": 1}, harness="codex"),
    ]
    rows = tables.group_by_config(records)
    text = tables.model_summary_table(rows, {}, {}, {}, REPORT_CFG)
    lines = text.splitlines()
    # ヘッダ + 区切り + w1 最良 + w2 = 4行
    assert len(lines) == 4
    assert "`srv-fast`" in lines[2] and "150.0" in lines[2] and "140.0" in lines[2]
    assert "G0:8000, G1:16000" in lines[2]
    assert lines[2].endswith("| — |")  # srv-slow の接続確認を混ぜない
    assert "`srv-w2`" in lines[3] and "110.0" in lines[3] and "CC ○ / CX ×" in lines[3]


def _manim(created_at, tts, status="ok", weights_id="a", llm_elapsed=5400.0):
    llm = {
        "elapsed_s": llm_elapsed,
        "stops": [{"after_s": 250.0, "missing": ["REPORT.md"]}],
        "server_tokens": {"tokens_predicted": 123456, "prompt_tokens": 2345678},
        "claude": {"subagent_launches": 7},
    }
    record = _record(weights_id, "manimbench", {"llm": llm, "tts": tts}, created_at=created_at, status=status)
    record.harness_id = "claude-code"
    return record


def test_manim_table_has_one_row_per_weights_server_and_tts():
    done = {
        "status": "ok",
        "video_s": 754.4,
        "synth": {"elapsed_s": 300.0},
        "render": {"elapsed_s": 1800.0},
        "qa": {"passed": False, "failed_checks": ["av_diff"]},
        "video_file": "a_tts-1.mp4",
    }
    records = [
        _manim("2026-12-20T00:00:00+09:00", {"tts-1": {"status": "failed", "reason": "古い"}}),
        _manim("2026-12-21T00:00:00+09:00", {"tts-1": done}),
        # TTS だけを後から足した記録
        _manim("2026-12-22T00:00:00+09:00", {"tts-2": {"status": "failed", "reason": "音声合成が失敗"}}),
        # 時間切れは載せ、実行役の失敗は載せない
        _manim("2026-12-20T00:00:00+09:00", {"tts-1": {"status": "skipped", "reason": "時間切れ"}}, "incomplete", "b"),
        _manim("2026-12-23T00:00:00+09:00", {"tts-1": done}, "failed", "c"),
    ]
    lines = tables.manim_table(records, ["manimbench"], {}).splitlines()
    assert len(lines) == 2 + 3
    row = lines[2]
    assert row.startswith("| `a` | `srv` | `tts-1` | ○ | 12:34 | 90.0 | 1 | 123,456 | 2,345,678 | 7 | 5.0 | 30.0 |")
    assert "不合格（av_diff）" in row and "`a_tts-1.mp4`" in row
    assert "| `tts-2` | ×（音声合成が失敗） |" in lines[3]
    assert lines[4].startswith("| `b` | `srv` | `tts-1` | ×（時間切れ） |")


def test_manim_table_marks_video_of_incomplete_run_as_partial():
    done = {"status": "ok", "video_file": "a_tts-1.mp4"}
    record = _manim("2026-12-21T00:00:00+09:00", {"tts-1": done}, "incomplete")
    row = tables.manim_table([record], ["manimbench"], {}).splitlines()[2]
    assert "| △（動画はあるが LLM の工程が未完了） |" in row


def test_manim_records_stay_out_of_config_rows():
    record = _manim("2026-12-21T00:00:00+09:00", {"tts-1": {"status": "ok"}})
    entries = tables.latest_manim_entries([record, _record("a", "speed", _speed(10.0))], ["manimbench"])
    assert [(r.bench_id, tts_id) for r, tts_id, _ in entries] == [("manimbench", "tts-1")]


def _on_server(record, server_id):
    return dataclasses.replace(record, server_id=server_id, run_id=f"{record.run_id}-{server_id}")


def _weights(weights_id, name):
    return WeightsInfo(weights_id, name, "base", None, "Q4", 10.0, "local", None, [])


OVERVIEW_CFG = {
    **REPORT_CFG,
    "code_reference_harness": "h1",
    "code_benches": [{"id": "code-a", "label": "A"}, {"id": "code-b", "label": "B"}],
}


def test_summarize_models_takes_coding_from_complete_config_and_fastest_speed():
    def code(weights_id, bench, passed, harness="h1"):
        return _record(weights_id, bench, {"pass_rate": passed / 20, "passed": passed, "total": 20}, harness=harness)

    records = [
        # 重み a: コード向けの設定 code で2種とも測り（平均 75%、速度 100）、別の設定 fast の方が速い（150）
        _on_server(code("a", "code-a", 16), "code"),
        _on_server(code("a", "code-b", 14), "code"),
        _on_server(_record("a", "speed", _speed(100.0)), "code"),
        _on_server(_record("a", "speed", _speed(150.0)), "fast"),
        # 基準以外のハーネスの成績は使わない
        _on_server(code("a", "code-a", 20, harness="h2"), "fast"),
        # 重み b: 1種だけ測ったのでコーディングは出さない
        code("b", "code-a", 20),
        _record("b", "speed", _speed(300.0)),
    ]
    rows = tables.group_by_config(records)
    summaries = overview.summarize_models(
        rows, {"a": _weights("a", "A 4B"), "b": _weights("b", "B 8B")}, OVERVIEW_CFG, {}
    )
    assert [s.weights_id for s in summaries] == ["a", "b"]
    a, b = summaries
    assert a.coding == pytest.approx(75.0)
    assert a.code_passed == {"code-a": (16, 20), "code-b": (14, 20)}
    assert (a.coding_decode_tps, a.best_decode_tps) == (100.0, 150.0)
    assert b.coding is None and b.code_passed == {"code-a": (20, 20)}

    table = overview.overview_table(summaries, OVERVIEW_CFG).splitlines()
    assert table[2] == "| 1 | A 4B | Q4 | **75%** | 16/20 | 14/20 | 150 | 10 |"
    assert table[3] == "| 2 | B 8B | Q4 | — | 20/20 | — | 300 | 10 |"


def _swe(weights_id, passed):
    """SWE-bench の課題 t0, t1, ... の合否が passed になる記録を作る。"""
    per_task = [{"task_name": f"t{i}", "passed": ok} for i, ok in enumerate(passed)]
    metrics = {"pass_rate": sum(passed) / len(passed), "passed": sum(passed), "total": len(passed)}
    return _record(weights_id, upstream.SWE_BENCH, {**metrics, "per_task": per_task}, harness="h1")


def test_upstream_fetches_are_shown_without_changing_scores_and_unjudged_is_not_zero():
    cfg = {**OVERVIEW_CFG, "code_benches": [{"id": upstream.SWE_BENCH, "label": "SWE"}]}
    records = {w: _swe(w, [True, True, True, False]) for w in ("fetched", "clean", "partial", "unjudged")}
    none = ("なし", "")
    judged = {
        "fetched": {
            "t0": ("差分", "PR・commit の URL"),
            "t1": ("ファイル", "pip install"),
            "t2": none,
            "t3": ("試みのみ", "検索・一覧の URL"),
        },
        "clean": dict.fromkeys(("t0", "t1", "t2", "t3"), none),
        # 1課題でも調べていなければ、数えずに未判定とする
        "partial": dict.fromkeys(("t0", "t1", "t2"), none),
    }
    verdicts = {records[w].run_id: tasks for w, tasks in judged.items()}
    rows = tables.group_by_config([*records.values(), _record("unmeasured", "speed", _speed(10.0))])

    summaries = overview.summarize_models(rows, {w: _weights(w, w) for w in [*records, "unmeasured"]}, cfg, verdicts)
    cells = {line.split(" | ")[1]: line for line in overview.overview_table(summaries, cfg).splitlines()[2:]}
    assert "| **75%** | 3/4 | 1/2 (1+1) |" in cells["fetched"]
    assert "| **75%** | 3/4 | 3/4 (0+0) |" in cells["clean"]
    assert "| **75%** | 3/4 | 未判定 |" in cells["partial"]
    assert "| **75%** | 3/4 | 未判定 |" in cells["unjudged"]
    assert "| — | — | — |" in cells["unmeasured"]

    lines = tables.upstream_table(rows, verdicts).splitlines()[2:]
    assert lines[0] == "| `fetched` | `h1` | 3/4 | 1 | 1（うち `pip install` 1） | 1 | 2/3 | 1/2 |"
    assert lines[1] == "| `clean` | `h1` | 3/4 | 0 | 0 | 0 | 3/4 | 3/4 |"
    assert lines[3] == "| `unjudged` | `h1` | 3/4 | 未判定 | 未判定 | 未判定 | 未判定 | 未判定 |"
    assert tables.upstream_task_table(rows, verdicts).splitlines()[2:] == [
        "| `fetched` | `h1` | t0 | 差分 | PR・commit の URL | ○ |",
        "| `fetched` | `h1` | t1 | ファイル | pip install | ○ |",
        "| `fetched` | `h1` | t3 | 試みのみ | 検索・一覧の URL | × |",
    ]


def test_bar_chart_sorts_bars_and_escapes_labels():
    svg = figures.bar_chart(
        "速度", "条件", [figures.Bar("small <a>", 10.0, "10"), figures.Bar("big & fast", 90.0, "90")], unit="%"
    )
    assert svg.startswith("<svg") and 'width="520"' in svg
    assert "small &lt;a&gt;" in svg and "big &amp; fast" in svg
    assert svg.index("big &amp; fast") < svg.index("small &lt;a&gt;")


def test_scatter_chart_keeps_labels_of_close_points_apart():
    points = [figures.Point("model one", 166.8, 48.3), figures.Point("model two", 166.1, 46.7)]
    svg = figures.scatter_chart("図", "説明", points, x_label="x", y_label="y", y_bounds=(0, 100), y_unit="%")
    boxes = []
    for m in re.finditer(r'<text x="([\d.]+)" y="([\d.]+)" font-size="12"[^>]*>(model [a-z]+)</text>', svg):
        x, y = float(m.group(1)), float(m.group(2))
        boxes.append((x, y - 11, figures.text_width(m.group(3), 12), 14))
    assert len(boxes) == 2
    (x1, y1, w1, h1), (x2, y2, w2, h2) = boxes
    assert not (x1 < x2 + w2 and x2 < x1 + w1 and y1 < y2 + h2 and y2 < y1 + h1)


def test_nice_range_pads_points_and_stays_in_bounds():
    assert figures.nice_range(46.7, 85.0, floor=0, ceiling=100) == (40, 100, 20)
    assert figures.nice_max(265.5) == (300, 100)


def test_overview_references_only_generated_figures_and_details_links_work_from_docs():
    from localbench.report import cli

    inputs = cli.load_inputs(CONF.parent)
    body, svgs = cli.render_overview(inputs)
    referenced = set(re.findall(r'src="docs/figures/([^"]+)"', body))
    assert referenced == set(svgs)
    details = cli.details_page(inputs)
    # docs/ に置くページなので、リポジトリ内へのリンクは1段上から辿る
    assert "](conf/" not in details and "](../conf/server/" in details
