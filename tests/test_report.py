"""記録と conf から README の表が作れること、総合と並び順の規則を確かめる。"""

from pathlib import Path

import pytest

from localbench.records import RunRecord
from localbench.report import tables
from localbench.report.catalog import load_base_models, load_servers, load_weights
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
