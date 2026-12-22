"""localbench-tune の純粋関数（候補展開・VRAM予算判定・順位付け・昇格選択・YAML生成）を確かめる。"""

import pytest
from omegaconf import OmegaConf

from localbench.tune import fetch, sweep


def test_parse_aux_spec():
    assert fetch.parse_aux_spec("org/repo:dir/model.gguf") == ("org/repo", "dir/model.gguf")
    with pytest.raises(ValueError):
        fetch.parse_aux_spec("invalid-without-colon")
    with pytest.raises(ValueError):
        fetch.parse_aux_spec(":path.gguf")


def test_merge_candidate_overrides_and_removes_null_args():
    base = {
        "cuda_visible_devices": "0,1",
        "vram_budget_mib": {"0": 15800, "1": 45000},
        "args": {"n-gpu-layers": 999, "spec-type": "draft-mtp", "model-draft": "/d.gguf"},
    }
    cand = {
        "id": "no-spec",
        "role": "coding",
        "args": {"spec-type": None, "model-draft": None, "parallel": 1},
    }
    merged = sweep.merge_candidate(base, cand)
    assert merged["id"] == "no-spec"
    assert merged["role"] == "coding"
    assert merged["cuda_visible_devices"] == "0,1"
    assert merged["args"] == {"n-gpu-layers": 999, "parallel": 1}


def test_check_vram_budget():
    ok, violations = sweep.check_vram_budget({"0": 14000, "1": 44000}, {"0": 15800, "1": 45000})
    assert ok and violations == []
    ok, violations = sweep.check_vram_budget({"0": 14000, "1": 46500}, {"0": 15800, "1": 45000})
    assert not ok and len(violations) == 1 and "GPU1" in violations[0]


def test_rank_and_select_promotions_per_role():
    items = [
        {"id": "failed", "role": "coding", "status": "failed", "vram_ok": False, "decode_tps": 999.0},
        {"id": "over", "role": "coding", "status": "ok", "vram_ok": False, "decode_tps": 300.0},
        {"id": "c-slow", "role": "coding", "status": "ok", "vram_ok": True, "decode_tps": 80.0, "prefill_tps": 1000.0},
        {"id": "c-fast", "role": "coding", "status": "ok", "vram_ok": True, "decode_tps": 120.0, "prefill_tps": 900.0},
        {"id": "u-ok", "role": "unified", "status": "ok", "vram_ok": True, "decode_tps": 70.0, "prefill_tps": 2000.0},
    ]
    ranked = sweep.rank_results(items)
    assert [r["id"] for r in ranked] == ["c-fast", "c-slow", "u-ok", "over", "failed"]
    assert [r["id"] for r in sweep.select_promotions(ranked, promote_n=2)] == ["c-fast", "c-slow"]
    assert [r["id"] for r in sweep.select_promotions(ranked, per_role=True)] == ["c-fast", "u-ok"]


def test_render_server_yaml_and_summary_markdown():
    cand = {
        "id": "demo-fast",
        "name": "Demo Fast",
        "role": "coding",
        "cuda_visible_devices": "0,1",
        "args": {"n-gpu-layers": 999, "kv-unified": True},
    }
    text = sweep.render_server_yaml(cand, "llamacpp_20261219", "demo-w", "candidate", "要約", "2026-12-19")
    loaded = OmegaConf.to_container(OmegaConf.create(text), resolve=True)
    assert loaded["id"] == "demo-fast"
    assert loaded["defaults"] == [{"/engine@engine": "llamacpp_20261219"}]
    assert loaded["for_weights"] == ["demo-w"]
    assert loaded["args"]["kv-unified"] is True

    item = {
        **cand,
        "status": "ok",
        "decode_tps": 123.4,
        "prefill_tps": 5678.9,
        "vram_ok": True,
        "vram_used_mib": {"0": 14000},
    }
    md = sweep.format_summary_markdown([item])
    assert "`demo-fast`" in md and "123.4" in md and "OK" in md


def test_build_harness_check_command():
    cmd = sweep.build_harness_check_command(["claude-code", "codex"], "demo_w", "demo_bm/demo_srv")
    assert cmd == [
        "uv",
        "run",
        "localbench-harness",
        "check",
        "claude-code",
        "codex",
        "-o",
        "weights=demo_w",
        "-o",
        "server=demo_bm/demo_srv",
    ]
