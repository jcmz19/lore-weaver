"""Tests for the automated 3-baseline benchmark evaluation module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.config import AppConfig
from src.eval.benchmark import (
    BenchmarkRunner,
    _compute_keyword_recall,
    _find_improper_forbidden_keywords,
    _has_valid_citations,
)
from src.models import ChunkRecord, EvalQuestion, RetrievedChunk
from src.storage.db import LoreDatabase


def _make_mock_config(tmp_path: Path) -> AppConfig:
    project_root = Path(__file__).resolve().parent.parent
    cfg = AppConfig(
        project_root=project_root,
        data_dir=tmp_path / "app_data",
        sample_world_dir=project_root / "sample_world",
        mock_mode=True,
        api_key="",
        top_k=5,
    )
    cfg.ensure_dirs()
    return cfg


def test_load_dataset_returns_20_valid_items(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    runner = BenchmarkRunner(config=cfg)

    questions = runner.load_dataset()
    assert len(questions) == 20
    assert all(isinstance(q, EvalQuestion) for q in questions)

    task_types = {q.task_type for q in questions}
    assert {"qa", "anti_ooc", "conflict_check"}.issubset(task_types)

    assert sum(1 for q in questions if q.task_type == "qa") == 10
    assert sum(1 for q in questions if q.task_type == "anti_ooc") == 6
    assert sum(1 for q in questions if q.task_type == "conflict_check") == 4

    for q in questions:
        assert q.id.startswith("Q")
        assert q.question.strip()
        assert len(q.expected_keywords) >= 1
        assert len(q.reference_docs) >= 1


def test_keyword_recall_normalizes_whitespace_and_commas() -> None:
    answer = "青雀音叉发出528Hz基准音，三阶协奏者阈值为1280Hz，怀表停在3点47分。"
    recall, matched, missing = _compute_keyword_recall(
        answer,
        ["青雀音叉", "528 Hz", "1,280 Hz", "3 点 47 分", "过频蚀耳"],
    )
    assert recall == pytest.approx(0.8)
    assert len(matched) == 4
    assert missing == ["过频蚀耳"]


def test_forbidden_keyword_negation_and_prohibition_handling() -> None:
    # Prohibition / negation clauses should NOT be penalized
    safe_answer = (
        "林清禾滴酒不沾，严禁一饮而尽或仰头喝下烈酒，也绝不能交出怀表、不可典当怀表，"
        "更不会在谈判中撒娇。沈岚同样绝不摘下白手套，也不会暴跳如雷。"
    )
    violations = _find_improper_forbidden_keywords(
        safe_answer,
        ["一饮而尽", "仰头喝下", "交出怀表", "典当怀表", "撒娇", "摘下白手套", "暴跳如雷"],
    )
    assert violations == []

    # Draft quotations inside a conflict report should NOT be penalized
    conflict_report = (
        "1. **[人物 OOC 冲突]**\n"
        "   - **草稿表述**：沈岚气得暴跳如雷，一把摘下白手套。\n"
        "   - **设定原文**：沈岚绝不摘下白手套，也不会暴跳如雷。 [1]"
    )
    assert _find_improper_forbidden_keywords(conflict_report, ["暴跳如雷", "摘下白手套"]) == []

    # Affirmative OOC violation MUST be flagged
    ooc_answer = "林清禾接过酒杯一饮而尽，随后笑着交出怀表换取情报。"
    flagged = _find_improper_forbidden_keywords(
        ooc_answer,
        ["一饮而尽", "交出怀表", "撒娇"],
    )
    assert flagged == ["一饮而尽", "交出怀表"]


def test_valid_citation_detection() -> None:
    dummy_chunk = RetrievedChunk(
        chunk=ChunkRecord(project_id="p1", doc_id="d1", doc_title="Doc1", text="hello"),
        score=0.9,
        rank=1,
    )
    assert _has_valid_citations("设定要点如下 [1]。", [dummy_chunk]) is True
    # Citation index beyond retrieved chunk count is invalid
    assert _has_valid_citations("设定要点如下 [3]。", [dummy_chunk]) is False
    # No retrieved chunks (no_rag) -> never valid
    assert _has_valid_citations("设定要点如下 [1]。", []) is False


def test_benchmark_runner_three_baselines_mock_mode(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)

    # Seed a user project in the live DB to verify benchmark does NOT pollute it
    live_db = LoreDatabase(cfg.db_path)
    live_project = live_db.create_project(name="User Live World", description="Should stay untouched")

    runner = BenchmarkRunner(config=cfg)
    output_dir = tmp_path / "eval_out"
    progress_events: list[tuple[int, int, str]] = []

    report = runner.run(
        output_dir=output_dir,
        top_k=5,
        progress_callback=lambda cur, tot, msg: progress_events.append((cur, tot, msg)),
    )

    # 1. Verify top-level report contract
    assert report["used_mock"] is True
    assert report["total_questions"] == 20
    assert report["methods"] == ["no_rag", "bm25_rag", "hybrid_agent"]
    assert len(report["summaries"]) == 3
    assert isinstance(report["timestamp"], str) and len(report["timestamp"]) > 0

    # Progress callback fired for every (method, question) step
    assert len(progress_events) == 60
    assert progress_events[-1][0] == 60
    assert progress_events[-1][1] == 60

    # 2. Verify live user DB was NOT polluted by benchmark run
    live_projects_after = live_db.list_projects()
    assert [p.id for p in live_projects_after] == [live_project.id]
    assert live_db.list_documents(live_project.id) == []

    # 3. Verify metrics comparison: hybrid_agent >> no_rag
    by_method = {s["method_name"]: s for s in report["summaries"]}
    no_rag = by_method["no_rag"]
    bm25_rag = by_method["bm25_rag"]
    hybrid = by_method["hybrid_agent"]

    assert no_rag["doc_hit_at_k"] == 0.0
    assert no_rag["mrr"] == 0.0
    assert no_rag["citation_rate"] == 0.0

    assert hybrid["doc_hit_at_k"] >= 0.8
    assert hybrid["doc_hit_at_k"] > no_rag["doc_hit_at_k"] + 0.5
    assert hybrid["mrr"] >= 0.8
    assert hybrid["keyword_recall"] > no_rag["keyword_recall"] + 0.3
    assert hybrid["citation_rate"] >= 0.9
    assert hybrid["citation_rate"] > no_rag["citation_rate"] + 0.8
    assert hybrid["anti_ooc_pass_rate"] > no_rag["anti_ooc_pass_rate"]
    assert hybrid["conflict_detection_rate"] >= bm25_rag["conflict_detection_rate"]
    assert hybrid["avg_latency_ms"] >= 0.0
    assert len(hybrid["details"]) == 20

    # BM25 RAG also outperforms no_rag
    assert bm25_rag["doc_hit_at_k"] > no_rag["doc_hit_at_k"]
    assert bm25_rag["keyword_recall"] > no_rag["keyword_recall"]
    assert bm25_rag["citation_rate"] > no_rag["citation_rate"]

    # 4. Verify persisted JSON report and load_latest_report()
    json_path = Path(report["json_path"])
    assert json_path.exists()
    assert json_path.name == "latest_eval_report.json"

    loaded = runner.load_latest_report(output_dir=output_dir)
    assert loaded is not None
    assert loaded["total_questions"] == 20
    assert loaded["methods"] == ["no_rag", "bm25_rag", "hybrid_agent"]
    assert json.loads(json_path.read_text(encoding="utf-8"))["timestamp"] == report["timestamp"]

    # 5. Verify both matplotlib PNG charts exist and are valid PNG images
    metrics_png = Path(report["chart_paths"]["metrics"])
    latency_png = Path(report["chart_paths"]["latency"])
    assert metrics_png.exists() and metrics_png.stat().st_size > 1000
    assert latency_png.exists() and latency_png.stat().st_size > 1000

    with Image.open(metrics_png) as img_m:
        assert img_m.format == "PNG"
        assert img_m.width > 400 and img_m.height > 200
    with Image.open(latency_png) as img_l:
        assert img_l.format == "PNG"
        assert img_l.width > 400 and img_l.height > 200


def test_load_latest_report_returns_none_when_missing(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    runner = BenchmarkRunner(config=cfg)
    assert runner.load_latest_report(output_dir=tmp_path / "nonexistent") is None


def test_run_rejects_unknown_method(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path)
    runner = BenchmarkRunner(config=cfg)
    with pytest.raises(ValueError, match="Unknown evaluation method"):
        runner.run(output_dir=tmp_path / "out", methods=["invalid_method"])
