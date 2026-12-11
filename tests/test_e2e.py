"""End-to-end integration tests for LoreWeaver backend, UI modules, and benchmark pipeline."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from PIL import Image

from src.config import ART_STYLE_PRESETS, AppConfig
from src.models import DocumentRecord
from src.rag.parser import parse_uploaded_bytes
from ui.common import LoreServices, build_services, format_timestamp
from ui.eval_page import _build_kpi_dataframe


def _make_isolated_config(tmp_path: Path) -> AppConfig:
    base = AppConfig.from_env()
    return base.with_overrides(
        data_dir=tmp_path / "data",
        mock_mode=True,
        api_key="",
        top_k=5,
    )


def test_full_e2e_pipeline_mock(tmp_path: Path) -> None:
    """Verify full project -> KB -> hybrid RAG -> 5 Agent modes -> stream -> image -> eval flow."""
    config = _make_isolated_config(tmp_path)
    services = build_services(config)

    try:
        assert isinstance(services, LoreServices)
        assert services.api_client.is_mock is True

        # 1. Create world project
        project = services.db.create_project(
            name="悬铃群岛 E2E 测试世界",
            description="端到端集成测试项目",
        )
        assert services.db.get_project(project.id) is not None

        # 2. Import sample_world/ (6 documents) and verify idempotency
        imported = services.vector_store.import_sample_world(project.id)
        assert len(imported) == 6
        imported_again = services.vector_store.import_sample_world(project.id)
        assert len(imported_again) == 6

        docs = services.db.list_documents(project.id)
        chunks = services.db.list_chunks(project.id)
        assert len(docs) == 6
        assert len(chunks) >= 12

        # Also test upload parse + index + delete lifecycle
        parsed_title, parsed_text = parse_uploaded_bytes(
            "extra_lore.md",
            "# 测试遗迹\n\n## 规则\n此遗迹位于钟鸣港北侧，严禁携带晶核入内。".encode("utf-8"),
        )
        assert parsed_title == "测试遗迹"
        extra_doc = DocumentRecord(
            project_id=project.id,
            title=parsed_title,
            category="地理环境",
            source_filename="extra_lore.md",
            content=parsed_text,
        )
        extra_chunks = services.vector_store.index_document(extra_doc)
        assert len(extra_chunks) >= 1
        assert len(services.db.list_documents(project.id)) == 7
        services.vector_store.delete_document(project.id, extra_doc.id)
        assert len(services.db.list_documents(project.id)) == 6

        # 3. Hybrid, BM25, and Vector retrieval
        for method in ("hybrid", "bm25", "vector"):
            hits = services.vector_store.search(
                project_id=project.id,
                query="林清禾的青雀音叉频率与左耳失聪原因",
                method=method,
                top_k=5,
            )
            assert len(hits) >= 1, f"Expected hits for retrieval method '{method}'"
            assert hits[0].doc_title
            assert hits[0].rank == 1

        lin_doc = next(d for d in docs if "林清禾" in d.title)

        # 4. Run all 5 Agent modes
        qa_res = services.orchestrator.run(
            project_id=project.id,
            user_message="林清禾的青雀音叉频率与过频副作用是什么？",
            mode="qa",
        )
        assert qa_res.mode == "qa"
        assert qa_res.answer.strip()
        assert len(qa_res.citations) >= 1
        assert "[1]" in qa_res.answer

        expand_res = services.orchestrator.run(
            project_id=project.id,
            user_message="设计一位隶属断弦兄弟会的新角色",
            mode="expand",
        )
        assert expand_res.mode == "expand"
        assert expand_res.answer.strip()
        assert len(expand_res.citations) >= 1

        polish_res = services.orchestrator.run(
            project_id=project.id,
            user_message="以林清禾视角续写她与沈岚在白弦露台偶遇的场景",
            mode="polish",
            mounted_doc_ids=[lin_doc.id],
        )
        assert polish_res.mode == "polish"
        assert polish_res.answer.strip()
        assert any(c.doc_id == lin_doc.id for c in polish_res.citations)

        conflict_res = services.orchestrator.run(
            project_id=project.id,
            user_message=(
                "检测冲突：发条历410年，林清禾在静默裂谷中同时激发双枚晶核，"
                "用音律共鸣术复活了导师周衡。"
            ),
            mode="conflict_check",
        )
        assert conflict_res.mode == "conflict_check"
        assert conflict_res.answer.strip()
        assert len(conflict_res.conflicts) >= 1
        assert len(conflict_res.citations) >= 1

        visual_res = services.orchestrator.run(
            project_id=project.id,
            user_message="提取林清禾的二次元立绘视觉提示词",
            mode="visual_prompt",
            style_preset="二次元立绘",
            mounted_doc_ids=[lin_doc.id],
        )
        assert visual_res.mode == "visual_prompt"
        assert visual_res.visual_prompt is not None
        assert visual_res.visual_prompt.subject_appearance
        assert visual_res.visual_prompt.full_prompt

        # 5. Streaming execution
        stream_iter, meta = services.orchestrator.run_stream(
            project_id=project.id,
            user_message="沈岚常年佩戴白手套的原因是什么？",
            mode="auto",
            save_history=True,
        )
        streamed_text = "".join(stream_iter)
        assert streamed_text.strip()
        assert meta["answer"] == streamed_text
        assert len(meta["citations"]) >= 1
        assert meta["latency_ms"] >= 0.0

        # 6. Two-stage concept image generation & PNG verification
        style_preset = next(iter(ART_STYLE_PRESETS.keys()))
        spec, spec_citations = services.image_studio.build_prompt_spec(
            project_id=project.id,
            subject_name="林清禾",
            style_preset=style_preset,
            mounted_doc_ids=[lin_doc.id],
            custom_notes="手持青雀音叉，黄昏逆光",
        )
        assert spec.subject_appearance
        assert spec.outfit_props
        assert spec.full_prompt
        assert len(spec_citations) >= 1

        asset = services.image_studio.generate_and_save(
            project_id=project.id,
            entity_name="林清禾概念立绘",
            prompt_spec=spec,
            style_preset=style_preset,
            image_size="1024x1024",
        )
        img_path = Path(asset.image_path)
        assert img_path.exists()
        with Image.open(img_path) as img:
            assert img.format == "PNG"
            assert img.width > 0 and img.height > 0

        gallery = services.image_studio.list_gallery(project.id)
        assert len(gallery) == 1
        assert gallery[0].id == asset.id

        # 7. Automated 3-baseline benchmark
        eval_out_dir = tmp_path / "eval_results"
        report = services.benchmark_runner.run(output_dir=eval_out_dir, top_k=5)
        assert report["total_questions"] == 20
        assert report["used_mock"] is True
        assert Path(report["json_path"]).exists()
        assert Path(report["chart_paths"]["metrics"]).exists()
        assert Path(report["chart_paths"]["latency"]).exists()

        summary_by_method = {s["method_name"]: s for s in report["summaries"]}
        assert set(summary_by_method.keys()) == {"no_rag", "bm25_rag", "hybrid_agent"}
        assert summary_by_method["hybrid_agent"]["doc_hit_at_k"] > summary_by_method["no_rag"]["doc_hit_at_k"]
        assert summary_by_method["hybrid_agent"]["keyword_recall"] > summary_by_method["no_rag"]["keyword_recall"]
        assert summary_by_method["hybrid_agent"]["citation_rate"] > summary_by_method["no_rag"]["citation_rate"]

        # Verify report reloads cleanly & formats to KPI DataFrame
        reloaded = services.benchmark_runner.load_latest_report(output_dir=eval_out_dir)
        assert reloaded is not None
        assert reloaded["total_questions"] == 20
        kpi_df = _build_kpi_dataframe(reloaded["summaries"])
        assert len(kpi_df) == 3

        # 8. Verify SQLite persistence across all tables
        chat_history = services.db.list_chat_messages(project.id, limit=100)
        # 5 orchestrator.run calls + 1 run_stream call = 6 turns * 2 messages = 12 messages
        assert len(chat_history) == 12
        persisted_assets = services.db.list_image_assets(project.id)
        assert len(persisted_assets) == 1
        assert json.loads(Path(report["json_path"]).read_text(encoding="utf-8"))["total_questions"] == 20
    finally:
        services.close()


def test_ui_modules_import_cleanly() -> None:
    """Verify app.py and all ui/*.py modules import without syntax or import errors."""
    expected_exports = {
        "app": ["main"],
        "ui.common": [
            "LoreServices",
            "NAV_PAGES",
            "build_services",
            "render_sidebar",
            "render_citations_expander",
            "inject_custom_css",
        ],
        "ui.kb_page": ["render_kb_page"],
        "ui.chat_page": ["render_chat_page"],
        "ui.studio_page": ["render_studio_page"],
        "ui.eval_page": ["render_eval_page"],
    }

    for module_name, symbols in expected_exports.items():
        mod = importlib.import_module(module_name)
        for symbol in symbols:
            assert hasattr(mod, symbol), f"Module '{module_name}' missing symbol '{symbol}'"

    assert format_timestamp("2026-01-01T00:00:00+00:00") != "-"
    assert format_timestamp("") == "-"


def test_streamlit_all_four_pages_render(monkeypatch, tmp_path: Path) -> None:
    """Smoke-test rendering all 4 Streamlit views via AppTest without exceptions."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "st_data"))
    monkeypatch.setenv("MOCK_MODE", "true")
    monkeypatch.setenv("API_KEY", "")

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception, f"KB page raised exception: {at.exception}"

    # Verify KB sub-view radio persists across button reruns (e.g. Retrieval Sandbox)
    kb_radio = at.radio(key="kb_active_subview")
    kb_radio.set_value("🔍 混合检索与原文溯源测试").run()
    assert not at.exception, f"KB sandbox subview raised exception: {at.exception}"
    at.text_input(key="kb_sandbox_query_input").set_value("青雀音叉")
    at.button(key="kb_sandbox_run_btn").click().run()
    assert not at.exception, f"KB sandbox search raised exception: {at.exception}"
    assert at.radio(key="kb_active_subview").value == "🔍 混合检索与原文溯源测试"

    options = list(at.sidebar.radio[0].options)
    assert len(options) == 4
    for idx in range(1, len(options)):
        at.sidebar.radio[0].set_value(options[idx]).run()
        assert not at.exception, f"Page {idx} ({options[idx]}) raised exception: {at.exception}"

    # Verify Eval sub-view radio switches cleanly
    at.radio(key="eval_active_subview").set_value("🗂️ 会话与资产历史").run()
    assert not at.exception, f"Eval history subview raised exception: {at.exception}"
    assert at.radio(key="eval_active_subview").value == "🗂️ 会话与资产历史"

