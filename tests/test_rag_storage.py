"""Unit and integration tests for RAG parser, chunker, SQLite DB, and HybridVectorStore."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import pytest
from docx import Document as DocxDocument

from src.api_client import LoreAPIClient
from src.config import AppConfig
from src.models import (
    ChatMessageRecord,
    DocumentRecord,
    ImageAssetRecord,
    VisualPromptSpec,
)
from src.rag.chunker import chunk_document
from src.rag.parser import parse_file, parse_uploaded_bytes
from src.storage.db import LoreDatabase
from src.storage.vector_store import HybridVectorStore


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _make_docx_bytes() -> bytes:
    """Create an in-memory .docx file containing headings, paragraphs, and a table."""
    doc = DocxDocument()
    doc.add_heading("苍铜岛档案", level=1)
    doc.add_paragraph("苍铜岛是悬铃群岛的核心工坊岛屿，下城区遍布蒸汽管网与拾音钟表铺。")
    doc.add_heading("关键参数表", level=2)
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "设施名称"
    table.cell(0, 1).text = "核心指标"
    table.cell(1, 0).text = "苍穹大摆钟"
    table.cell(1, 1).text = "高度 318 米"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture()
def isolated_env(tmp_path: Path):
    """Build an isolated AppConfig, LoreDatabase, Mock LoreAPIClient, and HybridVectorStore."""
    config = AppConfig(
        mock_mode=True,
        api_key="",
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "test_lore.db",
        chroma_dir=tmp_path / "data" / "chroma",
        images_dir=tmp_path / "data" / "images",
        eval_output_dir=tmp_path / "data" / "eval",
    )
    config.ensure_dirs()
    db = LoreDatabase(config.db_path)
    api_client = LoreAPIClient(config)
    store = HybridVectorStore(config=config, api_client=api_client, db=db)
    return config, db, api_client, store


# ---------------------------------------------------------------------------
# 1. Parser Tests
# ---------------------------------------------------------------------------


class TestParser:
    def test_parse_markdown_extracts_h1_title(self) -> None:
        md = "# 林清禾设定集\n\n## 基础档案\n林清禾持有青雀音叉（528 Hz）。\n"
        title, text = parse_uploaded_bytes("lin_qinghe.md", md.encode("utf-8"))
        assert title == "林清禾设定集"
        assert "青雀音叉（528 Hz）" in text

    def test_parse_markdown_without_h1_falls_back_to_stem(self) -> None:
        md = "## 仅有二级标题\n一段正文内容。"
        title, text = parse_uploaded_bytes("world_notes.md", md.encode("utf-8"))
        assert title == "world_notes"
        assert "一段正文内容" in text

    def test_parse_txt_utf8_and_gbk_fallback(self) -> None:
        raw_text = "悬铃群岛位于白雾深渊之上，每29天爆发一次回音潮。"
        title_utf8, parsed_utf8 = parse_uploaded_bytes("echo_tide.txt", raw_text.encode("utf-8"))
        assert title_utf8 == "echo_tide"
        assert parsed_utf8 == raw_text

        title_gbk, parsed_gbk = parse_uploaded_bytes("echo_tide_gbk.txt", raw_text.encode("gb18030"))
        assert title_gbk == "echo_tide_gbk"
        assert parsed_gbk == raw_text

    def test_parse_docx_paragraphs_and_tables(self) -> None:
        docx_bytes = _make_docx_bytes()
        title, text = parse_uploaded_bytes("copper_island.docx", docx_bytes)
        assert title == "copper_island"
        assert "# 苍铜岛档案" in text
        assert "拾音钟表铺" in text
        assert "苍穹大摆钟 | 高度 318 米" in text

    def test_parse_file_from_disk(self, tmp_path: Path) -> None:
        sample_md = tmp_path / "demo.md"
        sample_md.write_text("# 演示标题\n\n这是磁盘读取测试。", encoding="utf-8")
        title, text = parse_file(sample_md)
        assert title == "演示标题"
        assert "磁盘读取测试" in text

        docx_path = tmp_path / "sheet.docx"
        docx_path.write_bytes(_make_docx_bytes())
        d_title, d_text = parse_file(docx_path)
        assert d_title == "sheet"
        assert "苍穹大摆钟 | 高度 318 米" in d_text

    def test_parse_unsupported_extension_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported file extension"):
            parse_uploaded_bytes("archive.pdf", b"%PDF-1.4")

    def test_parse_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            parse_file(tmp_path / "does_not_exist.md")


# ---------------------------------------------------------------------------
# 2. Chunker Tests
# ---------------------------------------------------------------------------


class TestChunker:
    def test_heading_hierarchy_and_deterministic_ids(self) -> None:
        md = (
            "# 林清禾\n\n"
            "## 外貌与服饰\n"
            "鸦青色齐肩中长发，身着深靛蓝工装短外套。\n\n"
            "## 性格特征\n"
            "外冷内韧，极度信奉实物证据。\n\n"
            "### 绝对禁忌\n"
            "绝不饮酒，绝不抛弃青雀音叉与停走怀表。\n"
        )
        doc = DocumentRecord(
            id="doc_lin",
            project_id="proj_1",
            title="林清禾",
            category="人物 OC",
            source_filename="lin.md",
            content=md,
        )

        chunks_first = chunk_document(doc, chunk_size=500, chunk_overlap=80)
        chunks_second = chunk_document(doc, chunk_size=500, chunk_overlap=80)

        assert len(chunks_first) == 3
        assert [c.id for c in chunks_first] == ["doc_lin_c0000", "doc_lin_c0001", "doc_lin_c0002"]
        assert [c.id for c in chunks_first] == [c.id for c in chunks_second]
        assert [c.section_path for c in chunks_first] == [
            "林清禾 > 外貌与服饰",
            "林清禾 > 性格特征",
            "林清禾 > 性格特征 > 绝对禁忌",
        ]
        assert all(c.doc_id == "doc_lin" and c.category == "人物 OC" for c in chunks_first)

    def test_sliding_window_overlap_and_sentence_boundary(self) -> None:
        sentences = [
            f"第{i}条规则说明了悬铃群岛谐振晶石在高频共鸣时的安全边界与损耗记录。"
            for i in range(1, 20)
        ]
        long_md = "# 力量规则\n\n## 安全红线\n" + "".join(sentences)
        doc = DocumentRecord(
            id="doc_magic",
            project_id="proj_1",
            title="力量规则",
            category="力量规则",
            content=long_md,
        )

        chunks = chunk_document(doc, chunk_size=140, chunk_overlap=35)
        assert len(chunks) >= 4
        assert all(c.section_path == "力量规则 > 安全红线" for c in chunks)
        assert all(len(c.text) <= 140 for c in chunks)

        # Verify sentence boundaries are preferred (non-final chunks end with '。')
        for chunk in chunks[:-1]:
            assert chunk.text.endswith("。")

        # Verify consecutive chunks share overlap text
        for prev, curr in zip(chunks, chunks[1:]):
            overlap_probe = prev.text[-15:]
            assert overlap_probe in curr.text

    def test_empty_document_returns_no_chunks(self) -> None:
        doc = DocumentRecord(id="empty", project_id="p1", title="空文档", content="   \n\n  ")
        assert chunk_document(doc) == []


# ---------------------------------------------------------------------------
# 3. SQLite Database Tests
# ---------------------------------------------------------------------------


class TestLoreDatabase:
    def test_wal_mode_and_project_crud(self, tmp_path: Path) -> None:
        db_path = tmp_path / "nested" / "lore.db"
        db = LoreDatabase(db_path)
        assert db_path.exists()

        # Verify WAL mode is active
        conn = sqlite3.connect(str(db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            conn.close()

        default_1 = db.get_or_create_default_project()
        default_2 = db.get_or_create_default_project()
        assert default_1.id == default_2.id
        assert default_1.name == "悬铃群岛：余响纪年"

        extra = db.create_project("第二世界观", "测试项目")
        projects = db.list_projects()
        assert len(projects) == 2
        assert db.get_project(extra.id) is not None

        db.delete_project(extra.id)
        assert db.get_project(extra.id) is None
        assert len(db.list_projects()) == 1

    def test_documents_chunks_chat_and_images_crud(self, tmp_path: Path) -> None:
        db = LoreDatabase(tmp_path / "crud.db")
        project = db.create_project("测试世界")

        doc1 = DocumentRecord(
            id="d1",
            project_id=project.id,
            title="林清禾",
            category="人物 OC",
            source_filename="01.md",
            content="# 林清禾\n\n## 档案\n左耳失聪。",
        )
        doc2 = DocumentRecord(
            id="d2",
            project_id=project.id,
            title="发条公会",
            category="势力阵营",
            source_filename="02.md",
            content="# 发条公会\n\n## 戒律\n严禁外售高纯晶核。",
        )
        db.upsert_document(doc1)
        db.upsert_document(doc2)

        assert len(db.list_documents(project.id)) == 2
        assert len(db.list_documents(project.id, category="人物 OC")) == 1
        assert db.get_document("d1") is not None
        fetched = db.get_documents_by_ids(["d2", "d1", "missing"])
        assert [d.id for d in fetched] == ["d2", "d1"]

        chunks = chunk_document(doc1)
        db.replace_document_chunks(doc1.id, chunks)
        assert len(db.list_chunks(project.id, doc_id=doc1.id)) == len(chunks)
        assert len(db.list_chunks(project.id, category="人物 OC")) == len(chunks)
        assert db.get_document(doc1.id).chunk_count == len(chunks)

        # Chat messages CRUD
        m1 = db.add_chat_message(
            ChatMessageRecord(project_id=project.id, session_id="s1", role="user", content="你好")
        )
        m2 = db.add_chat_message(
            ChatMessageRecord(
                project_id=project.id,
                session_id="s1",
                role="assistant",
                mode="qa",
                content="这是回答 [1]",
                citations=[{"doc_title": "林清禾", "rank": 1}],
                tool_calls=[{"name": "search_lore"}],
            )
        )
        db.add_chat_message(
            ChatMessageRecord(project_id=project.id, session_id="s2", role="user", content="另一会话")
        )
        msgs = db.list_chat_messages(project.id, session_id="s1", limit=10)
        assert [m.id for m in msgs] == [m1.id, m2.id]
        assert msgs[1].citations[0]["doc_title"] == "林清禾"
        assert msgs[1].tool_calls[0]["name"] == "search_lore"

        db.clear_chat_messages(project.id, session_id="s1")
        assert db.list_chat_messages(project.id, session_id="s1") == []
        assert len(db.list_chat_messages(project.id, session_id="s2")) == 1

        # Image assets CRUD
        spec = VisualPromptSpec(
            subject_appearance="young woman with teal-black hair and amber eyes",
            outfit_props="deep indigo clockwork jacket, bronze tuning fork",
            pose_expression="calm focused gaze",
            scene_atmosphere="misty steampunk clockshop",
            art_style="high fantasy concept art",
        )
        asset = db.add_image_asset(
            ImageAssetRecord(
                project_id=project.id,
                entity_name="林清禾",
                style_preset="奇幻概念原画",
                prompt=spec.full_prompt,
                negative_prompt=spec.negative_prompt,
                prompt_spec=spec,
                image_path="data/generated_images/lin.png",
                model_name="FLUX.1-schnell",
                used_mock=True,
            )
        )
        gallery = db.list_image_assets(project.id)
        assert len(gallery) == 1
        assert gallery[0].id == asset.id
        assert gallery[0].prompt_spec is not None
        assert gallery[0].prompt_spec.subject_appearance == spec.subject_appearance

        db.delete_image_asset(asset.id)
        assert db.list_image_assets(project.id) == []

        # Cascade delete document removes its chunks
        db.delete_document(doc1.id)
        assert db.get_document(doc1.id) is None
        assert db.list_chunks(project.id, doc_id=doc1.id) == []


# ---------------------------------------------------------------------------
# 4. HybridVectorStore Integration Tests
# ---------------------------------------------------------------------------


class TestHybridVectorStore:
    def test_empty_store_queries_return_empty_cleanly(self, isolated_env) -> None:
        _, db, _, store = isolated_env
        project = db.create_project("空项目")

        assert store.search_vector(project.id, "林清禾", top_k=5) == []
        assert store.search_bm25(project.id, "林清禾", top_k=5) == []
        assert store.search_hybrid(project.id, "林清禾", top_k=5) == []
        assert store.search(project.id, "林清禾", method="hybrid", top_k=5) == []

    def test_import_sample_world_is_idempotent_and_retrievable(self, isolated_env) -> None:
        _, db, _, store = isolated_env
        project = db.get_or_create_default_project()

        docs_first = store.import_sample_world(project.id)
        assert len(docs_first) == 6
        assert all(d.char_count > 100 and d.chunk_count >= 1 for d in docs_first)

        categories = {d.category for d in docs_first}
        assert categories == {"人物 OC", "势力阵营", "地理环境", "力量规则", "历史时间线"}

        # Idempotent re-import produces exact same 6 docs and no duplicate vector chunks
        docs_second = store.import_sample_world(project.id)
        assert [d.id for d in docs_second] == [d.id for d in docs_first]
        assert len(db.list_documents(project.id)) == 6

        chunks_in_db = db.list_chunks(project.id)
        assert store._collection.count() == len(chunks_in_db)

        # Vector, BM25, and Hybrid RRF search all find 林清禾 / 青雀音叉
        query = "林清禾的青雀音叉频率是多少？她有什么OOC红线？"
        vec_res = store.search(project.id, query, method="vector", top_k=5)
        bm25_res = store.search(project.id, query, method="bm25", top_k=5)
        hybrid_res = store.search(project.id, query, method="hybrid", top_k=5)

        assert len(vec_res) == 5
        assert len(bm25_res) == 5
        assert len(hybrid_res) == 5

        assert [r.rank for r in hybrid_res] == [1, 2, 3, 4, 5]
        assert all(r.source_method == "hybrid" for r in hybrid_res)
        assert "林清禾" in hybrid_res[0].doc_title
        assert any("528 Hz" in r.text or "青雀音叉" in r.text for r in hybrid_res[:3])
        assert any("林清禾" in r.doc_title for r in vec_res[:2])
        assert any("林清禾" in r.doc_title for r in bm25_res[:2])

        # Verify RRF scoring is monotonically non-increasing
        scores = [r.score for r in hybrid_res]
        assert scores == sorted(scores, reverse=True)

    def test_category_and_doc_id_filtering(self, isolated_env) -> None:
        _, db, _, store = isolated_env
        project = db.get_or_create_default_project()
        docs = store.import_sample_world(project.id)

        # Filter by category
        geo_results = store.search_hybrid(
            project.id,
            "苍穹大摆钟高度和静默裂谷禁令",
            top_k=5,
            categories=["地理环境"],
        )
        assert len(geo_results) >= 1
        assert all(r.category == "地理环境" for r in geo_results)
        assert any("318" in r.text or "静默裂谷" in r.text for r in geo_results)

        # Filter by specific doc_id (also exercises n_results > matching count safely)
        history_doc = next(d for d in docs if d.category == "历史时间线")
        doc_filtered = store.search_hybrid(
            project.id,
            "发条历 398 年 裂谷沉坠事件",
            top_k=50,
            doc_ids=[history_doc.id],
        )
        assert len(doc_filtered) >= 1
        assert all(r.doc_id == history_doc.id for r in doc_filtered)

        # Non-matching category returns empty cleanly
        empty_cat = store.search_hybrid(
            project.id,
            "林清禾",
            top_k=5,
            categories=["不存在的分类"],
        )
        assert empty_cat == []

    def test_reindex_and_delete_document_cleans_all_layers(self, isolated_env) -> None:
        _, db, _, store = isolated_env
        project = db.create_project("热更新测试")

        doc = DocumentRecord(
            id="doc_custom",
            project_id=project.id,
            title="星辉怀表",
            category="力量规则",
            content="# 星辉怀表\n\n## 旧设定\n旧版本独有词：赤铜齿轮。\n\n## 补充\n附加段落内容。",
        )
        chunks_v1 = store.index_document(doc)
        assert len(chunks_v1) == 2
        assert store._collection.count() == 2

        hit_old = store.search_bm25(project.id, "赤铜齿轮", top_k=3)
        assert len(hit_old) == 1

        # Re-index shorter updated document (1 chunk instead of 2) -> old vector IDs removed
        doc_updated = doc.model_copy(
            update={"content": "# 星辉怀表\n\n## 新设定\n新版本独有词：秘银共振核。"}
        )
        chunks_v2 = store.index_document(doc_updated)
        assert len(chunks_v2) == 1
        assert store._collection.count() == 1
        assert len(db.list_chunks(project.id, doc_id=doc.id)) == 1

        assert store.search_bm25(project.id, "赤铜齿轮", top_k=3) == []
        hit_new = store.search_hybrid(project.id, "秘银共振核", top_k=3)
        assert len(hit_new) == 1
        assert "秘银共振核" in hit_new[0].text

        # Delete document removes from ChromaDB, SQLite, and BM25 cache
        store.delete_document(project.id, doc.id)
        assert db.get_document(doc.id) is None
        assert db.list_chunks(project.id) == []
        assert store._collection.count() == 0
        assert store.search_hybrid(project.id, "秘银共振核", top_k=3) == []

    def test_invalid_search_method_raises(self, isolated_env) -> None:
        _, db, _, store = isolated_env
        project = db.create_project("错误方法测试")
        with pytest.raises(ValueError, match="Unsupported retrieval method"):
            store.search(project.id, "test", method="unknown_algo")
