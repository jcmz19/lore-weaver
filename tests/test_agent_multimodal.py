"""Unit and integration tests for Agent orchestration and Multimodal image generation."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from src.agent.orchestrator import LoreAgentOrchestrator
from src.agent.prompts import (
    MODE_LABELS,
    build_conflict_check_messages,
    build_expand_messages,
    build_polish_messages,
    build_qa_messages,
    build_visual_prompt_messages,
    format_citations_context,
)
from src.agent.tools import OPENAI_TOOL_SCHEMAS, LoreTools
from src.api_client import LoreAPIClient
from src.config import ART_STYLE_PRESETS, AppConfig
from src.models import (
    ChunkRecord,
    DocumentRecord,
    RetrievedChunk,
    VisualPromptSpec,
)
from src.multimodal.image_gen import ImageStudioService
from src.storage.db import LoreDatabase
from src.storage.vector_store import HybridVectorStore


SAMPLE_DOCS: list[dict[str, str]] = [
    {
        "title": "人物设定：林清禾（听钟人）",
        "category": "人物 OC",
        "source_filename": "oc_linqinghe.md",
        "content": (
            "# 林清禾\n\n"
            "## 外貌与服饰\n"
            "银发青年，琥珀色金瞳，常穿深蓝双排扣风衣，随身携带一枚黄铜怀表与刻有齿轮纹章的提灯。\n\n"
            "## 性格与防 OOC 红线\n"
            "林清禾性情冷静克制，严禁在无证据时轻信陌生人，绝不主动伤害无辜平民，且绝不使用禁忌的逆响禁术。"
        ),
    },
    {
        "title": "力量规则：余响共鸣体系",
        "category": "力量规则",
        "source_filename": "power_resonance.md",
        "content": (
            "# 余响共鸣\n\n"
            "## 代价与禁忌\n"
            "单次共鸣上限为 3 阶，连续施法不得超过 15 分钟，否则将触发不可逆的失聪与记忆反噬。\n"
            "严禁任何听钟人在无镇音石的情况下直接聆听深渊钟鸣。"
        ),
    },
    {
        "title": "历史时间线：悬铃群岛编年史",
        "category": "历史时间线",
        "source_filename": "timeline_archipelago.md",
        "content": (
            "# 悬铃群岛编年史\n\n"
            "## 关键纪年\n"
            "余响历 412 年，第一次云海断层爆发，三座浮空外岛坠入雾渊。\n"
            "余响历 485 年，钟塔议会正式颁布《禁响宪章》，确立听钟人巡查制度。"
        ),
    },
]


@pytest.fixture()
def env(tmp_path: Path) -> dict[str, Any]:
    """Create isolated config, SQLite DB, HybridVectorStore, APIClient, Tools, Orchestrator, and ImageStudio."""
    config = AppConfig(
        mock_mode=True,
        api_key="",
        data_dir=tmp_path / "data",
    )
    config.ensure_dirs()

    db = LoreDatabase(config.db_path)
    project = db.get_or_create_default_project()
    api_client = LoreAPIClient(config, retry_base_delay=0.0)
    vector_store = HybridVectorStore(config=config, api_client=api_client, db=db)

    docs: list[DocumentRecord] = []
    for item in SAMPLE_DOCS:
        doc = DocumentRecord(
            project_id=project.id,
            title=item["title"],
            category=item["category"],
            source_filename=item["source_filename"],
            content=item["content"],
        )
        vector_store.index_document(doc)
        persisted = db.get_document(doc.id)
        assert persisted is not None
        docs.append(persisted)

    tools = LoreTools(
        vector_store=vector_store,
        db=db,
        api_client=api_client,
        config=config,
    )
    orchestrator = LoreAgentOrchestrator(
        tools=tools,
        api_client=api_client,
        db=db,
        config=config,
    )
    image_studio = ImageStudioService(
        api_client=api_client,
        db=db,
        vector_store=vector_store,
        config=config,
    )
    return {
        "config": config,
        "db": db,
        "project": project,
        "docs": docs,
        "api_client": api_client,
        "vector_store": vector_store,
        "tools": tools,
        "orchestrator": orchestrator,
        "image_studio": image_studio,
    }


# ----------------------------------------------------------------------
# 1. Prompts & Citation Formatting Tests
# ----------------------------------------------------------------------


def test_mode_labels_and_citation_formatting() -> None:
    expected_keys = {"auto", "qa", "expand", "polish", "conflict_check", "visual_prompt"}
    assert set(MODE_LABELS.keys()) == expected_keys
    assert all(isinstance(v, str) and v.strip() for v in MODE_LABELS.values())

    assert format_citations_context([]) == ""

    c1 = RetrievedChunk(
        chunk=ChunkRecord(
            project_id="p1",
            doc_id="d1",
            doc_title="林清禾档案",
            category="人物 OC",
            section_path="外貌与服饰",
            text="银发青年，琥珀色金瞳。",
        ),
        score=0.92,
        rank=1,
    )
    c2 = RetrievedChunk(
        chunk=ChunkRecord(
            project_id="p1",
            doc_id="d2",
            doc_title="余响规则",
            category="力量规则",
            section_path="代价",
            text="连续施法不得超过 15 分钟。",
        ),
        score=0.81,
        rank=2,
    )
    formatted = format_citations_context([c1, c2])
    assert "[1] 《林清禾档案》[人物 OC | 外貌与服饰]\n银发青年，琥珀色金瞳。" in formatted
    assert "[2] 《余响规则》[力量规则 | 代价]\n连续施法不得超过 15 分钟。" in formatted


def test_prompt_builders_trigger_expected_mock_modes() -> None:
    chunk = RetrievedChunk(
        chunk=ChunkRecord(
            project_id="p1",
            doc_id="d1",
            doc_title="林清禾档案",
            category="人物 OC",
            section_path="红线",
            text="林清禾严禁使用逆响禁术。",
        ),
        rank=1,
    )
    qa_msgs = build_qa_messages("林清禾有什么禁忌？", [chunk])
    expand_msgs = build_expand_messages("钟塔议会危机", [chunk])
    polish_msgs = build_polish_messages("他缓缓推开钟塔大门。", [chunk], instruction="保持克制语气")
    conflict_msgs = build_conflict_check_messages("林清禾使用了逆响禁术。", [chunk])
    visual_msgs = build_visual_prompt_messages("林清禾", [chunk], style_preset="二次元立绘")

    assert LoreAPIClient._detect_mock_mode(qa_msgs[0]["content"], qa_msgs[-1]["content"]) == "qa"
    assert LoreAPIClient._detect_mock_mode(expand_msgs[0]["content"], expand_msgs[-1]["content"]) == "expand"
    assert LoreAPIClient._detect_mock_mode(polish_msgs[0]["content"], polish_msgs[-1]["content"]) == "polish"
    assert (
        LoreAPIClient._detect_mock_mode(conflict_msgs[0]["content"], conflict_msgs[-1]["content"])
        == "conflict_check"
    )
    assert (
        LoreAPIClient._detect_mock_mode(visual_msgs[0]["content"], visual_msgs[-1]["content"])
        == "visual_prompt"
    )

    # Visual prompt system instructions must explicitly list all 6 elements
    visual_sys = visual_msgs[0]["content"]
    for field in (
        "subject_appearance",
        "outfit_props",
        "pose_expression",
        "scene_atmosphere",
        "art_style",
        "quality_modifiers",
    ):
        assert field in visual_sys


def test_openai_tool_schemas_structure() -> None:
    assert len(OPENAI_TOOL_SCHEMAS) == 5
    names = [item["function"]["name"] for item in OPENAI_TOOL_SCHEMAS]
    assert names == [
        "search_lore_qa",
        "expand_lore",
        "polish_or_continue",
        "detect_conflicts",
        "extract_visual_prompt",
    ]
    for schema in OPENAI_TOOL_SCHEMAS:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["description"]
        assert fn["parameters"]["type"] == "object"
        assert fn["parameters"]["required"]


# ----------------------------------------------------------------------
# 2. All 5 LoreTools Capabilities Tests
# ----------------------------------------------------------------------


def test_tool_qa_with_citations_rag_vs_no_rag(env: dict[str, Any]) -> None:
    tools: LoreTools = env["tools"]
    project_id: str = env["project"].id

    rag_res = tools.qa_with_citations(
        project_id=project_id,
        query="余响共鸣单次上限是多少阶？连续施法不能超过多久？",
        use_rag=True,
    )
    assert rag_res.mode == "qa"
    assert rag_res.citations
    assert "[1]" in rag_res.answer
    assert rag_res.latency_ms >= 0.0
    assert rag_res.tool_calls

    no_rag_res = tools.qa_with_citations(
        project_id=project_id,
        query="余响共鸣单次上限是多少阶？",
        use_rag=False,
    )
    assert no_rag_res.mode == "qa"
    assert no_rag_res.citations == []
    assert "[1]" not in no_rag_res.answer
    assert "未检索到" in no_rag_res.answer


def test_tool_expand_lore(env: dict[str, Any]) -> None:
    tools: LoreTools = env["tools"]
    project_id: str = env["project"].id

    res = tools.expand_lore(
        project_id=project_id,
        topic="围绕《禁响宪章》设计一场钟塔议会内部的突发冲突",
    )
    assert res.mode == "expand"
    assert res.citations
    assert "灵感扩写" in res.answer or "[1]" in res.answer
    assert res.tool_calls[0]["function"]["name"] == "expand_lore"


def test_tool_polish_or_continue_injects_mounted_docs(env: dict[str, Any]) -> None:
    tools: LoreTools = env["tools"]
    project_id: str = env["project"].id
    lin_doc: DocumentRecord = env["docs"][0]  # 林清禾 OC doc

    # Draft intentionally omits the character's name to prove mounted_doc_ids injects it!
    res = tools.polish_or_continue(
        project_id=project_id,
        draft="黑雾漫过回廊，陌生人低声诱惑他立刻交出钥匙并启动禁术。",
        instruction="续写一段冷静应对的描写，严守人物底线",
        mounted_doc_ids=[lin_doc.id],
    )
    assert res.mode == "polish"
    assert res.citations
    assert res.citations[0].doc_id == lin_doc.id
    assert res.citations[0].source_method == "mounted"
    assert "OOC" in res.answer
    assert "[1]" in res.answer


def test_tool_detect_conflicts_parses_structured_items(env: dict[str, Any]) -> None:
    tools: LoreTools = env["tools"]
    project_id: str = env["project"].id

    # Contradicts year (412 -> 999) and rule (15分钟 -> 60分钟, 逆响禁术)
    draft = (
        "余响历 999 年第一次云海断层爆发后，林清禾毫无顾忌地连续施法 60 分钟，"
        "并主动动用逆响禁术摧毁了无辜平民的居所。"
    )
    res = tools.detect_conflicts(project_id=project_id, draft=draft, use_rag=True)
    assert res.mode == "conflict_check"
    assert res.citations
    assert res.conflicts
    first = res.conflicts[0]
    assert first["type"]
    assert first["canon_quote"]
    assert first["citation"] is not None
    assert "[1]" in res.answer or "[2]" in res.answer

    no_rag = tools.detect_conflicts(project_id=project_id, draft=draft, use_rag=False)
    assert no_rag.citations == []
    assert no_rag.conflicts == []


def test_tool_extract_visual_prompt_and_malformed_json_fallback(env: dict[str, Any]) -> None:
    tools: LoreTools = env["tools"]
    project_id: str = env["project"].id
    lin_doc: DocumentRecord = env["docs"][0]

    res = tools.extract_visual_prompt(
        project_id=project_id,
        subject_query="林清禾 钟塔下的听钟人",
        style_preset="赛博朋克",
        mounted_doc_ids=[lin_doc.id],
        custom_notes="雨夜霓虹反光",
    )
    assert res.mode == "visual_prompt"
    assert res.visual_prompt is not None
    spec = res.visual_prompt
    assert spec.subject_appearance
    assert spec.outfit_props
    assert spec.pose_expression
    assert spec.scene_atmosphere
    assert "cyberpunk" in spec.art_style.lower()
    assert spec.quality_modifiers
    assert spec.full_prompt
    assert spec.negative_prompt
    # Lore-derived cues from 林清禾's mounted profile
    assert "silver hair" in spec.subject_appearance.lower()
    assert "pocket watch" in spec.outfit_props.lower() or "lantern" in spec.outfit_props.lower()

    # Malformed non-JSON fallback must still produce a complete VisualPromptSpec
    fallback = LoreTools.parse_visual_prompt(
        raw_text="NOT VALID JSON {{{ sorry I could not format it",
        subject_query="神秘钟塔守望者",
        style_preset="水墨古风",
    )
    assert isinstance(fallback, VisualPromptSpec)
    assert fallback.full_prompt
    assert "ink wash" in fallback.art_style.lower()

    # Fenced markdown JSON should parse cleanly
    fenced_payload = (
        "Here is your prompt:\n```json\n"
        + json.dumps(
            {
                "subject_appearance": "silver-haired scholar",
                "outfit_props": "brass astrolabe",
                "pose_expression": "serene gaze",
                "scene_atmosphere": "floating misty cliff",
                "art_style": ART_STYLE_PRESETS["二次元立绘"],
                "quality_modifiers": "masterpiece, best quality",
            }
        )
        + "\n```"
    )
    parsed_fenced = LoreTools.parse_visual_prompt(fenced_payload, "林清禾", "二次元立绘")
    assert parsed_fenced.subject_appearance == "silver-haired scholar"
    assert parsed_fenced.outfit_props == "brass astrolabe"
    assert "brass astrolabe" in parsed_fenced.full_prompt


# ----------------------------------------------------------------------
# 3. Orchestrator: Intent Routing, Run, Streaming & Chat History Tests
# ----------------------------------------------------------------------


def test_orchestrator_route_intent_all_five_modes_and_fallback(env: dict[str, Any]) -> None:
    orchestrator: LoreAgentOrchestrator = env["orchestrator"]

    cases = [
        ("林清禾的瞳色和随身道具是什么？", "qa"),
        ("帮我围绕浮空外岛做一次世界观灵感扩写和剧情脑暴", "expand"),
        ("请帮我防 OOC 润色并续写这段剧情草稿", "polish"),
        ("帮我做一下设定冲突检测，看看这段草稿有没有吃书", "conflict_check"),
        ("请为林清禾提取视觉提示词，我想画一张二次元立绘", "visual_prompt"),
    ]
    for prompt, expected_mode in cases:
        mode, tool_calls = orchestrator.route_intent(prompt)
        assert mode == expected_mode, f"Prompt {prompt!r} routed to {mode}, expected {expected_mode}"
        assert tool_calls and tool_calls[0]["function"]["name"]

    # Simulate chat_with_tools exception to test deterministic keyword fallback
    original_fn = orchestrator.api_client.chat_with_tools

    def _boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("transient router failure")

    orchestrator.api_client.chat_with_tools = _boom  # type: ignore[method-assign]
    try:
        mode, tcs = orchestrator.route_intent("检查草稿有没有吃书冲突")
        assert mode == "conflict_check"
        assert tcs[0]["function"]["name"] == "detect_conflicts"
    finally:
        orchestrator.api_client.chat_with_tools = original_fn  # type: ignore[method-assign]


def test_orchestrator_run_and_history_persistence(env: dict[str, Any]) -> None:
    orchestrator: LoreAgentOrchestrator = env["orchestrator"]
    db: LoreDatabase = env["db"]
    project_id: str = env["project"].id

    res = orchestrator.run(
        project_id=project_id,
        user_message="第一次云海断层发生在余响历哪一年？",
        mode="auto",
        session_id="sess_run",
        save_history=True,
    )
    assert res.mode == "qa"
    assert res.citations
    assert "[1]" in res.answer

    history = db.list_chat_messages(project_id=project_id, session_id="sess_run")
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[0].content == "第一次云海断层发生在余响历哪一年？"
    assert history[1].role == "assistant"
    assert history[1].mode == "qa"
    assert history[1].citations
    assert history[1].tool_calls

    # save_history=False must not add rows
    orchestrator.run(
        project_id=project_id,
        user_message="不保存历史的问题",
        mode="qa",
        session_id="sess_run",
        save_history=False,
    )
    assert len(db.list_chat_messages(project_id=project_id, session_id="sess_run")) == 2


def test_orchestrator_run_stream_qa_and_visual_prompt(env: dict[str, Any]) -> None:
    orchestrator: LoreAgentOrchestrator = env["orchestrator"]
    db: LoreDatabase = env["db"]
    project_id: str = env["project"].id
    lin_doc: DocumentRecord = env["docs"][0]

    # Stream Q&A
    token_iter, meta = orchestrator.run_stream(
        project_id=project_id,
        user_message="林清禾有什么性格红线？",
        mode="auto",
        session_id="sess_stream",
        save_history=True,
    )
    tokens = list(token_iter)
    assert len(tokens) >= 2
    streamed_text = "".join(tokens)
    assert streamed_text == meta["answer"]
    assert meta["mode"] == "qa"
    assert meta["citations"]
    assert meta["tool_calls"]
    assert meta["latency_ms"] >= 0.0

    msgs = db.list_chat_messages(project_id=project_id, session_id="sess_stream")
    assert len(msgs) == 2
    assert msgs[1].content == streamed_text

    # Stream visual_prompt populates meta["visual_prompt"]
    vp_iter, vp_meta = orchestrator.run_stream(
        project_id=project_id,
        user_message="帮我画一张林清禾的概念图",
        mode="auto",
        mounted_doc_ids=[lin_doc.id],
        style_preset="水墨古风",
        session_id="sess_stream_vp",
        save_history=True,
    )
    vp_text = "".join(vp_iter)
    assert vp_text
    assert vp_meta["mode"] == "visual_prompt"
    assert isinstance(vp_meta["visual_prompt"], VisualPromptSpec)
    assert "ink wash" in vp_meta["visual_prompt"].art_style.lower()
    assert len(db.list_chat_messages(project_id=project_id, session_id="sess_stream_vp")) == 2


# ----------------------------------------------------------------------
# 4. Multimodal ImageStudioService Two-Stage Generation & Gallery Tests
# ----------------------------------------------------------------------


def test_image_studio_two_stage_generation_gallery_and_delete(env: dict[str, Any]) -> None:
    studio: ImageStudioService = env["image_studio"]
    config: AppConfig = env["config"]
    project_id: str = env["project"].id
    lin_doc: DocumentRecord = env["docs"][0]

    # Stage 1: Build editable VisualPromptSpec from lore
    spec, citations = studio.build_prompt_spec(
        project_id=project_id,
        subject_name="林清禾",
        style_preset="二次元立绘",
        mounted_doc_ids=[lin_doc.id],
        custom_notes="手持微光提灯站在钟塔边缘",
    )
    assert isinstance(spec, VisualPromptSpec)
    assert citations
    assert "anime" in spec.art_style.lower()
    assert spec.full_prompt

    # User edits one field before Stage 2
    edited_spec = spec.model_copy(
        update={
            "pose_expression": "dramatic low-angle stance, calm golden eyes",
            "full_prompt": "",
        }
    )
    edited_spec = VisualPromptSpec.model_validate(edited_spec.model_dump())
    assert "dramatic low-angle stance" in edited_spec.full_prompt

    # Stage 2: Generate PNG, save to disk, and persist in SQLite
    asset = studio.generate_and_save(
        project_id=project_id,
        entity_name="林清禾·听钟人",
        prompt_spec=edited_spec,
        style_preset="二次元立绘",
        image_size="1024x1024",
    )
    assert asset.project_id == project_id
    assert asset.entity_name == "林清禾·听钟人"
    assert asset.style_preset == "二次元立绘"
    assert asset.used_mock is True
    assert asset.prompt_spec is not None

    img_path = Path(asset.image_path)
    assert img_path.exists()
    assert img_path.parent == config.images_dir

    # Verify the saved file is a valid PNG image
    raw_bytes = img_path.read_bytes()
    with Image.open(io.BytesIO(raw_bytes)) as im:
        assert im.format == "PNG"
        assert im.size[0] >= 256 and im.size[1] >= 256

    # Gallery listing
    gallery = studio.list_gallery(project_id=project_id)
    assert len(gallery) == 1
    assert gallery[0].id == asset.id

    # Deletion removes both DB record and local PNG file
    studio.delete_asset(asset.id)
    assert studio.list_gallery(project_id=project_id) == []
    assert not img_path.exists()
