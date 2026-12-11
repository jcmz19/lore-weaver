"""Unit tests for Phase 1 foundation: config, models, and LoreAPIClient."""

from __future__ import annotations

import base64
import importlib
import io
import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from PIL import Image

from src.api_client import LoreAPIClient
from src.config import ART_STYLE_PRESETS, LORE_CATEGORIES, AppConfig
from src.models import (
    AgentResult,
    ChatMessageRecord,
    ChunkRecord,
    DocumentRecord,
    EvalMethodSummary,
    EvalQuestion,
    ImageAssetRecord,
    ProjectRecord,
    RetrievedChunk,
    VisualPromptSpec,
)


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------------------
# Environment / Dependency Imports
# ---------------------------------------------------------------------------


def test_required_dependencies_importable() -> None:
    modules = [
        "streamlit",
        "chromadb",
        "rank_bm25",
        "jieba",
        "docx",
        "openai",
        "httpx",
        "dotenv",
        "pydantic",
        "PIL",
        "matplotlib",
        "pandas",
        "pytest",
    ]
    for mod in modules:
        assert importlib.import_module(mod) is not None


# ---------------------------------------------------------------------------
# Config Tests
# ---------------------------------------------------------------------------


def test_constants_and_defaults() -> None:
    assert LORE_CATEGORIES == ["人物 OC", "势力阵营", "地理环境", "力量规则", "历史时间线"]
    for preset in ("二次元立绘", "奇幻概念原画", "赛博朋克", "水墨古风", "写实电影光影"):
        assert preset in ART_STYLE_PRESETS
        assert len(ART_STYLE_PRESETS[preset]) > 20

    cfg = AppConfig()
    assert cfg.chunk_size == 500
    assert cfg.chunk_overlap == 80
    assert cfg.top_k == 5
    assert cfg.rrf_k == 60
    assert cfg.request_timeout == 60.0
    assert cfg.max_retries == 2
    assert cfg.effective_mock_mode is True


def test_config_from_env_and_overrides(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "API_BASE_URL=https://example.invalid/v1",
                "API_KEY=sk-live-secret",
                "CHAT_MODEL=custom-chat",
                "EMBEDDING_MODEL=custom-embed",
                "IMAGE_MODEL=custom-image",
                "MOCK_MODE=false",
                "TOP_K=8",
                "MAX_RETRIES=3",
            ]
        ),
        encoding="utf-8",
    )

    cfg = AppConfig.from_env(env_path=env_file)
    assert cfg.api_base_url == "https://example.invalid/v1"
    assert cfg.api_key == "sk-live-secret"
    assert cfg.chat_model == "custom-chat"
    assert cfg.embedding_model == "custom-embed"
    assert cfg.image_model == "custom-image"
    assert cfg.mock_mode is False
    assert cfg.effective_mock_mode is False
    assert cfg.top_k == 8
    assert cfg.max_retries == 3

    # Empty API key forces effective_mock_mode even when mock_mode=False
    no_key_cfg = cfg.with_overrides(api_key="   ", mock_mode=False)
    assert no_key_cfg.effective_mock_mode is True

    # Overriding data_dir re-derives dependent runtime paths and creates them
    custom_data = tmp_path / "custom_data"
    overridden = cfg.with_overrides(data_dir=custom_data, top_k=3)
    assert overridden.top_k == 3
    assert overridden.data_dir == custom_data
    assert overridden.db_path == custom_data / "loreweaver.db"
    assert overridden.chroma_dir == custom_data / "chroma"
    assert overridden.images_dir == custom_data / "generated_images"
    assert overridden.eval_output_dir == custom_data / "eval_results"

    overridden.ensure_dirs()
    assert overridden.chroma_dir.is_dir()
    assert overridden.images_dir.is_dir()
    assert overridden.eval_output_dir.is_dir()


# ---------------------------------------------------------------------------
# Pydantic Models Tests
# ---------------------------------------------------------------------------


def test_shared_models_roundtrip() -> None:
    project = ProjectRecord(name="云穹纪元", description="浮空群岛世界观")
    doc = DocumentRecord(project_id=project.id, title="林清禾", category="人物 OC", content="银发青衫")
    chunk = ChunkRecord(
        project_id=project.id,
        doc_id=doc.id,
        doc_title=doc.title,
        category=doc.category,
        section_path="林清禾 > 外貌特征",
        chunk_index=0,
        text="林清禾是银发金瞳的星律观测者。",
    )
    retrieved = RetrievedChunk(chunk=chunk, score=0.92, vector_score=0.88, bm25_score=5.4, rank=1)
    assert retrieved.doc_title == "林清禾"
    assert retrieved.section_path == "林清禾 > 外貌特征"

    spec = VisualPromptSpec(
        subject_appearance="silver hair, amber eyes",
        outfit_props="dark long coat, antique brass pocket watch",
        pose_expression="calm determined gaze",
        scene_atmosphere="floating islands above clouds at dusk",
        art_style=ART_STYLE_PRESETS["奇幻概念原画"],
    )
    assert "silver hair" in spec.full_prompt
    assert "antique brass pocket watch" in spec.full_prompt

    asset = ImageAssetRecord(
        project_id=project.id,
        entity_name="林清禾",
        style_preset="奇幻概念原画",
        prompt=spec.full_prompt,
        prompt_spec=spec,
        image_path="data/generated_images/test.png",
        used_mock=True,
    )
    msg = ChatMessageRecord(project_id=project.id, role="assistant", content="回答内容")
    agent_res = AgentResult(
        mode="visual",
        answer="已生成概念图",
        citations=[retrieved],
        visual_prompt=spec,
        image_asset=asset,
        used_mock=True,
    )
    eval_q = EvalQuestion(
        id="Q01",
        task_type="qa",
        category="力量规则",
        question="星律共鸣的禁忌是什么？",
        expected_keywords=["反噬", "三阶"],
        reference_docs=["05_magic_system_resonance.md"],
    )
    summary = EvalMethodSummary(method_name="hybrid_rrf", total_questions=20, doc_hit_at_k=0.95)

    assert msg.role == "assistant"
    assert agent_res.image_asset is not None
    assert eval_q.id == "Q01"
    assert summary.doc_hit_at_k == 0.95


# ---------------------------------------------------------------------------
# Mock Embedding, Chat, Streaming, Tool-calling, and Image Tests
# ---------------------------------------------------------------------------


def test_mock_embed_deterministic_and_semantic() -> None:
    client = LoreAPIClient(AppConfig(mock_mode=True))
    assert client.embed([]) == []

    texts = [
        "林清禾精通星律共鸣，佩戴黄铜怀表，严禁在无锚点时超频共鸣。",
        "星律共鸣的超频规则与黄铜怀表锚点限制是什么？",
        "深海机械鲸鱼在南极冰盖下迁徙觅食。",
    ]
    vecs_a = client.embed(texts)
    vecs_b = client.embed(texts)

    assert len(vecs_a) == 3
    assert vecs_a == vecs_b
    for v in vecs_a:
        assert len(v) == 256
        assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-5)

    sim_related = _cosine(vecs_a[0], vecs_a[1])
    sim_unrelated = _cosine(vecs_a[0], vecs_a[2])
    assert sim_related > sim_unrelated


def test_mock_chat_no_rag_vs_rag_and_modes() -> None:
    client = LoreAPIClient(AppConfig(mock_mode=True))

    # 1) No-RAG baseline: should not leak custom facts
    no_rag = client.chat(
        [
            {"role": "system", "content": "你是一个世界观问答助手。"},
            {"role": "user", "content": "林清禾的星律反噬上限是多少次？"},
        ]
    )
    assert isinstance(no_rag, str)
    assert "未检索到" in no_rag or "无法确认" in no_rag
    assert "[1]" not in no_rag

    # 2) RAG Q&A with context blocks
    context_block = (
        "[1] 《力量规则》 章节: 共鸣禁忌\n"
        "星律共鸣每日严禁超过3次超频施法，否则将触发不可逆的记忆晶化反噬。\n"
        "[2] 《林清禾》 章节: OOC红线\n"
        "林清禾绝不主动伤害无辜平民，且绝不在没有黄铜怀表校时的情况下启动三阶共鸣。"
    )
    rag_qa = client.chat(
        [
            {"role": "system", "content": "请严格依据检索上下文回答，并使用 [1]、[2] 标注引用。"},
            {"role": "user", "content": f"参考设定：\n{context_block}\n\n问题：林清禾启动三阶共鸣和超频施法有什么禁忌？"},
        ]
    )
    assert isinstance(rag_qa, str)
    assert "[1]" in rag_qa or "[2]" in rag_qa
    assert "3次" in rag_qa or "黄铜怀表" in rag_qa

    # 3) Conflict / Retcon detection mode
    conflict_reply = client.chat(
        [
            {"role": "system", "content": "你是防吃书设定冲突检测专家（conflict_check）。"},
            {
                "role": "user",
                "content": (
                    f"参考设定：\n{context_block}\n\n"
                    "草稿：林清禾当天连续进行了5次超频施法，并且为了迅速脱身故意攻击了无辜平民。"
                ),
            },
        ]
    )
    assert isinstance(conflict_reply, str)
    assert "冲突" in conflict_reply
    assert "[1]" in conflict_reply or "[2]" in conflict_reply

    # 4) Anti-OOC continuation / polishing mode
    polish_reply = client.chat(
        [
            {"role": "system", "content": "请进行防 OOC 续写与润色。"},
            {"role": "user", "content": f"参考设定：\n{context_block}\n\n请续写林清禾面对失控共鸣时的选择。"},
        ]
    )
    assert isinstance(polish_reply, str)
    assert "防 OOC" in polish_reply
    assert "[1]" in polish_reply or "[2]" in polish_reply

    # 5) Inspiration expansion mode
    expand_reply = client.chat(
        [
            {"role": "system", "content": "请基于设定进行灵感扩写。"},
            {"role": "user", "content": f"参考设定：\n{context_block}\n\n请扩展一段新支线剧情。"},
        ]
    )
    assert isinstance(expand_reply, str)
    assert "灵感扩写" in expand_reply
    assert "[1]" in expand_reply or "[2]" in expand_reply

    # 6) Visual prompt extraction JSON mode
    visual_json_raw = client.chat(
        [
            {"role": "system", "content": "请提取六要素 VisualPromptSpec 并仅输出 JSON。"},
            {
                "role": "user",
                "content": (
                    "[1] 《林清禾》 林清禾留着银发与金瞳，身穿深色长风衣，腰间挂着黄铜怀表，立于浮空云海钟塔前。\n"
                    "画风预设：奇幻概念原画"
                ),
            },
        ]
    )
    assert isinstance(visual_json_raw, str)
    parsed = json.loads(visual_json_raw)
    spec = VisualPromptSpec.model_validate(parsed)
    assert "silver hair" in spec.subject_appearance
    assert "pocket watch" in spec.outfit_props
    assert "floating archipelago" in spec.scene_atmosphere
    assert len(spec.full_prompt) > 40


def test_mock_chat_stream_and_tool_calling() -> None:
    client = LoreAPIClient(AppConfig(mock_mode=True))
    messages = [
        {"role": "system", "content": "世界观问答助手"},
        {"role": "user", "content": "[1] 浮空群岛的核心都城名为天枢港。\n请问核心都城叫什么名字？"},
    ]
    chunks = list(client.chat_stream(messages))
    assert len(chunks) >= 2
    assert "天枢港" in "".join(chunks)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_lore",
                "description": "检索世界观设定",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_conflicts",
                "description": "检测草稿设定冲突",
                "parameters": {
                    "type": "object",
                    "properties": {"draft": {"type": "string"}},
                    "required": ["draft"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "generate_concept_image",
                "description": "生成角色或场景概念图",
                "parameters": {
                    "type": "object",
                    "properties": {"entity_name": {"type": "string"}, "style_preset": {"type": "string"}},
                    "required": ["entity_name"],
                },
            },
        },
    ]

    # Image generation intent triggers generate_concept_image
    img_res = client.chat(
        [{"role": "user", "content": "帮我用赛博朋克画风画一张林清禾的立绘概念图"}],
        tools=tools,
    )
    assert isinstance(img_res, dict)
    assert img_res["finish_reason"] == "tool_calls"
    assert img_res["tool_calls"][0]["function"]["name"] == "generate_concept_image"
    img_args = json.loads(img_res["tool_calls"][0]["function"]["arguments"])
    assert img_args["style_preset"] == "赛博朋克"

    # Conflict check intent triggers check_conflicts
    chk_res = client.chat(
        [{"role": "user", "content": "请帮我检测这段草稿有没有吃书冲突"}],
        tools=tools,
    )
    assert isinstance(chk_res, dict)
    assert chk_res["tool_calls"][0]["function"]["name"] == "check_conflicts"

    # After tool output is supplied, returns synthesized text without looping tool calls
    final_res = client.chat(
        [
            {"role": "user", "content": "天枢港在哪个地区？"},
            {"role": "tool", "content": "[1] 天枢港位于云穹浮空群岛中央主岛。"},
        ],
        tools=tools,
    )
    assert isinstance(final_res, dict)
    assert final_res["tool_calls"] == []
    assert "天枢港" in final_res["content"]


def test_mock_generate_image_png_bytes() -> None:
    client = LoreAPIClient(AppConfig(mock_mode=True))
    png_bytes = client.generate_image(
        prompt="silver hair girl in dark coat, cyberpunk neon city, 赛博朋克立绘",
        negative_prompt="blurry, watermark",
        image_size="1024x1024",
    )
    assert isinstance(png_bytes, bytes)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(io.BytesIO(png_bytes)) as im:
        assert im.size == (768, 768)
        assert im.format == "PNG"


# ---------------------------------------------------------------------------
# Retry & Real-Mode Image Parsing Tests
# ---------------------------------------------------------------------------


def test_retry_succeeds_on_transient_error_and_fails_fast_on_non_retryable() -> None:
    cfg = AppConfig(mock_mode=False, api_key="sk-test", max_retries=2)
    client = LoreAPIClient(cfg, retry_base_delay=0.0)

    attempts = {"count": 0}

    def flaky_call() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise httpx.TimeoutException("temporary timeout")
        return "ok"

    assert client._with_retry(flaky_call) == "ok"
    assert attempts["count"] == 3

    # Non-retryable ValueError should fail immediately on first attempt
    bad_attempts = {"count": 0}

    def bad_call() -> str:
        bad_attempts["count"] += 1
        raise ValueError("invalid payload")

    with pytest.raises(ValueError, match="invalid payload"):
        client._with_retry(bad_call)
    assert bad_attempts["count"] == 1


def test_real_mode_generate_image_supports_b64_and_url_with_retry() -> None:
    cfg = AppConfig(mock_mode=False, api_key="sk-test", max_retries=2)
    client = LoreAPIClient(cfg, retry_base_delay=0.0)

    # Create tiny valid PNG bytes for mocked payloads
    sample_buf = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(sample_buf, format="PNG")
    raw_png = sample_buf.getvalue()
    b64_png = base64.b64encode(raw_png).decode("ascii")

    # 1) b64_json payload after one transient 503 failure
    mock_http = MagicMock(spec=httpx.Client)
    fail_resp = httpx.Response(503, request=httpx.Request("POST", "https://api.siliconflow.cn/v1/images/generations"))
    ok_b64_resp = MagicMock()
    ok_b64_resp.raise_for_status.return_value = None
    ok_b64_resp.json.return_value = {"data": [{"b64_json": b64_png}]}

    call_state = {"n": 0}

    def post_side_effect(*args, **kwargs):
        call_state["n"] += 1
        if call_state["n"] == 1:
            raise httpx.HTTPStatusError("service unavailable", request=fail_resp.request, response=fail_resp)
        return ok_b64_resp

    mock_http.post.side_effect = post_side_effect
    client._http_client = mock_http

    out_b64 = client.generate_image("fantasy castle")
    assert out_b64 == raw_png
    assert call_state["n"] == 2

    # 2) url payload download
    ok_url_resp = MagicMock()
    ok_url_resp.raise_for_status.return_value = None
    ok_url_resp.json.return_value = {"images": [{"url": "https://cdn.example.invalid/art.png"}]}

    download_resp = MagicMock()
    download_resp.raise_for_status.return_value = None
    download_resp.content = raw_png

    mock_http.post.side_effect = None
    mock_http.post.return_value = ok_url_resp
    mock_http.get.return_value = download_resp

    out_url = client.generate_image("floating island")
    assert out_url == raw_png
    mock_http.get.assert_called_once_with("https://cdn.example.invalid/art.png")
