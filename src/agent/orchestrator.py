"""Agent orchestration, intent routing, streaming, and chat history persistence."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from src.agent.prompts import build_router_messages
from src.agent.tools import OPENAI_TOOL_SCHEMAS, LoreTools
from src.config import AppConfig
from src.models import AgentResult, ChatMessageRecord, RetrievedChunk

if TYPE_CHECKING:
    from src.api_client import LoreAPIClient
    from src.storage.db import LoreDatabase

_VALID_MODES: tuple[str, ...] = (
    "qa",
    "expand",
    "polish",
    "conflict_check",
    "visual_prompt",
)

_TOOL_NAME_TO_MODE: dict[str, str] = {
    "search_lore_qa": "qa",
    "qa_with_citations": "qa",
    "search_lore": "qa",
    "expand_lore": "expand",
    "polish_or_continue": "polish",
    "detect_conflicts": "conflict_check",
    "extract_visual_prompt": "visual_prompt",
}

_MODE_TO_TOOL_NAME: dict[str, str] = {
    "qa": "search_lore_qa",
    "expand": "expand_lore",
    "polish": "polish_or_continue",
    "conflict_check": "detect_conflicts",
    "visual_prompt": "extract_visual_prompt",
}

_VISUAL_KEYWORDS = (
    "画", "生图", "立绘", "概念图", "原画", "插画", "绘图", "视觉提示词",
    "生图提示词", "绘图提示词", "提取视觉", "人物图", "场景图",
    "draw", "image", "portrait", "concept art", "visual prompt",
)
_CONFLICT_KEYWORDS = (
    "冲突", "吃书", "矛盾", "校验", "检查草稿", "设定核验", "一致性",
    "违背设定", "有没有问题", "合不合理", "retcon", "conflict", "contradict",
)
_POLISH_KEYWORDS = (
    "润色", "续写", "改写", "重写", "防ooc", "防 ooc", "anti-ooc", "anti_ooc",
    "优化文笔", "扩充这段", "接着写", "polish", "continue", "rewrite",
)
_EXPAND_KEYWORDS = (
    "扩写", "灵感", "脑暴", "头脑风暴", "剧情钩子", "构思", "世界观扩展",
    "大纲", "支线", "设计一个", "设想", "expand", "brainstorm", "inspiration",
)


def _serialize_citations(citations: list[RetrievedChunk]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for idx, item in enumerate(citations, start=1):
        serialized.append(
            {
                "index": idx,
                "chunk_id": item.chunk_id,
                "doc_id": item.doc_id,
                "doc_title": item.doc_title,
                "category": item.category,
                "section_path": item.section_path,
                "score": round(float(item.score), 4),
                "source_method": item.source_method,
                "snippet": item.text[:200],
            }
        )
    return serialized


class LoreAgentOrchestrator:
    """Routes user intent across the 5 LoreWeaver tools and manages persistence & streaming."""

    def __init__(
        self,
        tools: LoreTools,
        api_client: LoreAPIClient,
        db: LoreDatabase,
        config: AppConfig,
    ) -> None:
        self.tools = tools
        self.api_client = api_client
        self.db = db
        self.config = config

    @staticmethod
    def _keyword_route(user_message: str) -> str:
        low = (user_message or "").lower()
        if any(kw in low for kw in _VISUAL_KEYWORDS):
            return "visual_prompt"
        if any(kw in low for kw in _CONFLICT_KEYWORDS):
            return "conflict_check"
        if any(kw in low for kw in _POLISH_KEYWORDS):
            return "polish"
        if any(kw in low for kw in _EXPAND_KEYWORDS):
            return "expand"
        return "qa"

    @staticmethod
    def _build_fallback_tool_call(mode: str, user_message: str) -> dict[str, Any]:
        tool_name = _MODE_TO_TOOL_NAME.get(mode, "search_lore_qa")
        digest = hashlib.md5(user_message.encode("utf-8")).hexdigest()[:8]
        arg_key = {
            "qa": "query",
            "expand": "topic",
            "polish": "draft",
            "conflict_check": "draft",
            "visual_prompt": "subject_query",
        }.get(mode, "query")
        return {
            "id": f"call_route_{digest}",
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps({arg_key: user_message.strip()}, ensure_ascii=False),
            },
        }

    def route_intent(self, user_message: str) -> tuple[str, list[dict[str, Any]]]:
        """Classify user intent via OpenAI Function Calling with deterministic keyword fallback."""
        router_messages = build_router_messages(user_message)
        tool_calls: list[dict[str, Any]] = []
        used_mock = self.api_client.is_mock

        try:
            resp = self.api_client.chat_with_tools(
                messages=router_messages,
                tools=OPENAI_TOOL_SCHEMAS,
                temperature=0.0,
                max_tokens=256,
                tool_choice="auto",
            )
            tool_calls = list(resp.get("tool_calls") or [])
            used_mock = bool(resp.get("used_mock", used_mock))
        except Exception:
            tool_calls = []

        if tool_calls:
            first_fn = tool_calls[0].get("function", {})
            fn_name = str(first_fn.get("name", "")).strip()
            mapped_mode = _TOOL_NAME_TO_MODE.get(fn_name)
            if mapped_mode in _VALID_MODES:
                # Disambiguate mock client's shared polish/expand bucket deterministically
                if used_mock and mapped_mode in {"expand", "polish"}:
                    refined = self._keyword_route(user_message)
                    if refined in {"expand", "polish"} and refined != mapped_mode:
                        mapped_mode = refined
                        tool_calls = [self._build_fallback_tool_call(mapped_mode, user_message)]
                return mapped_mode, tool_calls

        fallback_mode = self._keyword_route(user_message)
        return fallback_mode, [self._build_fallback_tool_call(fallback_mode, user_message)]

    def _persist_turn(
        self,
        project_id: str,
        session_id: str,
        mode: str,
        user_message: str,
        assistant_content: str,
        citations: list[RetrievedChunk],
        tool_calls: list[dict[str, Any]],
    ) -> None:
        self.db.add_chat_message(
            ChatMessageRecord(
                project_id=project_id,
                session_id=session_id,
                role="user",
                mode=mode,
                content=user_message,
            )
        )
        self.db.add_chat_message(
            ChatMessageRecord(
                project_id=project_id,
                session_id=session_id,
                role="assistant",
                mode=mode,
                content=assistant_content,
                citations=_serialize_citations(citations),
                tool_calls=tool_calls,
            )
        )

    def run(
        self,
        project_id: str,
        user_message: str,
        mode: str = "auto",
        categories: list[str] | None = None,
        mounted_doc_ids: list[str] | None = None,
        style_preset: str = "奇幻概念原画",
        session_id: str = "default",
        save_history: bool = True,
        retrieval_method: str = "hybrid",
        use_rag: bool = True,
    ) -> AgentResult:
        """Execute a full creative agent turn and optionally persist chat history."""
        routed_tool_calls: list[dict[str, Any]] = []
        if mode == "auto" or mode not in _VALID_MODES:
            resolved_mode, routed_tool_calls = self.route_intent(user_message)
        else:
            resolved_mode = mode

        if resolved_mode == "qa":
            result = self.tools.qa_with_citations(
                project_id=project_id,
                query=user_message,
                categories=categories,
                retrieval_method=retrieval_method,
                use_rag=use_rag,
            )
        elif resolved_mode == "expand":
            result = self.tools.expand_lore(
                project_id=project_id,
                topic=user_message,
                categories=categories,
            )
        elif resolved_mode == "polish":
            result = self.tools.polish_or_continue(
                project_id=project_id,
                draft=user_message,
                mounted_doc_ids=mounted_doc_ids,
                categories=categories,
            )
        elif resolved_mode == "conflict_check":
            result = self.tools.detect_conflicts(
                project_id=project_id,
                draft=user_message,
                categories=categories,
                retrieval_method=retrieval_method,
                use_rag=use_rag,
            )
        else:
            result = self.tools.extract_visual_prompt(
                project_id=project_id,
                subject_query=user_message,
                style_preset=style_preset,
                mounted_doc_ids=mounted_doc_ids,
            )

        if routed_tool_calls:
            existing_names = {
                tc.get("function", {}).get("name") for tc in result.tool_calls
            }
            extra = [
                tc
                for tc in routed_tool_calls
                if tc.get("function", {}).get("name") not in existing_names
            ]
            if extra:
                result.tool_calls = extra + result.tool_calls
            elif not result.tool_calls:
                result.tool_calls = routed_tool_calls

        if save_history:
            self._persist_turn(
                project_id=project_id,
                session_id=session_id,
                mode=resolved_mode,
                user_message=user_message,
                assistant_content=result.answer,
                citations=result.citations,
                tool_calls=result.tool_calls,
            )

        return result

    def run_stream(
        self,
        project_id: str,
        user_message: str,
        mode: str = "auto",
        categories: list[str] | None = None,
        mounted_doc_ids: list[str] | None = None,
        style_preset: str = "奇幻概念原画",
        session_id: str = "default",
        save_history: bool = True,
    ) -> tuple[Iterator[str], dict[str, Any]]:
        """Stream assistant tokens while populating a shared `meta` dictionary."""
        t0 = time.perf_counter()

        routed_tool_calls: list[dict[str, Any]] = []
        if mode == "auto" or mode not in _VALID_MODES:
            resolved_mode, routed_tool_calls = self.route_intent(user_message)
        else:
            resolved_mode = mode

        messages, citations, exec_tool_call = self.tools.prepare_execution(
            mode=resolved_mode,
            project_id=project_id,
            user_message=user_message,
            categories=categories,
            mounted_doc_ids=mounted_doc_ids,
            style_preset=style_preset,
        )

        tool_calls = routed_tool_calls if routed_tool_calls else [exec_tool_call]
        temperature_map = {
            "qa": 0.2,
            "expand": 0.6,
            "polish": 0.5,
            "conflict_check": 0.1,
            "visual_prompt": 0.3,
        }
        temperature = temperature_map.get(resolved_mode, 0.3)

        meta: dict[str, Any] = {
            "mode": resolved_mode,
            "citations": citations,
            "tool_calls": tool_calls,
            "conflicts": [],
            "visual_prompt": None,
            "latency_ms": 0.0,
            "answer": "",
            "used_mock": self.api_client.is_mock,
        }

        def _token_generator() -> Iterator[str]:
            collected: list[str] = []
            try:
                for token in self.api_client.chat_stream(
                    messages=messages,
                    temperature=temperature,
                ):
                    collected.append(token)
                    yield token
            finally:
                raw_answer = "".join(collected)
                meta["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                if resolved_mode == "conflict_check":
                    meta["conflicts"] = self.tools.parse_conflicts(raw_answer, citations)
                    meta["answer"] = raw_answer
                elif resolved_mode == "visual_prompt":
                    spec = self.tools.parse_visual_prompt(
                        raw_text=raw_answer,
                        subject_query=user_message,
                        style_preset=style_preset,
                    )
                    meta["visual_prompt"] = spec
                    meta["answer"] = raw_answer
                else:
                    meta["answer"] = raw_answer

                if save_history:
                    self._persist_turn(
                        project_id=project_id,
                        session_id=session_id,
                        mode=resolved_mode,
                        user_message=user_message,
                        assistant_content=meta["answer"],
                        citations=citations,
                        tool_calls=tool_calls,
                    )

        return _token_generator(), meta
