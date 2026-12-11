"""OpenAI Function Calling tool schemas and 5 core LoreWeaver Agent tools."""

from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING, Any

from src.agent.prompts import (
    build_conflict_check_messages,
    build_expand_messages,
    build_polish_messages,
    build_qa_messages,
    build_visual_prompt_messages,
)
from src.config import ART_STYLE_PRESETS, LORE_CATEGORIES, AppConfig
from src.models import AgentResult, ChunkRecord, DocumentRecord, RetrievedChunk, VisualPromptSpec

if TYPE_CHECKING:
    from src.api_client import LoreAPIClient
    from src.storage.db import LoreDatabase
    from src.storage.vector_store import HybridVectorStore


OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_lore_qa",
            "description": "检索自定义世界观知识库并回答设定相关问题，所有结论均附带 [1]、[2] 原文溯源引用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "用户的设定检索问题或需要核实的关键词。",
                    },
                    "categories": {
                        "type": "array",
                        "items": {"type": "string", "enum": LORE_CATEGORIES},
                        "description": "可选的设定分类过滤列表。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "检索返回的设定片段数量。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "expand_lore",
            "description": "基于既有世界观设定进行灵感扩写、剧情钩子设计与分支脑暴，确保延展创意不违背既有规则。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "需要扩写或脑暴的剧情主题、势力事件或场景概念。",
                    },
                    "categories": {
                        "type": "array",
                        "items": {"type": "string", "enum": LORE_CATEGORIES},
                        "description": "可选的设定分类过滤列表。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "检索参考片段数量。",
                    },
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "polish_or_continue",
            "description": "结合已挂载人物档案与世界观设定，对草稿进行防 OOC（不走形）的文笔润色或剧情续写。",
            "parameters": {
                "type": "object",
                "properties": {
                    "draft": {
                        "type": "string",
                        "description": "待润色或待续写的草稿片段。",
                    },
                    "instruction": {
                        "type": "string",
                        "description": "可选的风格、语气或续写方向要求。",
                    },
                    "categories": {
                        "type": "array",
                        "items": {"type": "string", "enum": LORE_CATEGORIES},
                        "description": "可选的设定分类过滤列表。",
                    },
                },
                "required": ["draft"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_conflicts",
            "description": "对用户草稿执行防吃书与设定冲突检测，排查时间线、数值、力量规则禁忌及人物 OOC 矛盾。",
            "parameters": {
                "type": "object",
                "properties": {
                    "draft": {
                        "type": "string",
                        "description": "需要校验是否吃书或违背设定的草稿正文。",
                    },
                    "categories": {
                        "type": "array",
                        "items": {"type": "string", "enum": LORE_CATEGORIES},
                        "description": "可选的设定分类过滤列表。",
                    },
                },
                "required": ["draft"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_visual_prompt",
            "description": "根据世界观设定提取角色或场景的六要素结构化英文绘图提示词（VisualPromptSpec），用于概念图生成。",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject_query": {
                        "type": "string",
                        "description": "需要绘制的角色名称、组织意象或场景描述。",
                    },
                    "style_preset": {
                        "type": "string",
                        "enum": list(ART_STYLE_PRESETS.keys()),
                        "description": "目标画风预设名称。",
                    },
                    "custom_notes": {
                        "type": "string",
                        "description": "额外的构图、表情或光影补充要求。",
                    },
                },
                "required": ["subject_query"],
            },
        },
    },
]


class LoreTools:
    """Encapsulates the 5 RAG-backed creative tools for the LoreWeaver Agent."""

    def __init__(
        self,
        vector_store: HybridVectorStore,
        db: LoreDatabase,
        api_client: LoreAPIClient,
        config: AppConfig,
    ) -> None:
        self.vector_store = vector_store
        self.db = db
        self.api_client = api_client
        self.config = config

    # ------------------------------------------------------------------
    # Retrieval & Mounted Document Injection Helpers
    # ------------------------------------------------------------------

    def _retrieve(
        self,
        project_id: str,
        query: str,
        categories: list[str] | None = None,
        top_k: int | None = None,
        retrieval_method: str = "hybrid",
        use_rag: bool = True,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if not use_rag or not query.strip():
            return []
        k = top_k if top_k is not None else self.config.top_k
        return self.vector_store.search(
            project_id=project_id,
            query=query,
            method=retrieval_method,
            top_k=k,
            categories=categories,
            doc_ids=doc_ids,
        )

    def _load_mounted_chunks(
        self,
        mounted_doc_ids: list[str] | None,
        max_chars_per_doc: int = 2400,
    ) -> list[RetrievedChunk]:
        if not mounted_doc_ids:
            return []
        docs: list[DocumentRecord] = self.db.get_documents_by_ids(mounted_doc_ids)
        if not docs:
            return []

        doc_by_id = {d.id: d for d in docs}
        ordered_docs = [doc_by_id[doc_id] for doc_id in mounted_doc_ids if doc_id in doc_by_id]
        # Append any returned docs not matched by exact order (defensive)
        seen_ids = {d.id for d in ordered_docs}
        for d in docs:
            if d.id not in seen_ids:
                ordered_docs.append(d)

        mounted_chunks: list[RetrievedChunk] = []
        for idx, doc in enumerate(ordered_docs, start=1):
            body = (doc.content or "").strip()
            if not body:
                continue
            excerpt = body[:max_chars_per_doc]
            if len(body) > max_chars_per_doc:
                excerpt = excerpt.rstrip() + "…"
            chunk = ChunkRecord(
                id=f"mounted_{doc.id}",
                project_id=doc.project_id,
                doc_id=doc.id,
                doc_title=doc.title,
                category=doc.category,
                section_path="已挂载设定档案",
                chunk_index=0,
                text=excerpt,
                metadata={"mounted": True, "source_filename": doc.source_filename},
            )
            mounted_chunks.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=1.0,
                    rank=idx,
                    source_method="mounted",
                )
            )
        return mounted_chunks

    @staticmethod
    def _merge_mounted_and_retrieved(
        mounted: list[RetrievedChunk],
        retrieved: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        merged: list[RetrievedChunk] = []
        mounted_texts_by_doc: dict[str, str] = {}
        seen_chunk_ids: set[str] = set()

        for item in mounted:
            merged.append(item.model_copy(update={"rank": len(merged) + 1}))
            mounted_texts_by_doc[item.doc_id] = item.text
            seen_chunk_ids.add(item.chunk_id)

        for item in retrieved:
            if item.chunk_id in seen_chunk_ids:
                continue
            mounted_text = mounted_texts_by_doc.get(item.doc_id)
            if mounted_text and item.text.strip() in mounted_text:
                continue
            seen_chunk_ids.add(item.chunk_id)
            merged.append(item.model_copy(update={"rank": len(merged) + 1}))

        return merged

    @staticmethod
    def _make_tool_call_record(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": f"tool_{name}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        }

    # ------------------------------------------------------------------
    # Structured Output Parsers
    # ------------------------------------------------------------------

    @staticmethod
    def parse_conflicts(
        answer: str,
        citations: list[RetrievedChunk] | None = None,
    ) -> list[dict[str, Any]]:
        """Parse structured conflict items from markdown or JSON conflict reports."""
        text = (answer or "").strip()
        if not text:
            return []

        citation_map: dict[int, RetrievedChunk] = {
            idx: chunk for idx, chunk in enumerate(citations or [], start=1)
        }

        # 1. Check if LLM emitted a JSON payload directly
        json_match = re.search(r"```json\s*(\[[\s\S]+?\])\s*```", text, re.IGNORECASE)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                if isinstance(parsed, list):
                    normalized: list[dict[str, Any]] = []
                    for item in parsed:
                        if isinstance(item, dict):
                            normalized.append(item)
                    if normalized:
                        return normalized
            except json.JSONDecodeError:
                pass

        # If explicitly reports no conflicts or no context and has no numbered list, return empty
        no_conflict_cues = ("未发现显著设定冲突", "未发现设定冲突", "未提供可对照的世界观设定上下文")
        numbered_blocks = list(
            re.finditer(r"(?m)^\s*(\d+)\.\s+(.+?)(?=(?:\n\s*\d+\.\s+)|\Z)", text, re.DOTALL)
        )
        if not numbered_blocks:
            return []
        if any(cue in text for cue in no_conflict_cues) and not any(
            marker in text for marker in ("草稿表述", "设定原文", "冲突")
        ):
            return []

        conflicts: list[dict[str, Any]] = []
        for match in numbered_blocks:
            block = match.group(2).strip()
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            first_line = lines[0] if lines else block

            # Extract conflict type from **[type]**, [type], or **type**
            type_match = (
                re.search(r"\*\*\[([^\]]+)\]\*\*", first_line)
                or re.search(r"\[([^\d\]]+[^\]]*)\]", first_line)
                or re.search(r"\*\*([^*]+)\*\*", first_line)
            )
            conflict_type = type_match.group(1).strip() if type_match else "设定冲突"

            draft_match = re.search(
                r"(?:草稿表述|草稿原文|草稿内容|问题表述)\s*(?:\*\*)?\s*[:：]\s*(.+)",
                block,
            )
            canon_match = re.search(
                r"(?:设定原文|设定依据|原文设定|参考设定)\s*(?:\*\*)?\s*[:：]\s*(.+)",
                block,
            )
            reason_match = re.search(
                r"(?:冲突说明与修改建议|冲突说明|修改建议|冲突原因|原因与建议)\s*(?:\*\*)?\s*[:：]\s*(.+)",
                block,
            )

            # Skip blocks that look like non-conflict verification notes when no conflict fields exist
            if not (draft_match or canon_match or reason_match) and any(
                cue in text for cue in no_conflict_cues
            ):
                continue

            ref_nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", block)})
            doc_titles = [
                citation_map[n].doc_title
                for n in ref_nums
                if n in citation_map and citation_map[n].doc_title
            ]

            draft_quote = draft_match.group(1).strip() if draft_match else ""
            canon_quote = canon_match.group(1).strip() if canon_match else ""
            reason = reason_match.group(1).strip() if reason_match else first_line

            conflicts.append(
                {
                    "type": conflict_type,
                    "draft_quote": draft_quote,
                    "canon_quote": canon_quote,
                    "reason": reason,
                    "citation": ref_nums[0] if ref_nums else None,
                    "citations": ref_nums,
                    "doc_titles": doc_titles,
                    "raw": block,
                }
            )
        return conflicts

    @staticmethod
    def parse_visual_prompt(
        raw_text: str,
        subject_query: str,
        style_preset: str = "奇幻概念原画",
    ) -> VisualPromptSpec:
        """Robustly parse LLM JSON output into VisualPromptSpec with safe fallback."""
        resolved_preset = style_preset if style_preset in ART_STYLE_PRESETS else "奇幻概念原画"
        default_style_desc = ART_STYLE_PRESETS[resolved_preset]
        text = (raw_text or "").strip()

        def _extract_json_dict(payload: str) -> dict[str, Any] | None:
            if not payload:
                return None
            # 1. Direct JSON parse
            try:
                obj = json.loads(payload)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

            # 2. Markdown fenced block
            fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", payload, re.IGNORECASE)
            if fenced:
                try:
                    obj = json.loads(fenced.group(1))
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass

            # 3. Outermost JSON object substring
            start = payload.find("{")
            end = payload.rfind("}")
            if start != -1 and end > start:
                try:
                    obj = json.loads(payload[start : end + 1])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
            return None

        def _as_str(val: Any) -> str:
            if val is None:
                return ""
            if isinstance(val, list):
                return ", ".join(str(x).strip() for x in val if str(x).strip())
            return str(val).strip()

        data = _extract_json_dict(text)
        if data is not None:
            subject_appearance = _as_str(data.get("subject_appearance"))
            outfit_props = _as_str(data.get("outfit_props"))
            pose_expression = _as_str(data.get("pose_expression"))
            scene_atmosphere = _as_str(data.get("scene_atmosphere"))
            art_style = _as_str(data.get("art_style")) or default_style_desc
            quality_modifiers = (
                _as_str(data.get("quality_modifiers"))
                or "masterpiece, best quality, ultra-detailed, sharp focus, 8k"
            )
            full_prompt = _as_str(data.get("full_prompt"))
            negative_prompt = _as_str(data.get("negative_prompt"))

            kwargs: dict[str, Any] = {
                "subject_appearance": subject_appearance or f"concept subject: {subject_query.strip()}",
                "outfit_props": outfit_props or "intricate lore-accurate attire and iconic props",
                "pose_expression": pose_expression or "expressive three-quarter composition, focused gaze",
                "scene_atmosphere": scene_atmosphere or "atmospheric environmental lighting, rich depth",
                "art_style": art_style,
                "quality_modifiers": quality_modifiers,
                "full_prompt": full_prompt,
            }
            if negative_prompt:
                kwargs["negative_prompt"] = negative_prompt
            return VisualPromptSpec(**kwargs)

        # Safe fallback when model output is malformed / non-JSON
        compact_hint = re.sub(r"\s+", " ", text)[:180].strip()
        return VisualPromptSpec(
            subject_appearance=(
                f"original character/scene concept based on {subject_query.strip()}"
                + (f" ({compact_hint})" if compact_hint else "")
            ),
            outfit_props="detailed lore-consistent attire, symbolic accessories and props",
            pose_expression="composed cinematic stance, expressive gaze",
            scene_atmosphere="dramatic atmospheric lighting, richly textured world backdrop",
            art_style=default_style_desc,
            quality_modifiers="masterpiece, best quality, ultra-detailed, sharp focus, 8k",
        )

    @staticmethod
    def format_visual_prompt_markdown(
        spec: VisualPromptSpec,
        style_preset: str,
        citations: list[RetrievedChunk],
    ) -> str:
        """Format a VisualPromptSpec into a clean markdown summary for chat display."""
        ref_str = "、".join(f"[{i}]" for i in range(1, len(citations) + 1)) if citations else "无"
        return (
            f"### 视觉提示词提取结果（画风：{style_preset}）\n\n"
            f"- **主体外观 (`subject_appearance`)**：{spec.subject_appearance}\n"
            f"- **服饰与道具 (`outfit_props`)**：{spec.outfit_props}\n"
            f"- **姿态与神情 (`pose_expression`)**：{spec.pose_expression}\n"
            f"- **场景与氛围 (`scene_atmosphere`)**：{spec.scene_atmosphere}\n"
            f"- **画风描述 (`art_style`)**：{spec.art_style}\n"
            f"- **画质修饰 (`quality_modifiers`)**：{spec.quality_modifiers}\n\n"
            f"**完整正向提示词 (`full_prompt`)**\n```text\n{spec.full_prompt}\n```\n\n"
            f"**负向提示词 (`negative_prompt`)**\n```text\n{spec.negative_prompt}\n```\n\n"
            f"> 设定参考来源：{ref_str}"
        )

    # ------------------------------------------------------------------
    # Context & Message Preparation (shared with streaming orchestrator)
    # ------------------------------------------------------------------

    def prepare_execution(
        self,
        mode: str,
        project_id: str,
        user_message: str,
        categories: list[str] | None = None,
        mounted_doc_ids: list[str] | None = None,
        style_preset: str = "奇幻概念原画",
        instruction: str = "",
        custom_notes: str = "",
        top_k: int | None = None,
        retrieval_method: str = "hybrid",
        use_rag: bool = True,
    ) -> tuple[list[dict[str, str]], list[RetrievedChunk], dict[str, Any]]:
        """Retrieve context (plus mounted docs where applicable) and construct prompt messages."""
        if mode == "expand":
            citations = self._retrieve(
                project_id=project_id,
                query=user_message,
                categories=categories,
                top_k=top_k,
                retrieval_method=retrieval_method,
                use_rag=use_rag,
            )
            messages = build_expand_messages(topic=user_message, chunks=citations)
            tc = self._make_tool_call_record(
                "expand_lore",
                {"topic": user_message, "categories": categories},
            )
            return messages, citations, tc

        if mode == "polish":
            mounted_chunks = self._load_mounted_chunks(mounted_doc_ids)
            retrieval_query = f"{instruction}\n{user_message}".strip() if instruction else user_message
            retrieved = self._retrieve(
                project_id=project_id,
                query=retrieval_query,
                categories=categories,
                top_k=top_k,
                retrieval_method=retrieval_method,
                use_rag=use_rag,
            )
            citations = self._merge_mounted_and_retrieved(mounted_chunks, retrieved)
            messages = build_polish_messages(
                draft=user_message,
                chunks=citations,
                instruction=instruction,
            )
            tc = self._make_tool_call_record(
                "polish_or_continue",
                {
                    "draft": user_message,
                    "instruction": instruction,
                    "mounted_doc_ids": mounted_doc_ids or [],
                },
            )
            return messages, citations, tc

        if mode == "conflict_check":
            citations = self._retrieve(
                project_id=project_id,
                query=user_message,
                categories=categories,
                top_k=top_k,
                retrieval_method=retrieval_method,
                use_rag=use_rag,
            )
            messages = build_conflict_check_messages(draft=user_message, chunks=citations)
            tc = self._make_tool_call_record(
                "detect_conflicts",
                {"draft": user_message, "categories": categories},
            )
            return messages, citations, tc

        if mode == "visual_prompt":
            mounted_chunks = self._load_mounted_chunks(mounted_doc_ids)
            query = f"{user_message} {custom_notes}".strip()
            retrieved = self._retrieve(
                project_id=project_id,
                query=query,
                categories=categories,
                top_k=top_k,
                retrieval_method=retrieval_method,
                use_rag=use_rag,
            )
            citations = self._merge_mounted_and_retrieved(mounted_chunks, retrieved)
            messages = build_visual_prompt_messages(
                subject_query=user_message,
                chunks=citations,
                style_preset=style_preset,
                custom_notes=custom_notes,
            )
            tc = self._make_tool_call_record(
                "extract_visual_prompt",
                {
                    "subject_query": user_message,
                    "style_preset": style_preset,
                    "mounted_doc_ids": mounted_doc_ids or [],
                    "custom_notes": custom_notes,
                },
            )
            return messages, citations, tc

        # Default: qa
        citations = self._retrieve(
            project_id=project_id,
            query=user_message,
            categories=categories,
            top_k=top_k,
            retrieval_method=retrieval_method,
            use_rag=use_rag,
        )
        messages = build_qa_messages(query=user_message, chunks=citations)
        tc = self._make_tool_call_record(
            "search_lore_qa",
            {"query": user_message, "categories": categories},
        )
        return messages, citations, tc

    # ------------------------------------------------------------------
    # 5 Public Tool Capabilities
    # ------------------------------------------------------------------

    def qa_with_citations(
        self,
        project_id: str,
        query: str,
        categories: list[str] | None = None,
        top_k: int | None = None,
        retrieval_method: str = "hybrid",
        use_rag: bool = True,
    ) -> AgentResult:
        """Answer a lore question with `[1]`, `[2]` citations grounded in retrieved chunks."""
        t0 = time.perf_counter()
        messages, citations, tc = self.prepare_execution(
            mode="qa",
            project_id=project_id,
            user_message=query,
            categories=categories,
            top_k=top_k,
            retrieval_method=retrieval_method,
            use_rag=use_rag,
        )
        answer = str(self.api_client.chat(messages=messages, temperature=0.2))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AgentResult(
            mode="qa",
            answer=answer,
            citations=citations,
            tool_calls=[tc],
            latency_ms=latency_ms,
            used_mock=self.api_client.is_mock,
            metadata={"retrieval_method": retrieval_method, "use_rag": use_rag},
        )

    def expand_lore(
        self,
        project_id: str,
        topic: str,
        categories: list[str] | None = None,
        top_k: int | None = None,
    ) -> AgentResult:
        """Brainstorm and expand world-building ideas grounded in existing lore."""
        t0 = time.perf_counter()
        messages, citations, tc = self.prepare_execution(
            mode="expand",
            project_id=project_id,
            user_message=topic,
            categories=categories,
            top_k=top_k,
        )
        answer = str(self.api_client.chat(messages=messages, temperature=0.6))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AgentResult(
            mode="expand",
            answer=answer,
            citations=citations,
            tool_calls=[tc],
            latency_ms=latency_ms,
            used_mock=self.api_client.is_mock,
        )

    def polish_or_continue(
        self,
        project_id: str,
        draft: str,
        instruction: str = "",
        mounted_doc_ids: list[str] | None = None,
        categories: list[str] | None = None,
        top_k: int | None = None,
    ) -> AgentResult:
        """Polish or continue a narrative draft with strict anti-OOC mounted doc injection."""
        t0 = time.perf_counter()
        messages, citations, tc = self.prepare_execution(
            mode="polish",
            project_id=project_id,
            user_message=draft,
            categories=categories,
            mounted_doc_ids=mounted_doc_ids,
            instruction=instruction,
            top_k=top_k,
        )
        answer = str(self.api_client.chat(messages=messages, temperature=0.5))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AgentResult(
            mode="polish",
            answer=answer,
            citations=citations,
            tool_calls=[tc],
            latency_ms=latency_ms,
            used_mock=self.api_client.is_mock,
            metadata={"mounted_doc_ids": mounted_doc_ids or []},
        )

    def detect_conflicts(
        self,
        project_id: str,
        draft: str,
        categories: list[str] | None = None,
        top_k: int | None = None,
        retrieval_method: str = "hybrid",
        use_rag: bool = True,
    ) -> AgentResult:
        """Detect timeline, rule, numerical, or OOC conflicts between draft and canon lore."""
        t0 = time.perf_counter()
        messages, citations, tc = self.prepare_execution(
            mode="conflict_check",
            project_id=project_id,
            user_message=draft,
            categories=categories,
            top_k=top_k,
            retrieval_method=retrieval_method,
            use_rag=use_rag,
        )
        answer = str(self.api_client.chat(messages=messages, temperature=0.1))
        conflicts = self.parse_conflicts(answer, citations)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AgentResult(
            mode="conflict_check",
            answer=answer,
            citations=citations,
            tool_calls=[tc],
            conflicts=conflicts,
            latency_ms=latency_ms,
            used_mock=self.api_client.is_mock,
            metadata={"retrieval_method": retrieval_method, "use_rag": use_rag},
        )

    def extract_visual_prompt(
        self,
        project_id: str,
        subject_query: str,
        style_preset: str = "奇幻概念原画",
        mounted_doc_ids: list[str] | None = None,
        custom_notes: str = "",
    ) -> AgentResult:
        """Extract a structured 6-element VisualPromptSpec from lore documents."""
        t0 = time.perf_counter()
        resolved_preset = style_preset if style_preset in ART_STYLE_PRESETS else "奇幻概念原画"
        messages, citations, tc = self.prepare_execution(
            mode="visual_prompt",
            project_id=project_id,
            user_message=subject_query,
            mounted_doc_ids=mounted_doc_ids,
            style_preset=resolved_preset,
            custom_notes=custom_notes,
        )
        raw_output = str(self.api_client.chat(messages=messages, temperature=0.3))
        spec = self.parse_visual_prompt(
            raw_text=raw_output,
            subject_query=subject_query,
            style_preset=resolved_preset,
        )
        answer = self.format_visual_prompt_markdown(spec, resolved_preset, citations)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AgentResult(
            mode="visual_prompt",
            answer=answer,
            citations=citations,
            tool_calls=[tc],
            visual_prompt=spec,
            latency_ms=latency_ms,
            used_mock=self.api_client.is_mock,
            metadata={"style_preset": resolved_preset, "raw_output": raw_output},
        )
