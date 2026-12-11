"""Unified OpenAI-compatible API client with exponential-backoff retry and Mock mode."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import httpx
import jieba
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from PIL import Image, ImageDraw, ImageFont

from src.config import ART_STYLE_PRESETS, AppConfig
from src.models import VisualPromptSpec

T = TypeVar("T")

_EMBEDDING_DIM = 256
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_STOPWORDS = {
    "的", "了", "在", "是", "和", "与", "或", "及", "对", "为", "将", "把", "被",
    "从", "到", "由", "向", "以", "于", "而", "但", "并", "且", "也", "都", "就",
    "这", "那", "其", "中", "上", "下", "有", "个", "种", "名", "吗", "呢", "啊",
    "请", "问", "请问", "一下", "什么", "哪些", "如何", "怎么", "怎样", "是否",
    "能否", "可以", "关于", "介绍", "说明", "告诉我", "描述", "列出", "分析",
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "is", "are",
}
_RULE_CUES = (
    "禁止", "严禁", "绝不", "不可", "不能", "禁忌", "红线", "OOC", "反噬",
    "代价", "副作用", "限制", "必须", "只允许", "不得", "从未", "无法",
    "讨厌", "拒绝", "戒律", "违背", "崩溃", "失控", "失效", "唯一",
)
_CJK_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/simsun.ttc"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    Path("/System/Library/Fonts/PingFang.ttc"),
)


def _tokenize(text: str) -> list[str]:
    """Tokenize Chinese/English text into normalized terms using jieba."""
    if not text:
        return []
    raw_tokens = jieba.lcut(text)
    tokens: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip().lower()
        if not cleaned:
            continue
        if re.fullmatch(r"[\W_]+", cleaned):
            continue
        tokens.append(cleaned)
    return tokens


def _content_tokens(text: str) -> set[str]:
    return {t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 0}


def _split_sentences(text: str) -> list[str]:
    """Split Chinese/English text into meaningful sentences or bullet lines."""
    parts = re.split(r"(?<=[。！？!?；;\n])", text)
    sentences: list[str] = []
    for part in parts:
        cleaned = re.sub(r"^\s*[-*•\d.)、#]+\s*", "", part).strip()
        if len(cleaned) >= 4:
            sentences.append(cleaned)
    return sentences


def _extract_context_blocks(text: str) -> list[tuple[int, str]]:
    """Extract numbered `[1] ...`, `[2] ...` retrieval blocks from prompt text."""
    pattern = re.compile(r"(?m)^\[(\d+)\]\s*(.+?)(?=(?:\n\[\d+\]\s)|\Z)", re.DOTALL)
    matches = list(pattern.finditer(text))
    if not matches:
        # Also allow inline `[1] ...` markers when blocks aren't at line start
        inline_pattern = re.compile(r"\[(\d+)\]\s*([^\n]+)")
        matches = list(inline_pattern.finditer(text))

    blocks: list[tuple[int, str]] = []
    seen: set[int] = set()
    for m in matches:
        idx = int(m.group(1))
        body = m.group(2).strip()
        if idx not in seen and body:
            seen.add(idx)
            blocks.append((idx, body))
    return blocks


def _extract_numbers_and_years(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?(?:年|岁|阶|级|层|次|米|公里|小时|分钟|秒|天|日|月|%|％|度|人)?", text)


class LoreAPIClient:
    """Client for OpenAI-compatible chat, embedding, and image generation APIs.

    Automatically operates in deterministic offline Mock mode when
    `config.effective_mock_mode` is True.
    """

    def __init__(self, config: AppConfig, retry_base_delay: float = 0.5) -> None:
        self.config = config
        self.retry_base_delay = retry_base_delay
        self._openai_client: OpenAI | None = None
        self._http_client: httpx.Client | None = None

    @property
    def is_mock(self) -> bool:
        return self.config.effective_mock_mode

    def _get_openai_client(self) -> OpenAI:
        if self._openai_client is None:
            self._openai_client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.api_base_url,
                timeout=self.config.request_timeout,
                max_retries=0,  # Managed explicitly by _with_retry
            )
        return self._openai_client

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=self.config.request_timeout)
        return self._http_client

    def close(self) -> None:
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(
            exc,
            (
                TimeoutError,
                ConnectionError,
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
                APITimeoutError,
                APIConnectionError,
                RateLimitError,
                InternalServerError,
            ),
        ):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code in _RETRYABLE_STATUS_CODES
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int) and status_code in _RETRYABLE_STATUS_CODES:
            return True
        return False

    def _with_retry(self, fn: Callable[[], T]) -> T:
        attempts = max(1, int(self.config.max_retries) + 1)
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if attempt >= attempts - 1 or not self._is_retryable(exc):
                    raise
                delay = self.retry_base_delay * (2**attempt)
                if delay > 0:
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        """Generate embedding vectors for a list of texts."""
        if not texts:
            return []
        if self.is_mock:
            return [self._mock_embed_single(text) for text in texts]

        target_model = model or self.config.embedding_model
        client = self._get_openai_client()
        vectors: list[list[float]] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            def _call(b: list[str] = batch) -> Any:
                return client.embeddings.create(model=target_model, input=b)

            resp = self._with_retry(_call)
            ordered = sorted(resp.data, key=lambda item: item.index)
            vectors.extend([list(item.embedding) for item in ordered])
        return vectors

    @staticmethod
    def _mock_embed_single(text: str) -> list[float]:
        """Deterministic 256-dim L2-normalized hashed feature vector."""
        vec = [0.0] * _EMBEDDING_DIM

        def _add_feature(feature: str, weight: float) -> None:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % _EMBEDDING_DIM
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        # Word-level tokens via jieba
        tokens = _tokenize(text)
        for tok in tokens:
            weight = 2.0 if tok not in _STOPWORDS else 0.5
            _add_feature(f"w:{tok}", weight)

        # Character bigrams & CJK unigrams for fine-grained recall of proper nouns
        compact = re.sub(r"\s+", "", text.lower())
        for i in range(len(compact) - 1):
            bg = compact[i : i + 2]
            if not re.fullmatch(r"[\W_]+", bg):
                _add_feature(f"bg:{bg}", 1.0)
        for ch in compact:
            if "\u4e00" <= ch <= "\u9fff":
                _add_feature(f"c:{ch}", 0.4)

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    # ------------------------------------------------------------------
    # Chat & Streaming Chat
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.3,
        max_tokens: int = 1500,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
        return_raw: bool = False,
    ) -> str | dict[str, Any]:
        """Call chat completions.

        Returns:
            - `str` when `tools is None` and `return_raw is False`
            - `dict` with keys `content`, `tool_calls`, `finish_reason`, `used_mock`
              when `tools` is provided or `return_raw is True`.
        """
        if self.is_mock:
            result = self._mock_chat(messages=messages, tools=tools)
            if tools is not None or return_raw:
                return result
            return str(result["content"])

        target_model = model or self.config.chat_model
        client = self._get_openai_client()
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format

        resp = self._with_retry(lambda: client.chat.completions.create(**kwargs))
        choice = resp.choices[0]
        msg = choice.message
        content = msg.content or ""
        parsed_tool_calls: list[dict[str, Any]] = []
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                parsed_tool_calls.append(
                    {
                        "id": tc.id,
                        "type": getattr(tc, "type", "function"),
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                )

        if tools is not None or return_raw:
            return {
                "content": content,
                "tool_calls": parsed_tool_calls,
                "finish_reason": choice.finish_reason or "stop",
                "used_mock": False,
            }
        return content

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1500,
        model: str | None = None,
        tool_choice: Any = "auto",
    ) -> dict[str, Any]:
        """Convenience wrapper around `chat()` that always returns a structured dict."""
        result = self.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            return_raw=True,
        )
        assert isinstance(result, dict)
        return result

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.3,
        max_tokens: int = 1500,
        model: str | None = None,
    ) -> Iterator[str]:
        """Yield incremental assistant text chunks for streaming UI display."""
        if self.is_mock:
            full_text = str(self._mock_chat(messages=messages, tools=None)["content"])
            step = 18
            for i in range(0, len(full_text), step):
                yield full_text[i : i + step]
            return

        target_model = model or self.config.chat_model
        client = self._get_openai_client()
        stream = self._with_retry(
            lambda: client.chat.completions.create(
                model=target_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                yield piece

    # ------------------------------------------------------------------
    # Mock Chat Intelligence
    # ------------------------------------------------------------------

    def _mock_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        system_parts = [str(m.get("content") or "") for m in messages if m.get("role") == "system"]
        user_parts = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
        tool_parts = [str(m.get("content") or "") for m in messages if m.get("role") == "tool"]

        system_text = "\n".join(system_parts)
        latest_user = user_parts[-1] if user_parts else ""
        combined_text = "\n".join(system_parts + user_parts + tool_parts)

        # Check if we should emit an OpenAI-style mock tool call
        last_user_idx = -1
        last_tool_idx = -1
        for i, msg in enumerate(messages):
            if msg.get("role") == "user":
                last_user_idx = i
            elif msg.get("role") == "tool":
                last_tool_idx = i

        if tools and last_tool_idx < last_user_idx:
            tool_call = self._mock_select_tool_call(latest_user, tools)
            if tool_call is not None:
                return {
                    "content": "",
                    "tool_calls": [tool_call],
                    "finish_reason": "tool_calls",
                    "used_mock": True,
                }

        context_blocks = _extract_context_blocks(combined_text)
        mode = self._detect_mock_mode(system_text, latest_user)

        if mode == "visual_prompt":
            content = self._mock_visual_prompt_json(latest_user, context_blocks, system_text)
        elif mode == "conflict_check":
            content = self._mock_conflict_check(latest_user, context_blocks)
        elif mode == "polish":
            content = self._mock_anti_ooc_polish(latest_user, context_blocks)
        elif mode == "expand":
            content = self._mock_inspiration_expand(latest_user, context_blocks)
        else:
            content = self._mock_qa_response(latest_user, context_blocks)

        return {
            "content": content,
            "tool_calls": [],
            "finish_reason": "stop",
            "used_mock": True,
        }

    @staticmethod
    def _detect_mock_mode(system_text: str, user_text: str) -> str:
        sys_lower = system_text.lower()
        both_lower = f"{system_text}\n{user_text}".lower()

        if any(
            kw in both_lower
            for kw in (
                "visualpromptspec",
                "subject_appearance",
                "outfit_props",
                "六要素",
                "绘图提示词",
                "生图提示词",
                "视觉提示词",
                "提取视觉",
            )
        ):
            return "visual_prompt"

        if any(
            kw in sys_lower
            for kw in ("冲突检测", "防吃书", "设定冲突", "矛盾检测", "conflict_check", "retcon", "一致性检查")
        ) or any(
            kw in user_text.lower()
            for kw in ("冲突检测", "检测冲突", "吃书", "有没有矛盾", "设定冲突", "校验草稿", "conflict")
        ):
            return "conflict_check"

        if any(
            kw in sys_lower
            for kw in ("润色", "续写", "防 ooc", "防ooc", "anti-ooc", "anti_ooc", "polish", "continuation")
        ):
            return "polish"

        if any(
            kw in sys_lower
            for kw in ("灵感", "扩写", "脑暴", "世界观扩展", "expand", "brainstorm", "inspiration")
        ):
            return "expand"

        return "qa"

    @staticmethod
    def _mock_select_tool_call(
        user_text: str,
        tools: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not tools:
            return None

        text_lower = user_text.lower()

        def _find_tool(keywords: tuple[str, ...]) -> dict[str, Any] | None:
            for tool in tools:
                fn = tool.get("function", tool)
                name = str(fn.get("name", "")).lower()
                if any(k in name for k in keywords):
                    return fn
            return None

        chosen: dict[str, Any] | None = None
        if any(k in text_lower for k in ("画", "生图", "立绘", "概念图", "插画", "视觉", "draw", "image", "portrait")):
            chosen = _find_tool(("image", "visual", "draw", "art", "prompt"))
        elif any(k in text_lower for k in ("冲突", "吃书", "矛盾", "校验", "检查草稿", "retcon", "conflict", "check")):
            chosen = _find_tool(("conflict", "check", "verify", "retcon"))
        elif any(k in text_lower for k in ("续写", "润色", "扩写", "灵感", "polish", "expand", "continue")):
            chosen = _find_tool(("polish", "expand", "continue", "write"))

        if chosen is None:
            chosen = _find_tool(("search", "retriev", "lore", "query", "rag")) or tools[0].get("function", tools[0])

        fn_name = str(chosen.get("name", "search_lore"))
        props: dict[str, Any] = chosen.get("parameters", {}).get("properties", {})
        args: dict[str, Any] = {}

        # Match art style preset if requested
        matched_style = next((preset for preset in ART_STYLE_PRESETS if preset in user_text), "奇幻概念原画")

        for prop_name, prop_schema in props.items():
            key_lower = prop_name.lower()
            if key_lower in {"query", "question", "keyword", "search_query"}:
                args[prop_name] = user_text.strip()
            elif key_lower in {"draft", "text", "passage", "content"}:
                args[prop_name] = user_text.strip()
            elif key_lower in {"entity", "entity_name", "character", "subject", "target"}:
                args[prop_name] = user_text.strip()[:40]
            elif key_lower in {"style", "style_preset", "art_style"}:
                args[prop_name] = matched_style
            elif key_lower in {"top_k", "k", "limit"}:
                args[prop_name] = 5
            elif key_lower == "category":
                args[prop_name] = None
            elif prop_schema.get("type") == "string":
                args[prop_name] = user_text.strip()[:80]

        return {
            "id": f"call_mock_{hashlib.md5(user_text.encode('utf-8')).hexdigest()[:8]}",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }

    @staticmethod
    def _rank_context_sentences(
        query: str,
        context_blocks: list[tuple[int, str]],
        prefer_rules: bool = False,
    ) -> list[tuple[float, int, str]]:
        query_tokens = _content_tokens(query)
        query_nums = set(_extract_numbers_and_years(query))
        scored: list[tuple[float, int, str]] = []

        for block_idx, block_text in context_blocks:
            sentences = _split_sentences(block_text)
            if not sentences:
                sentences = [block_text.strip()]
            for sent in sentences:
                sent_tokens = _content_tokens(sent)
                overlap = len(query_tokens & sent_tokens)
                score = float(overlap) * 2.0

                # Substring bonus for exact proper nouns
                for qt in query_tokens:
                    if len(qt) >= 2 and qt in sent.lower():
                        score += 1.5

                # Number / year alignment bonus
                sent_nums = set(_extract_numbers_and_years(sent))
                if query_nums and sent_nums:
                    score += 1.0

                # Bonus for hard rules / taboos / OOC redlines
                if any(cue in sent for cue in _RULE_CUES):
                    score += 2.2 if prefer_rules else 0.8

                # Mild preference for earlier (higher-ranked) retrieval blocks
                score += max(0.0, 1.0 - (block_idx - 1) * 0.15)
                scored.append((score, block_idx, sent))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def _mock_qa_response(
        self,
        user_text: str,
        context_blocks: list[tuple[int, str]],
    ) -> str:
        if not context_blocks:
            return (
                "当前未检索到该自定义世界观的相关设定资料，因此我无法确认其中的专有名词、"
                "人物禁忌、力量规则或具体时间线细节。为避免编造设定（幻觉/吃书），"
                "建议先导入设定文档并启用设定集检索后再提问。"
            )

        prefer_rules = any(
            k in user_text for k in ("能不能", "可以", "禁忌", "禁止", "红线", "OOC", "代价", "副作用", "规则", "限制")
        )
        ranked = self._rank_context_sentences(user_text, context_blocks, prefer_rules=prefer_rules)

        selected: list[tuple[int, str]] = []
        seen_text: set[str] = set()
        for _, idx, sent in ranked:
            if sent not in seen_text:
                seen_text.add(sent)
                selected.append((idx, sent))
            if len(selected) >= 5:
                break

        lines = ["根据已检索到的世界观设定资料，整理要点如下：\n"]
        for idx, sent in selected:
            lines.append(f"- {sent} [{idx}]")

        used_refs = sorted({idx for idx, _ in selected})
        ref_str = "、".join(f"[{i}]" for i in used_refs)
        lines.append(f"\n以上回答严格依据设定原文 {ref_str}，未引入未经证实的外部假设。")
        return "\n".join(lines)

    def _mock_conflict_check(
        self,
        user_text: str,
        context_blocks: list[tuple[int, str]],
    ) -> str:
        if not context_blocks:
            return (
                "### 设定冲突检测报告\n\n"
                "当前未提供可对照的世界观设定上下文，无法核验草稿是否存在吃书或 OOC 冲突。"
                "请先启用知识库检索以获取设定依据。"
            )

        # Isolate draft text if the prompt includes a labeled section
        draft_match = re.search(
            r"(?:草稿|待检测文本|正文片段|Draft)\s*[:：]\s*(.+?)(?=\n(?:参考设定|检索结果|\[1\])|\Z)",
            user_text,
            re.DOTALL | re.IGNORECASE,
        )
        draft_text = draft_match.group(1).strip() if draft_match else user_text.strip()
        draft_sentences = _split_sentences(draft_text) or [draft_text]
        draft_nums = set(_extract_numbers_and_years(draft_text))

        conflicts: list[dict[str, Any]] = []
        seen_evidence: set[str] = set()

        for d_sent in draft_sentences:
            d_tokens = _content_tokens(d_sent)
            d_nums = set(_extract_numbers_and_years(d_sent))

            for block_idx, block_text in context_blocks:
                for c_sent in _split_sentences(block_text):
                    if c_sent in seen_evidence:
                        continue
                    c_tokens = _content_tokens(c_sent)
                    overlap = d_tokens & c_tokens
                    if not overlap:
                        continue

                    c_nums = set(_extract_numbers_and_years(c_sent))
                    has_num_mismatch = bool(d_nums and c_nums and d_nums.isdisjoint(c_nums))
                    has_rule_cue = any(cue in c_sent for cue in _RULE_CUES)

                    if has_num_mismatch:
                        seen_evidence.add(c_sent)
                        conflicts.append(
                            {
                                "type": "时间线/数值设定冲突",
                                "draft_quote": d_sent,
                                "canon_quote": c_sent,
                                "citation": block_idx,
                                "reason": f"草稿中的数值/纪年（{', '.join(sorted(d_nums))}）与设定原文（{', '.join(sorted(c_nums))}）不一致。",
                            }
                        )
                    elif has_rule_cue and len(overlap) >= 1:
                        seen_evidence.add(c_sent)
                        conflicts.append(
                            {
                                "type": "规则禁忌 / 人物 OOC 冲突",
                                "draft_quote": d_sent,
                                "canon_quote": c_sent,
                                "citation": block_idx,
                                "reason": "草稿情节可能触犯了设定中明确规定的禁忌、代价或角色红线。",
                            }
                        )

        # Fallback: surface highest-overlap canonical facts so conflicts are still grounded
        if not conflicts:
            ranked = self._rank_context_sentences(draft_text, context_blocks, prefer_rules=True)
            for _, block_idx, c_sent in ranked[:3]:
                if c_sent not in seen_evidence:
                    seen_evidence.add(c_sent)
                    conflicts.append(
                        {
                            "type": "潜在设定核验项",
                            "draft_quote": draft_sentences[0],
                            "canon_quote": c_sent,
                            "citation": block_idx,
                            "reason": (
                                "请对照设定原文核验细节（含纪年/数值或人物行为边界）"
                                + (f"，草稿提及数值：{', '.join(sorted(draft_nums))}" if draft_nums else "")
                                + "。"
                            ),
                        }
                    )

        lines = [
            "### 设定冲突与防吃书检测报告\n",
            f"共识别出 **{len(conflicts[:4])}** 处需要重点修正或核验的设定冲突点：\n",
        ]
        for idx, item in enumerate(conflicts[:4], start=1):
            lines.append(
                f"{idx}. **[{item['type']}]**（依据 [{item['citation']}]）\n"
                f"   - **草稿表述**：{item['draft_quote']}\n"
                f"   - **设定原文**：{item['canon_quote']} [{item['citation']}]\n"
                f"   - **冲突说明与修改建议**：{item['reason']}建议严格改回设定原文表述，确保不违背既有规则。"
            )
        return "\n".join(lines)

    def _mock_anti_ooc_polish(
        self,
        user_text: str,
        context_blocks: list[tuple[int, str]],
    ) -> str:
        if not context_blocks:
            return (
                "当前缺少该世界观的人物与规则设定上下文，暂无法进行防 OOC 续写或润色。"
                "请先检索相关设定条目后再试。"
            )

        ranked = self._rank_context_sentences(user_text, context_blocks, prefer_rules=True)
        anchors = ranked[:4]
        lead_refs = "、".join(f"[{idx}]" for _, idx, _ in anchors[:2])

        lines = [
            "### 防 OOC 续写 / 润色结果\n",
            f"风声掠过微光浮动的回廊，空气中仍残留着旧日誓约的余温。面对眼前的局势，角色并未逾越既定的原则与边界，而是依循自身一贯的行事逻辑冷静应对（参见 {lead_refs}）：\n",
        ]
        for _, idx, sent in anchors[:3]:
            lines.append(f"“{sent}”——这一铁律与记忆始终牵引着接下来的每一步抉择 [{idx}]。")

        lines.append("\n### 一致性与防 OOC 自检")
        for _, idx, sent in anchors[:3]:
            lines.append(f"- 已严格遵循设定依据：{sent} [{idx}]")
        return "\n".join(lines)

    def _mock_inspiration_expand(
        self,
        user_text: str,
        context_blocks: list[tuple[int, str]],
    ) -> str:
        if not context_blocks:
            return (
                "当前未检索到该世界观的既有设定，建议先导入或选择世界观项目，"
                "再基于核心人物、势力与力量体系进行灵感扩写。"
            )

        ranked = self._rank_context_sentences(user_text, context_blocks, prefer_rules=False)
        top_facts = ranked[:4]
        fact_1 = top_facts[0] if len(top_facts) > 0 else (1.0, context_blocks[0][0], context_blocks[0][1][:80])
        fact_2 = top_facts[1] if len(top_facts) > 1 else fact_1
        fact_3 = top_facts[2] if len(top_facts) > 2 else fact_1

        return "\n".join(
            [
                "### 世界观灵感扩写建议\n",
                f"1. **剧情钩子与危机升级**：围绕“{fact_1[2]}”[{fact_1[1]}]，可设计一次突发异常事件，迫使核心角色在既有规则边缘寻找折中解法。",
                f"2. **人物关系与立场张力**：结合“{fact_2[2]}”[{fact_2[1]}]，安排不同阵营成员因同一目标短暂合作，同时保留各自底线引发戏剧冲突。",
                f"3. **场景氛围与规则联动**：呼应“{fact_3[2]}”[{fact_3[1]}]，将环境异象或能量代价具象化为视觉细节，增强世界观沉浸感。",
            ]
        )

    def _mock_visual_prompt_json(
        self,
        user_text: str,
        context_blocks: list[tuple[int, str]],
        system_text: str,
    ) -> str:
        combined = f"{system_text}\n{user_text}"
        matched_preset_name = "奇幻概念原画"
        for preset_name in ART_STYLE_PRESETS:
            if preset_name in combined:
                matched_preset_name = preset_name
                break
        style_desc = ART_STYLE_PRESETS[matched_preset_name]

        context_joined = " ".join(body for _, body in context_blocks)
        source_text = f"{user_text} {context_joined}"

        # Extract descriptive cues heuristically from Chinese lore text
        appearance_cues: list[str] = []
        outfit_cues: list[str] = []
        atmosphere_cues: list[str] = []

        cue_map_appearance = {
            "银发": "silver hair",
            "白发": "white hair",
            "黑发": "long dark hair",
            "青发": "teal hair",
            "金瞳": "glowing amber-gold eyes",
            "蓝瞳": "deep sapphire eyes",
            "琥珀": "amber eyes",
            "疤": "subtle scar",
            "青年": "young adult",
            "少女": "young woman",
            "少年": "young man",
            "眼罩": "ornate eyepatch",
            "机械": "intricate clockwork prosthetic details",
        }
        cue_map_outfit = {
            "风衣": "tailored dark long coat",
            "长袍": "layered ceremonial robe",
            "披风": "weathered cloak",
            "斗篷": "hooded mantle",
            "怀表": "antique brass pocket watch",
            "提灯": "glowing arcane lantern",
            "齿轮": "brass clockwork insignia and gears",
            "长剑": "engraved slender blade",
            "法杖": "crystalline resonance staff",
            "手套": "fitted leather gloves",
            "制服": "structured guild uniform",
            "徽章": "metallic faction crest emblem",
        }
        cue_map_scene = {
            "浮空": "floating archipelago islands suspended in golden clouds",
            "云海": "vast sunlit sea of clouds",
            "钟塔": "towering brass clocktower silhouette",
            "雾": "drifting ethereal mist and volumetric light beams",
            "雨": "rain-slicked cobblestone street with glowing reflections",
            "霓虹": "luminous neon skyline at dusk",
            "废墟": "ancient weathered stone ruins with glowing runes",
            "工坊": "warmly lit steampunk clockwork atelier",
            "星空": "starlit night sky with faint aurora",
        }

        for zh, en in cue_map_appearance.items():
            if zh in source_text:
                appearance_cues.append(en)
        for zh, en in cue_map_outfit.items():
            if zh in source_text:
                outfit_cues.append(en)
        for zh, en in cue_map_scene.items():
            if zh in source_text:
                atmosphere_cues.append(en)

        # Pull entity title if present in prompt
        entity_hint = re.sub(r"[\n\r]+", " ", user_text).strip()[:48]
        subject_appearance = (
            ", ".join(appearance_cues)
            if appearance_cues
            else f"distinctive original fantasy character portrait inspired by lore ({entity_hint})"
        )
        outfit_props = (
            ", ".join(outfit_cues)
            if outfit_cues
            else "layered ornate attire with brass accents, symbolic emblem, fine fabric textures"
        )
        pose_expression = (
            "composed three-quarter stance, calm determined gaze, subtle dynamic motion in coat hems"
        )
        scene_atmosphere = (
            ", ".join(atmosphere_cues)
            if atmosphere_cues
            else "dramatic twilight atmosphere, volumetric rim lighting, floating luminous dust particles"
        )

        spec = VisualPromptSpec(
            subject_appearance=subject_appearance,
            outfit_props=outfit_props,
            pose_expression=pose_expression,
            scene_atmosphere=scene_atmosphere,
            art_style=style_desc,
            quality_modifiers="masterpiece, best quality, ultra-detailed, sharp focus, 8k, rich lighting",
        )
        return json.dumps(spec.model_dump(), ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Image Generation
    # ------------------------------------------------------------------

    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        image_size: str = "1024x1024",
        model: str | None = None,
    ) -> bytes:
        """Generate an image via OpenAI-compatible `/images/generations` or Mock renderer."""
        if self.is_mock:
            return self._mock_generate_image(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image_size=image_size,
            )

        target_model = model or self.config.image_model
        url = f"{self.config.api_base_url.rstrip('/')}/images/generations"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": target_model,
            "prompt": prompt,
        }
        if "siliconflow" in self.config.api_base_url.lower():
            payload["image_size"] = image_size
        else:
            payload["size"] = image_size
        if negative_prompt.strip():
            payload["negative_prompt"] = negative_prompt.strip()

        http_client = self._get_http_client()

        def _post() -> dict[str, Any]:
            resp = http_client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()

        data = self._with_retry(_post)
        items = data.get("images") or data.get("data") or []
        if not items:
            raise ValueError(f"Image API returned no image items: {data}")

        first = items[0]
        if isinstance(first, dict) and first.get("b64_json"):
            return base64.b64decode(first["b64_json"])
        if isinstance(first, dict) and first.get("url"):
            img_url = str(first["url"])

            def _download() -> bytes:
                img_resp = http_client.get(img_url)
                img_resp.raise_for_status()
                return img_resp.content

            return self._with_retry(_download)

        raise ValueError(f"Unsupported image response payload: {first}")

    @staticmethod
    def _load_font(size: int) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, bool]:
        """Try loading a TrueType font (preferring Windows CJK fonts); fallback safely."""
        for font_path in _CJK_FONT_CANDIDATES:
            if font_path.exists():
                try:
                    return ImageFont.truetype(str(font_path), size=size), True
                except OSError:
                    continue
        return ImageFont.load_default(), False

    @staticmethod
    def _pick_palette(prompt: str) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
        low = prompt.lower()
        if "cyberpunk" in low or "neon" in low or "赛博" in prompt:
            return (14, 18, 42), (48, 16, 72), (0, 232, 255)
        if "ink wash" in low or "sumi-e" in low or "水墨" in prompt:
            return (34, 42, 46), (88, 96, 94), (224, 206, 170)
        if "anime" in low or "cel shading" in low or "二次元" in prompt:
            return (26, 36, 76), (92, 54, 118), (255, 198, 128)
        if "photorealistic" in low or "cinematic" in low or "写实" in prompt:
            return (18, 28, 36), (52, 40, 32), (235, 174, 96)
        return (20, 26, 54), (66, 48, 86), (228, 188, 112)

    @staticmethod
    def _wrap_text(text: str, max_chars: int = 44, max_lines: int = 5) -> list[str]:
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean:
            return ["(Empty prompt)"]
        lines: list[str] = []
        current = ""
        for ch in clean:
            current += ch
            if len(current) >= max_chars:
                lines.append(current.strip())
                current = ""
                if len(lines) >= max_lines:
                    break
        if current and len(lines) < max_lines:
            lines.append(current.strip())
        if len(clean) > max_chars * max_lines and lines:
            lines[-1] = lines[-1][: max(1, max_chars - 3)] + "..."
        return lines

    def _mock_generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        image_size: str = "1024x1024",
    ) -> bytes:
        """Render a deterministic 768x768 PNG concept card using Pillow."""
        width, height = 768, 768
        top_rgb, bottom_rgb, accent_rgb = self._pick_palette(prompt)

        img = Image.new("RGB", (width, height), top_rgb)
        draw = ImageDraw.Draw(img)

        # Vertical gradient background
        for y in range(height):
            ratio = y / float(height - 1)
            r = int(top_rgb[0] * (1 - ratio) + bottom_rgb[0] * ratio)
            g = int(top_rgb[1] * (1 - ratio) + bottom_rgb[1] * ratio)
            b = int(top_rgb[2] * (1 - ratio) + bottom_rgb[2] * ratio)
            draw.line([(0, y), (width, y)], fill=(r, g, b))

        # Decorative outer and inner frames
        draw.rectangle([24, 24, width - 24, height - 24], outline=accent_rgb, width=3)
        draw.rectangle([38, 38, width - 38, height - 38], outline=(230, 230, 240), width=1)

        # Corner diamond accents
        for cx, cy in ((38, 38), (width - 38, 38), (38, height - 38), (width - 38, height - 38)):
            draw.polygon([(cx, cy - 8), (cx + 8, cy), (cx, cy + 8), (cx - 8, cy)], fill=accent_rgb)

        # Central geometric emblem seeded deterministically from prompt hash
        seed = int(hashlib.md5(prompt.encode("utf-8")).hexdigest()[:8], 16)
        center_x, center_y = width // 2, 315
        for radius, lw in ((145, 2), (112, 3), (72, 1)):
            draw.ellipse(
                [center_x - radius, center_y - radius, center_x + radius, center_y + radius],
                outline=accent_rgb,
                width=lw,
            )

        spokes = 6 + (seed % 5)
        for i in range(spokes):
            angle = (2 * math.pi * i / spokes) + (seed % 360) * math.pi / 180.0
            x1 = center_x + int(math.cos(angle) * 48)
            y1 = center_y + int(math.sin(angle) * 48)
            x2 = center_x + int(math.cos(angle) * 142)
            y2 = center_y + int(math.sin(angle) * 142)
            draw.line([(x1, y1), (x2, y2)], fill=accent_rgb, width=2)

        # Inner glowing core diamond
        draw.polygon(
            [
                (center_x, center_y - 46),
                (center_x + 46, center_y),
                (center_x, center_y + 46),
                (center_x - 46, center_y),
            ],
            outline=(255, 255, 255),
            fill=(
                min(255, (top_rgb[0] + accent_rgb[0]) // 2),
                min(255, (top_rgb[1] + accent_rgb[1]) // 2),
                min(255, (top_rgb[2] + accent_rgb[2]) // 2),
            ),
        )

        title_font, has_ttf = self._load_font(26)
        sub_font, _ = self._load_font(17)
        body_font, _ = self._load_font(15)

        def _safe_text(raw: str) -> str:
            if has_ttf:
                return raw
            return raw.encode("ascii", errors="ignore").decode("ascii").strip() or "Concept Art Preview"

        # Header badge
        draw.text((64, 62), _safe_text("LOREWEAVER  |  CONCEPT CARD"), fill=accent_rgb, font=title_font)
        draw.text(
            (64, 102),
            _safe_text(f"Offline Mock Visual Preview  •  Target Size: {image_size}"),
            fill=(215, 220, 235),
            font=sub_font,
        )

        # Bottom prompt info card
        box_top = 498
        draw.rectangle([56, box_top, width - 56, height - 56], fill=(14, 18, 30), outline=accent_rgb, width=2)
        draw.text((76, box_top + 18), _safe_text("VISUAL PROMPT PREVIEW"), fill=accent_rgb, font=sub_font)

        wrapped = self._wrap_text(_safe_text(prompt), max_chars=52 if has_ttf else 64, max_lines=5)
        y_cursor = box_top + 52
        for line in wrapped:
            draw.text((76, y_cursor), line, fill=(238, 240, 246), font=body_font)
            y_cursor += 26

        if negative_prompt.strip():
            neg_preview = self._wrap_text(f"Neg: {_safe_text(negative_prompt)}", max_chars=56, max_lines=1)[0]
            draw.text((76, height - 86), neg_preview, fill=(168, 174, 192), font=body_font)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
