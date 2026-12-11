"""Prompt templates, mode labels, and citation formatting for LoreWeaver Agent."""

from __future__ import annotations

from typing import Any

from src.config import ART_STYLE_PRESETS
from src.models import RetrievedChunk

MODE_LABELS: dict[str, str] = {
    "auto": "智能路由（Auto）",
    "qa": "设定问答（带溯源）",
    "expand": "灵感扩写",
    "polish": "防 OOC 润色/续写",
    "conflict_check": "防吃书冲突检测",
    "visual_prompt": "视觉提示词提取",
}


def format_citations_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered `[1]`, `[2]` citation blocks."""
    if not chunks:
        return ""

    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        title = (item.doc_title or item.doc_id or "未命名设定").strip()
        category = (item.category or "未分类").strip()
        section = (item.section_path or "正文").strip()
        body = item.text.strip()
        blocks.append(f"[{idx}] 《{title}》[{category} | {section}]\n{body}")
    return "\n\n".join(blocks)


def _normalize_history(history: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    if not history:
        return []
    cleaned: list[dict[str, str]] = []
    for msg in history:
        role = str(msg.get("role", "")).strip()
        content = str(msg.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def build_qa_messages(
    query: str,
    chunks: list[RetrievedChunk],
    history: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for citation-grounded lore Q&A."""
    # Note: keep system wording focused on Q&A so deterministic Mock mode classifies as `qa`.
    system_prompt = (
        "你是 LoreWeaver 世界观档案官与严谨考据助手，负责基于已检索到的自定义世界观设定文档回答问题。\n"
        "核心约束：\n"
        "1. 严格以参考设定原文为唯一事实依据，禁止编造未出现的专有名词、人物背景、历史纪年或法则细节。\n"
        "2. 牢守人物性格边界与世界观铁律，不作违背既定设定的推断。\n"
        "3. 每条关键事实与结论末尾必须使用方括号数字角标（格式如 [编号]）标注对应的参考设定来源。\n"
        "4. 若未提供参考设定或资料不足以回答，请直接说明“当前设定资料中未找到相关依据”，切勿臆测。"
    )

    context_text = format_citations_context(chunks)
    if context_text:
        user_content = (
            f"参考设定：\n{context_text}\n\n"
            f"请严格依据以上参考设定回答问题，并标注 [编号] 来源：\n{query.strip()}"
        )
    else:
        user_content = (
            f"用户问题：{query.strip()}\n\n"
            "（当前未检索到任何自定义世界观设定资料。请勿臆造设定细节。）"
        )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(_normalize_history(history))
    messages.append({"role": "user", "content": user_content})
    return messages


def build_expand_messages(
    topic: str,
    chunks: list[RetrievedChunk],
    history: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for lore-consistent inspiration expansion and brainstorming."""
    system_prompt = (
        "你是 LoreWeaver 世界观灵感扩写顾问，擅长在既定世界观框架内进行世界观扩展与剧情脑暴。\n"
        "核心约束：\n"
        "1. 紧密结合参考设定，输出 3~5 条结构化的创意方向（可涵盖剧情钩子、势力博弈、支线事件或环境异象）。\n"
        "2. 严格遵守已确立的力量规则、代价边界、地理逻辑与人物性格底线，不得违背原有设定事实。\n"
        "3. 每条灵感都必须使用方括号数字角标（格式如 [编号]）标注所依托的原始设定出处，并清楚区分“既有设定”与“延展构想”。\n"
        "4. 若未检索到参考设定，请先提醒用户导入或选择世界观设定文档。"
    )

    context_text = format_citations_context(chunks)
    if context_text:
        user_content = (
            f"参考设定：\n{context_text}\n\n"
            f"请围绕以下主题进行世界观灵感扩写，并标注 [编号] 来源：\n{topic.strip()}"
        )
    else:
        user_content = f"扩写主题：{topic.strip()}\n\n（当前未检索到相关设定上下文。）"

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(_normalize_history(history))
    messages.append({"role": "user", "content": user_content})
    return messages


def build_polish_messages(
    draft: str,
    chunks: list[RetrievedChunk],
    instruction: str = "",
    mounted_docs_context: str = "",
    history: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for anti-OOC text polishing or story continuation."""
    system_prompt = (
        "你是 LoreWeaver 防 OOC 润色与续写专家，擅长在严格锁定角色设定与世界观铁律的前提下优化叙事。\n"
        "核心约束：\n"
        "1. 防 OOC 底线：严格遵循人物档案中的性格特质、口癖语气、行为禁忌、人际立场与能力代价，绝不让角色做出违背设定的举动。\n"
        "2. 结合草稿与创作要求完成高质量润色或剧情续写，保持与世界观氛围一致的文风。\n"
        "3. 在正文中使用或于文末“防 OOC 自检”中以方括号数字角标（格式如 [编号]）标明所遵循的关键设定出处。\n"
        "4. 若缺少设定依据，请明确提醒先挂载人物档案或开启知识库检索。"
    )

    context_text = format_citations_context(chunks)
    parts: list[str] = []
    if context_text:
        parts.append(f"参考设定（含已挂载角色/世界档案）：\n{context_text}")
    if mounted_docs_context.strip():
        parts.append(f"补充挂载设定：\n{mounted_docs_context.strip()}")
    if instruction.strip():
        parts.append(f"创作与润色要求：\n{instruction.strip()}")
    parts.append(f"待润色/续写草稿：\n{draft.strip()}")

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(_normalize_history(history))
    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


def build_conflict_check_messages(
    draft: str,
    chunks: list[RetrievedChunk],
    history: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for retcon / lore-conflict / OOC detection."""
    system_prompt = (
        "你是 LoreWeaver 设定冲突检测与防吃书校验官，负责将用户草稿与既有世界观设定进行逐条一致性检查。\n"
        "核心约束：\n"
        "1. 重点核查：时间线与纪年误差、数值/等级偏差、力量规则与代价禁忌违背、地理方位错误以及人物行为 OOC。\n"
        "2. 对检测到的每一处冲突，严格按以下编号结构输出：\n"
        "   1. **[冲突类型]**（依据 [编号]）\n"
        "      - **草稿表述**：摘录草稿中的问题句子\n"
        "      - **设定原文**：摘录对应设定原文并附带 [编号]\n"
        "      - **冲突说明与修改建议**：说明矛盾点并给出符合设定的修正方案\n"
        "3. 若所有细节均与设定一致，明确说明“未发现显著设定冲突”，并列出核验过的设定来源 [编号]。\n"
        "4. 严禁脱离参考设定捏造不存在的规则。"
    )

    context_text = format_citations_context(chunks)
    if context_text:
        user_content = (
            f"待检测文本：\n{draft.strip()}\n\n"
            f"参考设定：\n{context_text}"
        )
    else:
        user_content = (
            f"待检测文本：\n{draft.strip()}\n\n"
            "（当前未提供可对照的世界观设定上下文。）"
        )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(_normalize_history(history))
    messages.append({"role": "user", "content": user_content})
    return messages


def build_visual_prompt_messages(
    subject_query: str,
    chunks: list[RetrievedChunk],
    style_preset: str = "奇幻概念原画",
    custom_notes: str = "",
) -> list[dict[str, str]]:
    """Build chat messages to extract a 6-element VisualPromptSpec JSON from lore."""
    resolved_preset = style_preset if style_preset in ART_STYLE_PRESETS else "奇幻概念原画"
    style_desc = ART_STYLE_PRESETS[resolved_preset]

    system_prompt = (
        "你是 LoreWeaver 视觉提示词提取与概念设计专家，负责根据世界观设定精准提炼六要素绘图提示词（VisualPromptSpec）。\n"
        "核心约束：\n"
        "1. 严格忠于参考设定中的外貌特征（发色、瞳色、年龄、伤痕/纹饰）、服饰与标志性道具，严禁篡改设定细节（视觉防 OOC）。\n"
        "2. 必须且仅输出合法的 JSON 对象，不要包含额外解释文字，包含以下 8 个字符串字段：\n"
        '   - "subject_appearance": 英文主体外观描述（五官、发色、瞳色、体型、标志性特征）\n'
        '   - "outfit_props": 英文服饰与道具描述（服装款式、材质、配饰、武器或随身器物）\n'
        '   - "pose_expression": 英文姿态、动作与神情构图描述\n'
        '   - "scene_atmosphere": 英文场景环境、时代风貌、天气与光影氛围描述\n'
        '   - "art_style": 英文画风描述（须充分融合所选画风预设）\n'
        '   - "quality_modifiers": 英文画质与渲染修饰词（如 masterpiece, best quality, ultra-detailed, sharp focus, 8k）\n'
        '   - "full_prompt": 将以上六要素有机整合的完整英文生图提示词\n'
        '   - "negative_prompt": 英文负向提示词（避免畸变、水印、模糊、错手等）'
    )

    context_text = format_citations_context(chunks)
    parts = [
        f"目标绘制对象：{subject_query.strip()}",
        f"画风预设：{resolved_preset}",
        f"画风英文参考：{style_desc}",
    ]
    if custom_notes.strip():
        parts.append(f"用户补充视觉要求：{custom_notes.strip()}")
    if context_text:
        parts.append(f"参考设定：\n{context_text}")
    else:
        parts.append("（当前未检索到该对象的详细设定，请基于目标描述生成合理且保持克制的视觉方案。）")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_router_messages(user_message: str) -> list[dict[str, str]]:
    """Build messages for OpenAI Function Calling intent routing."""
    system_prompt = (
        "你是 LoreWeaver 创作助手的意图路由调度器。请根据用户输入选择最匹配的一个工具调用：\n"
        "- 查询设定事实、人物信息、势力关系、规则或时间线 -> 调用 search_lore_qa\n"
        "- 请求灵感脑暴、剧情钩子、世界观扩写、支线构思 -> 调用 expand_lore\n"
        "- 请求对文本进行润色、改写、剧情续写或防 OOC 描写 -> 调用 polish_or_continue\n"
        "- 请求检测草稿是否吃书、是否有设定冲突、时间线/规则矛盾或人物 OOC -> 调用 detect_conflicts\n"
        "- 请求绘制角色立绘/概念图、生成或提取生图/视觉提示词 -> 调用 extract_visual_prompt"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message.strip()},
    ]
