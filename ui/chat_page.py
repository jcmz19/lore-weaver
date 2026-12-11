"""Multi-mode creative Agent workbench with streaming output and numbered citations."""

from __future__ import annotations

import streamlit as st

from src.agent.prompts import MODE_LABELS
from src.config import LORE_CATEGORIES
from src.models import ProjectRecord
from ui.common import LoreServices, format_timestamp, render_citations_expander

_CHAT_MODE_OPTIONS: dict[str, str] = {
    "auto": "🤖 智能自动路由 (Auto)",
    "qa": "📖 资料检索问答 (QA)",
    "expand": "💡 设定灵感扩展 (Expand)",
    "polish": "✍️ 防 OOC 续写润色 (Polish)",
    "conflict_check": "⚠️ 设定冲突检测 (Conflict Check)",
    "visual_prompt": "🎨 视觉 Prompt 提炼 (Visual Prompt)",
}

_QUICK_DEMO_PROMPTS: list[tuple[str, str, str]] = [
    (
        "🔍 设定问答",
        "qa",
        "林清禾的青雀音叉频率与过频副作用是什么？",
    ),
    (
        "⚠️ 冲突检测",
        "conflict_check",
        "检测冲突：发条历410年，林清禾在静默裂谷中同时激发双枚晶核，用音律共鸣术复活了导师周衡。",
    ),
    (
        "✍️ 防 OOC 续写",
        "polish",
        "以林清禾视角续写她与沈岚在白弦露台偶遇的场景",
    ),
    (
        "💡 灵感扩展",
        "expand",
        "设计一位隶属断弦兄弟会的新角色",
    ),
]

_PENDING_PROMPT_KEY = "lore_chat_pending_prompt"


def render_chat_page(services: LoreServices, project: ProjectRecord) -> None:
    """Render the multi-mode LoreWeaver Agent chat workbench."""
    st.markdown(
        f"""
        <div class="lw-header-card">
            <h2 style="margin:0 0 0.25rem 0;">💬 智能体创作台 · {project.name}</h2>
            <div class="lw-muted">支持自动意图路由、原文溯源问答、灵感扩写、防 OOC 续写润色与防吃书设定冲突检测。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    project_docs = services.db.list_documents(project.id)
    if not project_docs:
        st.info("当前项目尚未导入设定文档。建议先在 **📚 设定资料库** 点击「一键导入示例世界观」，再体验带原文溯源的创作辅助。")

    # Top control bar
    ctrl_1, ctrl_2, ctrl_3, ctrl_4 = st.columns([1.4, 1.4, 1.8, 0.8])
    with ctrl_1:
        selected_mode = st.selectbox(
            "创作模式",
            options=list(_CHAT_MODE_OPTIONS.keys()),
            format_func=lambda k: _CHAT_MODE_OPTIONS[k],
            key="chat_mode_selector",
        )
    with ctrl_2:
        selected_categories = st.multiselect(
            "设定分类过滤（可选）",
            options=LORE_CATEGORIES,
            key="chat_category_filter",
        )
    with ctrl_3:
        doc_options = {doc.id: f"[{doc.category}] {doc.title}" for doc in project_docs}
        mounted_doc_ids = st.multiselect(
            "挂载核心设定文档（用于续写防 OOC / 冲突校验）",
            options=list(doc_options.keys()),
            format_func=lambda did: doc_options.get(did, did),
            key=f"chat_mounted_docs_{project.id}",
        )
    with ctrl_4:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ 清空对话", width="stretch", key="chat_clear_btn"):
            services.db.clear_chat_messages(project.id)
            st.toast("已清空当前项目对话历史", icon="🧹")
            st.rerun()

    # Quick demo prompt buttons
    st.caption("⚡ 一键体验典型创作场景：")
    q_cols = st.columns(len(_QUICK_DEMO_PROMPTS))
    for col, (label, demo_mode, demo_text) in zip(q_cols, _QUICK_DEMO_PROMPTS):
        if col.button(label, width="stretch", key=f"chat_quick_{demo_mode}"):
            st.session_state[_PENDING_PROMPT_KEY] = {
                "prompt": demo_text,
                "mode": demo_mode if selected_mode == "auto" else selected_mode,
            }
            st.rerun()

    st.divider()

    # Render persisted chat history
    history = services.db.list_chat_messages(project.id, limit=100)
    for msg in history:
        with st.chat_message(msg.role):
            if msg.role == "assistant":
                mode_label = MODE_LABELS.get(msg.mode, msg.mode)
                st.caption(f"模式：{mode_label} ｜ {format_timestamp(msg.created_at)}")
            st.markdown(msg.content)
            if msg.role == "assistant" and msg.citations:
                render_citations_expander(msg.citations, label_prefix="📖 查看原文引用溯源")

    # Determine incoming prompt (from chat_input or quick demo button)
    user_input = st.chat_input("输入你的世界观问题、草稿冲突检查内容、续写指令或灵感脑暴主题...")
    pending = st.session_state.pop(_PENDING_PROMPT_KEY, None)

    prompt_to_run: str | None = None
    run_mode = selected_mode
    if user_input and user_input.strip():
        prompt_to_run = user_input.strip()
        run_mode = selected_mode
    elif isinstance(pending, dict) and pending.get("prompt"):
        prompt_to_run = str(pending["prompt"]).strip()
        run_mode = str(pending.get("mode") or selected_mode)

    if prompt_to_run:
        with st.chat_message("user"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant"):
            try:
                token_stream, meta = services.orchestrator.run_stream(
                    project_id=project.id,
                    user_message=prompt_to_run,
                    mode=run_mode,
                    categories=selected_categories or None,
                    mounted_doc_ids=mounted_doc_ids or None,
                    save_history=True,
                )
                resolved_mode = str(meta.get("mode", run_mode))
                mode_label = MODE_LABELS.get(resolved_mode, resolved_mode)
                st.caption(f"执行模式：{mode_label}")

                st.write_stream(token_stream)

                latency_ms = float(meta.get("latency_ms", 0.0) or 0.0)
                used_mock = bool(meta.get("used_mock", False))
                engine_tag = "Mock 引擎" if used_mock else services.config.chat_model
                st.caption(f"耗时：{latency_ms:.0f} ms ｜ 推理引擎：{engine_tag}")

                conflicts = meta.get("conflicts") or []
                if resolved_mode == "conflict_check" and conflicts:
                    st.warning(f"共解析出 {len(conflicts)} 处设定冲突/核验项，请对照下方原文溯源逐条修订。")

                visual_spec = meta.get("visual_prompt")
                if resolved_mode == "visual_prompt" and visual_spec is not None:
                    with st.expander("🎨 结构化六要素视觉 Prompt 预览", expanded=True):
                        st.markdown(f"- **主体外观**：{visual_spec.subject_appearance}")
                        st.markdown(f"- **服饰道具**：{visual_spec.outfit_props}")
                        st.markdown(f"- **姿态神情**：{visual_spec.pose_expression}")
                        st.markdown(f"- **场景氛围**：{visual_spec.scene_atmosphere}")
                        st.markdown(f"- **画风描述**：{visual_spec.art_style}")
                        st.markdown(f"- **画质修饰**：{visual_spec.quality_modifiers}")
                        st.code(visual_spec.full_prompt, language="text")

                citations = meta.get("citations") or []
                if citations:
                    render_citations_expander(citations, label_prefix="📖 查看原文引用溯源")
            except Exception as exc:
                st.error(f"智能体执行失败：{exc}")
