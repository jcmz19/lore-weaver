"""Two-stage OC / Scene concept art studio and visual asset gallery."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import ART_STYLE_PRESETS
from src.models import ProjectRecord, VisualPromptSpec
from ui.common import LoreServices, format_timestamp, render_citations_expander

_IMAGE_SIZE_OPTIONS: list[str] = ["1024x1024", "768x1024", "1024x768"]
_STUDIO_CITATIONS_KEY = "lore_studio_citations"
_STUDIO_LAST_ASSET_KEY = "lore_studio_last_asset"
_STUDIO_ENTITY_KEY = "lore_studio_entity_name"
_STUDIO_STYLE_KEY = "lore_studio_style_preset"


def _sync_spec_to_session(
    spec: VisualPromptSpec,
    entity_name: str,
    style_preset: str,
    citations: list,
) -> None:
    """Write extracted VisualPromptSpec values into editable Streamlit widget keys."""
    st.session_state["studio_subject_appearance"] = spec.subject_appearance
    st.session_state["studio_outfit_props"] = spec.outfit_props
    st.session_state["studio_pose_expression"] = spec.pose_expression
    st.session_state["studio_scene_atmosphere"] = spec.scene_atmosphere
    st.session_state["studio_art_style"] = spec.art_style
    st.session_state["studio_quality_modifiers"] = spec.quality_modifiers
    st.session_state["studio_full_prompt"] = spec.full_prompt
    st.session_state["studio_negative_prompt"] = spec.negative_prompt
    st.session_state[_STUDIO_ENTITY_KEY] = entity_name
    st.session_state[_STUDIO_STYLE_KEY] = style_preset
    st.session_state[_STUDIO_CITATIONS_KEY] = citations


def _read_spec_from_session() -> VisualPromptSpec:
    """Build a VisualPromptSpec from current editable session_state fields."""
    return VisualPromptSpec(
        subject_appearance=str(st.session_state.get("studio_subject_appearance", "")).strip(),
        outfit_props=str(st.session_state.get("studio_outfit_props", "")).strip(),
        pose_expression=str(st.session_state.get("studio_pose_expression", "")).strip(),
        scene_atmosphere=str(st.session_state.get("studio_scene_atmosphere", "")).strip(),
        art_style=str(st.session_state.get("studio_art_style", "")).strip(),
        quality_modifiers=str(
            st.session_state.get(
                "studio_quality_modifiers",
                "masterpiece, best quality, ultra-detailed, sharp focus, 8k",
            )
        ).strip(),
        full_prompt=str(st.session_state.get("studio_full_prompt", "")).strip(),
        negative_prompt=str(
            st.session_state.get(
                "studio_negative_prompt",
                "lowres, bad anatomy, bad hands, blurry, watermark, text, signature, extra limbs, deformed, cropped",
            )
        ).strip(),
    )


def render_studio_page(services: LoreServices, project: ProjectRecord) -> None:
    """Render the two-stage OC / Scene concept art studio and gallery."""
    st.markdown(
        f"""
        <div class="lw-header-card">
            <h2 style="margin:0 0 0.25rem 0;">🎨 OC/场景原型图工坊 · {project.name}</h2>
            <div class="lw-muted">两阶段视觉防 OOC 工作流：先从设定文档提炼可编辑六要素英文 Prompt，再生成高清概念原型图并入库管理。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    docs = services.db.list_documents(project.id)
    # Prioritize 人物 OC and 地理环境 documents at the top of the picker
    priority_order = {"人物 OC": 0, "地理环境": 1, "势力阵营": 2, "力量规则": 3, "历史时间线": 4}
    sorted_docs = sorted(docs, key=lambda d: (priority_order.get(d.category, 9), d.title))

    source_options = ["__custom__"] + [d.id for d in sorted_docs]
    doc_by_id = {d.id: d for d in sorted_docs}

    def _fmt_source(opt: str) -> str:
        if opt == "__custom__":
            return "✏️ 自定义角色 / 场景描述"
        d = doc_by_id[opt]
        return f"[{d.category}] {d.title}"

    # ------------------------------------------------------------------
    # Stage 1: Extract 6-element VisualPromptSpec
    # ------------------------------------------------------------------
    st.markdown("### 1️⃣ 阶段一：提炼六要素视觉 Prompt")

    s1_col1, s1_col2 = st.columns([1.6, 1.4])
    with s1_col1:
        default_idx = 1 if sorted_docs else 0
        chosen_source = st.selectbox(
            "选择设定档案来源",
            options=source_options,
            index=default_idx,
            format_func=_fmt_source,
            key=f"studio_source_doc_{project.id}",
        )
        if chosen_source == "__custom__":
            subject_name = st.text_input(
                "绘制主体 / 角色或场景名称",
                value=st.session_state.get("studio_custom_subject", ""),
                placeholder="例如：林清禾在钟鸣港拾音钟表铺中调试青雀音叉",
                key="studio_custom_subject",
            )
            mounted_doc_ids: list[str] | None = None
        else:
            chosen_doc = doc_by_id[chosen_source]
            subject_name = st.text_input(
                "绘制主体 / 实体名称",
                value=chosen_doc.title,
                key=f"studio_doc_subject_{chosen_doc.id}",
            )
            mounted_doc_ids = [chosen_doc.id]

    with s1_col2:
        preset_names = list(ART_STYLE_PRESETS.keys())
        chosen_style = st.selectbox(
            "画风预设",
            options=preset_names,
            index=0,
            key="studio_style_select",
        )
        st.caption(f"预设风格词：`{ART_STYLE_PRESETS[chosen_style]}`")

    custom_notes = st.text_area(
        "补充视觉要求（可选：镜头构图、光影、动作细节等）",
        placeholder="例如：半身立绘、黄昏逆光、手持青雀音叉、蒸汽朋克钟表工作台背景",
        height=72,
        key="studio_custom_notes",
    )

    if st.button(
        "✨ 提炼六要素视觉 Prompt",
        type="primary",
        key="studio_extract_prompt_btn",
    ):
        cleaned_subject = subject_name.strip()
        if not cleaned_subject:
            st.warning("请先选择设定文档或输入需要绘制的主体名称。")
        else:
            try:
                with st.spinner("正在检索设定并提炼六要素结构化英文 Prompt..."):
                    spec, citations = services.image_studio.build_prompt_spec(
                        project_id=project.id,
                        subject_name=cleaned_subject,
                        style_preset=chosen_style,
                        mounted_doc_ids=mounted_doc_ids,
                        custom_notes=custom_notes.strip(),
                    )
                _sync_spec_to_session(
                    spec=spec,
                    entity_name=cleaned_subject,
                    style_preset=chosen_style,
                    citations=citations,
                )
                st.toast("六要素视觉 Prompt 提炼完成，可按需微调后生图！", icon="✨")
            except Exception as exc:
                st.error(f"视觉 Prompt 提炼失败：{exc}")

    # Editable 6-element specification panel
    has_spec = bool(st.session_state.get("studio_full_prompt") or st.session_state.get("studio_subject_appearance"))
    if has_spec:
        with st.container(border=True):
            st.markdown("#### 🎛️ 可编辑六要素结构化提示词")
            c_left, c_right = st.columns(2)
            with c_left:
                st.text_area(
                    "① 主体外观 (subject_appearance)",
                    height=80,
                    key="studio_subject_appearance",
                )
                st.text_area(
                    "② 服饰与道具 (outfit_props)",
                    height=80,
                    key="studio_outfit_props",
                )
                st.text_area(
                    "③ 姿态与神情 (pose_expression)",
                    height=80,
                    key="studio_pose_expression",
                )
            with c_right:
                st.text_area(
                    "④ 场景与氛围 (scene_atmosphere)",
                    height=80,
                    key="studio_scene_atmosphere",
                )
                st.text_area(
                    "⑤ 画风描述 (art_style)",
                    height=80,
                    key="studio_art_style",
                )
                st.text_area(
                    "⑥ 画质修饰 (quality_modifiers)",
                    height=80,
                    key="studio_quality_modifiers",
                )

            if st.button("🔄 将六要素重新拼装为完整 Prompt", key="studio_recompose_btn"):
                recomposed = _read_spec_from_session().compose_full_prompt()
                st.session_state["studio_full_prompt"] = recomposed
                st.toast("已根据六要素重新拼装完整 Prompt", icon="🔄")
                st.rerun()

            st.text_area(
                "完整正向提示词 (full_prompt)",
                height=100,
                key="studio_full_prompt",
            )
            st.text_area(
                "负向提示词 (negative_prompt)",
                height=70,
                key="studio_negative_prompt",
            )

            spec_citations = st.session_state.get(_STUDIO_CITATIONS_KEY) or []
            if spec_citations:
                render_citations_expander(
                    spec_citations,
                    label_prefix="📖 查看视觉提炼所依据的设定原文",
                )

        # ------------------------------------------------------------------
        # Stage 2: Generate & Save Concept Image
        # ------------------------------------------------------------------
        st.markdown("### 2️⃣ 阶段二：生成概念原型图")
        g_col1, g_col2, g_col3 = st.columns([1.2, 1.8, 1.4])
        with g_col1:
            image_size = st.selectbox(
                "画幅尺寸",
                options=_IMAGE_SIZE_OPTIONS,
                index=0,
                key="studio_image_size",
            )
        with g_col2:
            mode_desc = "Mock 离线概念卡渲染" if services.api_client.is_mock else services.config.image_model
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            st.caption(f"当前生图引擎：`{mode_desc}`")
        with g_col3:
            st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
            gen_clicked = st.button(
                "🎨 生成概念原型图",
                type="primary",
                width="stretch",
                key="studio_generate_btn",
            )

        if gen_clicked:
            try:
                updated_spec = _read_spec_from_session()
                entity_label = (
                    str(st.session_state.get(_STUDIO_ENTITY_KEY) or "").strip()
                    or subject_name.strip()
                    or "未命名概念图"
                )
                style_label = str(st.session_state.get(_STUDIO_STYLE_KEY) or chosen_style)
                with st.spinner("正在渲染概念原型图并保存至资产库..."):
                    asset = services.image_studio.generate_and_save(
                        project_id=project.id,
                        entity_name=entity_label,
                        prompt_spec=updated_spec,
                        style_preset=style_label,
                        image_size=image_size,
                    )
                st.session_state[_STUDIO_LAST_ASSET_KEY] = asset.id
                st.toast(f"概念原型图生成成功：{asset.entity_name}", icon="🎨")
            except Exception as exc:
                st.error(f"概念原型图生成失败：{exc}")

        # Display latest generated asset immediately
        last_asset_id = st.session_state.get(_STUDIO_LAST_ASSET_KEY)
        if last_asset_id:
            last_asset = services.db.get_image_asset(last_asset_id)
            if last_asset is not None and last_asset.project_id == project.id:
                img_file = Path(last_asset.image_path)
                if img_file.exists():
                    st.success(f"最新生成结果：**{last_asset.entity_name}**（{last_asset.style_preset} · {last_asset.image_size}）")
                    prev_col1, prev_col2 = st.columns([1.4, 1.6])
                    with prev_col1:
                        st.image(str(img_file), width="stretch")
                    with prev_col2:
                        st.markdown(f"**实体名称**：{last_asset.entity_name}")
                        st.markdown(f"**画风预设**：{last_asset.style_preset}")
                        st.markdown(f"**尺寸 / 模型**：`{last_asset.image_size}` ｜ `{last_asset.model_name}`")
                        st.markdown(f"**生成模式**：{'离线 Mock 渲染' if last_asset.used_mock else '云端文生图 API'}")
                        st.markdown(f"**生成时间**：{format_timestamp(last_asset.created_at)}")
                        st.download_button(
                            "⬇️ 下载 PNG 原型图",
                            data=img_file.read_bytes(),
                            file_name=img_file.name,
                            mime="image/png",
                            width="stretch",
                            key=f"studio_dl_latest_{last_asset.id}",
                        )
    else:
        st.info("请先在阶段一选择角色/场景并点击 **✨ 提炼六要素视觉 Prompt**，提炼完成后即可微调并进入阶段二生图。")

    # ------------------------------------------------------------------
    # Visual Gallery
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("### 🖼️ 视觉原型图资产画廊")
    gallery = services.image_studio.list_gallery(project.id, limit=50)
    if not gallery:
        st.caption("当前项目尚未生成任何概念原型图。")
        return

    cols_per_row = 3
    for row_start in range(0, len(gallery), cols_per_row):
        row_items = gallery[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, asset in zip(cols, row_items):
            with col:
                with st.container(border=True):
                    img_path = Path(asset.image_path)
                    if img_path.exists():
                        st.image(str(img_path), width="stretch")
                    else:
                        st.warning("本地图片文件已丢失")

                    st.markdown(f"**{asset.entity_name}**")
                    st.caption(
                        f"{asset.style_preset} · `{asset.image_size}` · "
                        f"{'Mock' if asset.used_mock else 'API'}"
                    )
                    st.caption(f"时间：{format_timestamp(asset.created_at)}")

                    with st.expander("📝 查看 Prompt 明细", expanded=False):
                        st.code(asset.prompt or "", language="text")
                        if asset.negative_prompt:
                            st.caption(f"负向词：{asset.negative_prompt}")

                    act_c1, act_c2 = st.columns(2)
                    with act_c1:
                        if img_path.exists():
                            st.download_button(
                                "⬇️ 下载",
                                data=img_path.read_bytes(),
                                file_name=img_path.name,
                                mime="image/png",
                                width="stretch",
                                key=f"gallery_dl_{asset.id}",
                            )
                    with act_c2:
                        if st.button(
                            "🗑️ 删除",
                            width="stretch",
                            key=f"gallery_del_{asset.id}",
                        ):
                            services.image_studio.delete_asset(asset.id)
                            if st.session_state.get(_STUDIO_LAST_ASSET_KEY) == asset.id:
                                st.session_state.pop(_STUDIO_LAST_ASSET_KEY, None)
                            st.toast(f"已删除原型图：{asset.entity_name}", icon="🗑️")
                            st.rerun()
