"""Knowledge base management, document upload, chunk inspector, and retrieval sandbox."""

from __future__ import annotations

import streamlit as st

from src.config import LORE_CATEGORIES
from src.models import DocumentRecord, ProjectRecord
from src.rag.parser import parse_uploaded_bytes
from ui.common import LoreServices, format_timestamp

_KB_FLASH_KEY = "lore_kb_flash_message"


def render_kb_page(services: LoreServices, project: ProjectRecord) -> None:
    """Render the Lore Knowledge Base page."""
    st.markdown(
        f"""
        <div class="lw-header-card">
            <h2 style="margin:0 0 0.25rem 0;">📚 设定资料库 · {project.name}</h2>
            <div class="lw-muted">支持 Markdown / TXT / Word (.docx) 设定文档解析、标题层级切片与 ChromaDB + BM25 混合索引。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    flash_msg = st.session_state.pop(_KB_FLASH_KEY, None)
    if flash_msg:
        st.success(flash_msg)

    docs = services.db.list_documents(project.id)
    all_chunks = services.db.list_chunks(project.id)
    total_chars = sum(doc.char_count or len(doc.content or "") for doc in docs)
    covered_categories = sorted({doc.category for doc in docs if doc.category})

    # Metrics bar
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("文档总数", f"{len(docs)} 篇")
    m2.metric("知识切片数", f"{len(all_chunks)} 条")
    m3.metric("设定总字数", f"{total_chars:,} 字")
    m4.metric("覆盖分类", f"{len(covered_categories)} / {len(LORE_CATEGORIES)}")

    # One-click sample world import banner
    st.divider()
    col_sample_info, col_sample_btn = st.columns([3, 1.5])
    with col_sample_info:
        st.markdown("#### 🌟 快速体验示例世界观：《悬铃群岛：余响纪年》")
        st.caption(
            "内置 6 份高质量设定文档（人物 OC、势力阵营、地理环境、力量规则、历史时间线），支持幂等重复导入。"
        )
    with col_sample_btn:
        if st.button(
            "🚀 一键导入示例世界观（悬铃群岛）",
            type="primary",
            width="stretch",
            key="kb_import_sample_btn",
        ):
            try:
                with st.spinner("正在解析、切片并构建混合检索索引..."):
                    imported = services.vector_store.import_sample_world(project.id)
                total_imported_chunks = sum(d.chunk_count for d in imported)
                msg = f"已成功导入/更新 {len(imported)} 份示例设定文档，共建立 {total_imported_chunks} 个知识切片！"
                st.toast(msg, icon="🚀")
                st.session_state[_KB_FLASH_KEY] = msg
                st.rerun()
            except Exception as exc:
                st.error(f"导入示例世界观失败：{exc}")

    st.divider()

    # Upload + Document Inspector / Retrieval Sandbox sub-views (persisted across reruns)
    kb_subview = st.radio(
        "资料库子视图",
        options=["📂 文档与切片浏览", "📤 上传设定文档", "🔍 混合检索与原文溯源测试"],
        horizontal=True,
        label_visibility="collapsed",
        key="kb_active_subview",
    )

    # ------------------------------------------------------------------
    # Sub-view 1: Document & Chunk Inspector
    # ------------------------------------------------------------------
    if kb_subview == "📂 文档与切片浏览":
        filter_col1, filter_col2 = st.columns([1.2, 2])
        with filter_col1:
            selected_cat = st.selectbox(
                "按设定分类筛选",
                options=["全部分类"] + LORE_CATEGORIES,
                key="kb_filter_category",
            )
        with filter_col2:
            keyword_filter = st.text_input(
                "按标题或文件名过滤",
                placeholder="输入关键词筛选文档...",
                key="kb_filter_keyword",
            ).strip().lower()

        filtered_docs = [
            doc
            for doc in docs
            if (selected_cat == "全部分类" or doc.category == selected_cat)
            and (
                not keyword_filter
                or keyword_filter in doc.title.lower()
                or keyword_filter in doc.source_filename.lower()
            )
        ]

        if not filtered_docs:
            st.info(
                "当前筛选条件下暂无设定文档。点击上方 **🚀 一键导入示例世界观（悬铃群岛）** 或切换到 **📤 上传设定文档** 添加资料。"
            )
        else:
            chunks_by_doc: dict[str, list] = {}
            for chunk in all_chunks:
                chunks_by_doc.setdefault(chunk.doc_id, []).append(chunk)

            for doc in filtered_docs:
                doc_chunks = chunks_by_doc.get(doc.id, [])
                with st.container(border=True):
                    top_left, top_right = st.columns([5, 1])
                    with top_left:
                        st.markdown(
                            f"**{doc.title}** &nbsp; "
                            f"<span class='lw-badge'>{doc.category}</span>",
                            unsafe_allow_html=True,
                        )
                        source_label = doc.source_filename or "手动/上传文档"
                        st.caption(
                            f"源文件：`{source_label}` ｜ 字数：{doc.char_count:,} ｜ "
                            f"切片数：{len(doc_chunks)} ｜ 更新时间：{format_timestamp(doc.updated_at)}"
                        )
                    with top_right:
                        if st.button(
                            "🗑️ 删除",
                            key=f"kb_del_doc_{doc.id}",
                            width="stretch",
                        ):
                            services.vector_store.delete_document(project.id, doc.id)
                            st.toast(f"已删除文档：{doc.title}", icon="🗑️")
                            st.rerun()

                    with st.expander(f"📄 查看文档切片明细（{len(doc_chunks)} 条）", expanded=False):
                        if not doc_chunks:
                            st.caption("该文档暂无切片记录。")
                        for ch in doc_chunks:
                            section_label = ch.section_path or "正文"
                            st.markdown(
                                f"**切片 #{ch.chunk_index}** · `{section_label}` "
                                f"<span class='lw-muted'>（{len(ch.text)} 字）</span>",
                                unsafe_allow_html=True,
                            )
                            preview = ch.text.strip()
                            st.text(preview[:500] + ("…" if len(preview) > 500 else ""))
                            if ch.chunk_index < len(doc_chunks) - 1:
                                st.divider()

    # ------------------------------------------------------------------
    # Sub-view 2: Upload Section
    # ------------------------------------------------------------------
    elif kb_subview == "📤 上传设定文档":
        st.markdown("#### 上传自定义世界观设定文档")
        uploaded_file = st.file_uploader(
            "选择本地文件（支持 .md / .txt / .docx）",
            type=["md", "txt", "docx"],
            key="kb_file_uploader",
        )
        up_col1, up_col2 = st.columns(2)
        with up_col1:
            upload_category = st.selectbox(
                "设定分类",
                options=LORE_CATEGORIES,
                key="kb_upload_category",
            )
        with up_col2:
            custom_title = st.text_input(
                "自定义文档标题（可选，留空自动提取）",
                placeholder="例如：主角林清禾扩展档案",
                key="kb_upload_title",
            )

        if st.button(
            "📥 入库并建立索引",
            type="primary",
            disabled=uploaded_file is None,
            key="kb_upload_submit_btn",
        ):
            if uploaded_file is not None:
                try:
                    with st.spinner("正在解析文档并写入 SQLite 与 ChromaDB 索引..."):
                        parsed_title, content = parse_uploaded_bytes(
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                        )
                        if not content.strip():
                            st.warning("解析结果为空，请检查文件内容。")
                        else:
                            final_title = custom_title.strip() or parsed_title
                            doc = DocumentRecord(
                                project_id=project.id,
                                title=final_title,
                                category=upload_category,
                                source_filename=uploaded_file.name,
                                content=content,
                                char_count=len(content),
                            )
                            chunks = services.vector_store.index_document(doc)
                            msg = f"文档《{final_title}》已成功入库，生成 {len(chunks)} 个切片并完成向量+BM25索引。"
                            st.toast(msg, icon="✅")
                            st.session_state[_KB_FLASH_KEY] = msg
                            st.rerun()
                except Exception as exc:
                    st.error(f"文档入库失败：{exc}")

    # ------------------------------------------------------------------
    # Sub-view 3: Retrieval Sandbox
    # ------------------------------------------------------------------
    else:
        st.markdown("#### 🔍 混合检索与原文溯源测试")
        st.caption("对比测试 Hybrid（向量+BM25+RRF）、纯 BM25 与纯 Vector 检索对专有名词与规则条款的召回效果。")

        sb_query = st.text_input(
            "检索查询语句",
            value=st.session_state.get("kb_sandbox_query", ""),
            placeholder="例如：林清禾的青雀音叉频率是多少？静默裂谷有什么禁令？",
            key="kb_sandbox_query_input",
        )
        sb_c1, sb_c2, sb_c3 = st.columns([1.2, 2, 1])
        with sb_c1:
            retrieval_method = st.selectbox(
                "检索策略",
                options=["hybrid", "bm25", "vector"],
                format_func=lambda m: {
                    "hybrid": "hybrid（向量 + BM25 + RRF）",
                    "bm25": "bm25（jieba + 二元组关键词）",
                    "vector": "vector（ChromaDB 语义向量）",
                }[m],
                key="kb_sandbox_method",
            )
        with sb_c2:
            sandbox_cats = st.multiselect(
                "限定设定分类（留空不限）",
                options=LORE_CATEGORIES,
                key="kb_sandbox_cats",
            )
        with sb_c3:
            sandbox_topk = st.slider(
                "Top-K 数量",
                min_value=1,
                max_value=10,
                value=min(max(1, int(services.config.top_k)), 10),
                key="kb_sandbox_topk",
            )

        if st.button("🔍 执行检索", type="primary", key="kb_sandbox_run_btn"):
            if not sb_query.strip():
                st.warning("请输入检索查询语句。")
            else:
                st.session_state["kb_sandbox_query"] = sb_query.strip()
                with st.spinner("正在执行检索..."):
                    results = services.vector_store.search(
                        project_id=project.id,
                        query=sb_query.strip(),
                        method=retrieval_method,
                        top_k=sandbox_topk,
                        categories=sandbox_cats or None,
                    )
                st.session_state["kb_sandbox_results"] = results

        results = st.session_state.get("kb_sandbox_results")
        if results is not None:
            if not results:
                st.warning("未检索到匹配的设定片段，请先导入文档或放宽分类过滤条件。")
            else:
                st.markdown(f"共命中 **{len(results)}** 条相关设定片段：")
                for item in results:
                    vec_str = f"{item.vector_score:.4f}" if item.vector_score is not None else "—"
                    bm25_str = f"{item.bm25_score:.4f}" if item.bm25_score is not None else "—"
                    with st.container(border=True):
                        st.markdown(
                            f"**Rank #{item.rank}** · 《{item.doc_title}》 "
                            f"<span class='lw-badge'>{item.category}</span> "
                            f"<span class='lw-badge'>{item.source_method}</span>",
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            f"章节路径：`{item.section_path or '正文'}` ｜ "
                            f"综合分 (RRF/Score)：`{item.score:.4f}` ｜ "
                            f"Vector：`{vec_str}` ｜ BM25：`{bm25_str}`"
                        )
                        st.markdown(item.text)
