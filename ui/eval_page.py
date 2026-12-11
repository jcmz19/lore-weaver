"""Automated 3-baseline evaluation dashboard and project history browser."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.agent.prompts import MODE_LABELS
from src.models import ProjectRecord
from ui.common import LoreServices, format_timestamp, render_citations_expander

_METHOD_LABELS: dict[str, str] = {
    "no_rag": "无 RAG 基线 (no_rag)",
    "bm25_rag": "仅 BM25 检索 RAG (bm25_rag)",
    "hybrid_agent": "混合检索 RAG + Agent (hybrid_agent)",
}

_TASK_TYPE_LABELS: dict[str, str] = {
    "qa": "设定事实问答 (qa)",
    "anti_ooc": "防 OOC 约束 (anti_ooc)",
    "conflict_check": "防吃书冲突检测 (conflict_check)",
}


def _build_kpi_dataframe(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in summaries:
        method_key = str(item.get("method_name", ""))
        display_name = _METHOD_LABELS.get(method_key, method_key)
        rows.append(
            {
                "评测方案": display_name,
                "题数": int(item.get("total_questions", 0)),
                "Doc Hit@K": f"{float(item.get('doc_hit_at_k', 0.0)) * 100:.1f}%",
                "MRR": f"{float(item.get('mrr', 0.0)):.3f}",
                "关键词召回率": f"{float(item.get('keyword_recall', 0.0)) * 100:.1f}%",
                "防 OOC 通过率": f"{float(item.get('anti_ooc_pass_rate', 0.0)) * 100:.1f}%",
                "冲突检出率": f"{float(item.get('conflict_detection_rate', 0.0)) * 100:.1f}%",
                "引用溯源率": f"{float(item.get('citation_rate', 0.0)) * 100:.1f}%",
                "平均耗时 (ms)": round(float(item.get("avg_latency_ms", 0.0)), 1),
            }
        )
    return pd.DataFrame(rows)


def render_eval_page(services: LoreServices, project: ProjectRecord) -> None:
    """Render the Evaluation Benchmark & History page."""
    st.markdown(
        f"""
        <div class="lw-header-card">
            <h2 style="margin:0 0 0.25rem 0;">📊 评测与历史记录 · {project.name}</h2>
            <div class="lw-muted">在隔离评测环境中一键对比无 RAG、纯 BM25 与混合检索 RAG+Agent 三大基线，并集中查阅会话与图像资产历史。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    eval_subview = st.radio(
        "评测与历史子视图",
        options=["📈 自动化对比评测", "🗂️ 会话与资产历史"],
        horizontal=True,
        label_visibility="collapsed",
        key="eval_active_subview",
    )

    # ------------------------------------------------------------------
    # Sub-view 1: Automated 3-Baseline Benchmark
    # ------------------------------------------------------------------
    if eval_subview == "📈 自动化对比评测":
        # Preview eval_dataset.json
        dataset_items = []
        try:
            dataset_items = services.benchmark_runner.load_dataset()
        except Exception as exc:
            st.warning(f"未能加载评测集：{exc}")

        if dataset_items:
            task_counts: dict[str, int] = {}
            for q in dataset_items:
                task_counts[q.task_type] = task_counts.get(q.task_type, 0) + 1
            breakdown = " ｜ ".join(
                f"{_TASK_TYPE_LABELS.get(k, k)}：{v} 题" for k, v in task_counts.items()
            )
            with st.expander(
                f"📋 评测集预览：`sample_world/eval_dataset.json`（共 {len(dataset_items)} 题）",
                expanded=False,
            ):
                st.caption(breakdown)
                preview_rows = [
                    {
                        "题号": q.id,
                        "任务类型": q.task_type,
                        "分类": q.category,
                        "问题 / 待校验草稿": q.question[:90] + ("…" if len(q.question) > 90 else ""),
                        "参考文档": ", ".join(q.reference_docs),
                        "核心关键词": ", ".join(q.expected_keywords[:4]),
                    }
                    for q in dataset_items
                ]
                st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)

        # Run benchmark controls
        ctrl_col1, ctrl_col2 = st.columns([1.2, 2.2])
        with ctrl_col1:
            eval_top_k = st.slider(
                "检索 Top-K 设置",
                min_value=1,
                max_value=10,
                value=min(max(1, int(services.config.top_k)), 10),
                key="eval_top_k_slider",
            )
        with ctrl_col2:
            st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
            run_clicked = st.button(
                "🧪 一键运行三基线对比评测",
                type="primary",
                width="stretch",
                key="eval_run_benchmark_btn",
            )

        if run_clicked:
            progress_bar = st.progress(0.0)
            status_box = st.empty()

            def _on_progress(current: int, total: int, message: str) -> None:
                ratio = min(max(current / max(total, 1), 0.0), 1.0)
                progress_bar.progress(ratio)
                status_box.caption(f"进度 {current}/{total}：{message}")

            try:
                report = services.benchmark_runner.run(
                    top_k=eval_top_k,
                    progress_callback=_on_progress,
                )
                progress_bar.progress(1.0)
                status_box.empty()
                st.session_state["eval_latest_report"] = report
                st.success(
                    f"三基线对比评测已完成（共 {report.get('total_questions', 0)} 题），报告与对比图已保存！"
                )
            except Exception as exc:
                progress_bar.empty()
                status_box.empty()
                st.error(f"评测运行失败：{exc}")

        # Load latest report automatically if present
        report: dict[str, Any] | None = st.session_state.get("eval_latest_report")
        if report is None:
            try:
                report = services.benchmark_runner.load_latest_report()
            except Exception:
                report = None

        if not report:
            st.info("尚未生成评测报告。点击上方 **🧪 一键运行三基线对比评测** 即可在隔离环境中自动跑完 3 种方案并生成对比图表。")
        else:
            st.divider()
            meta_c1, meta_c2 = st.columns([3, 1.2])
            with meta_c1:
                used_mock = bool(report.get("used_mock", False))
                engine_label = "离线 Mock 模式" if used_mock else "云端 API 模式"
                st.markdown(
                    f"#### 📑 最新评测结果"
                    f" &nbsp; <span class='lw-badge'>{engine_label}</span>",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"评测时间：{format_timestamp(str(report.get('timestamp', '')))} ｜ "
                    f"题目总数：{report.get('total_questions', 0)}"
                )
            with meta_c2:
                json_bytes = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
                st.download_button(
                    "⬇️ 下载评测报告 JSON",
                    data=json_bytes,
                    file_name="latest_eval_report.json",
                    mime="application/json",
                    width="stretch",
                    key="eval_download_json_btn",
                )

            summaries = report.get("summaries") or []
            if summaries:
                kpi_df = _build_kpi_dataframe(summaries)
                st.dataframe(kpi_df, width="stretch", hide_index=True)

            # Render both matplotlib comparison charts
            chart_paths = report.get("chart_paths") or {}
            metrics_chart = Path(str(chart_paths.get("metrics", ""))) if chart_paths.get("metrics") else None
            latency_chart = Path(str(chart_paths.get("latency", ""))) if chart_paths.get("latency") else None

            if (metrics_chart and metrics_chart.exists()) or (latency_chart and latency_chart.exists()):
                st.markdown("#### 📊 可视化对比图表")
                ch_col1, ch_col2 = st.columns([1.45, 1.0])
                with ch_col1:
                    if metrics_chart and metrics_chart.exists():
                        st.image(str(metrics_chart), caption="三大基线核心质量指标对比", width="stretch")
                with ch_col2:
                    if latency_chart and latency_chart.exists():
                        st.image(str(latency_chart), caption="三大基线平均响应耗时对比 (ms)", width="stretch")

            # Expandable per-question comparison details
            if summaries:
                with st.expander("🔎 查看逐题三基线对比明细", expanded=False):
                    # Index per-question details across methods
                    by_question: dict[str, dict[str, dict[str, Any]]] = {}
                    q_order: list[str] = []
                    for summary in summaries:
                        m_name = str(summary.get("method_name", ""))
                        for detail in summary.get("details") or []:
                            qid = str(detail.get("id") or detail.get("question_id") or "")
                            if not qid:
                                continue
                            if qid not in by_question:
                                by_question[qid] = {}
                                q_order.append(qid)
                            by_question[qid][m_name] = detail

                    if not q_order:
                        st.caption("当前报告不包含逐题明细数据。")
                    else:
                        task_filter = st.selectbox(
                            "按任务类型筛选",
                            options=["全部类型", "qa", "anti_ooc", "conflict_check"],
                            key="eval_detail_task_filter",
                        )
                        for qid in q_order:
                            method_entries = by_question[qid]
                            sample_entry = next(iter(method_entries.values()))
                            t_type = str(sample_entry.get("task_type", ""))
                            if task_filter != "全部类型" and t_type != task_filter:
                                continue
                            question_text = str(sample_entry.get("question", ""))
                            with st.container(border=True):
                                st.markdown(
                                    f"**{qid}** <span class='lw-badge'>{t_type}</span> — {question_text}",
                                    unsafe_allow_html=True,
                                )
                                m_cols = st.columns(max(1, len(summaries)))
                                for m_col, summary in zip(m_cols, summaries):
                                    m_name = str(summary.get("method_name", ""))
                                    d = method_entries.get(m_name, {})
                                    with m_col:
                                        st.markdown(f"**{_METHOD_LABELS.get(m_name, m_name)}**")
                                        hit_val = d.get("doc_hit_at_k", d.get("doc_hit", False))
                                        hit = "✅" if hit_val else "❌"
                                        kw_rec = float(d.get("keyword_recall", 0.0) or 0.0) * 100
                                        cited_val = d.get("has_valid_citation", d.get("has_citation", False))
                                        cited = "✅" if cited_val else "❌"
                                        lat = float(d.get("latency_ms", 0.0) or 0.0)
                                        extra_flag = ""
                                        if t_type == "conflict_check":
                                            extra_flag = f" ｜ 冲突检出：{'✅' if d.get('conflict_detected') else '❌'}"
                                        elif t_type == "anti_ooc":
                                            extra_flag = f" ｜ 防OOC：{'✅' if d.get('anti_ooc_passed') else '❌'}"
                                        st.caption(
                                            f"文档命中：{hit} ｜ 关键词：{kw_rec:.0f}% ｜ 引用：{cited}{extra_flag} ｜ {lat:.0f} ms"
                                        )
                                        ans = str(d.get("answer", "")).strip()
                                        st.text(ans[:240] + ("…" if len(ans) > 240 else ""))

    # ------------------------------------------------------------------
    # Sub-view 2: Session & Asset History
    # ------------------------------------------------------------------
    else:
        chat_msgs = services.db.list_chat_messages(project.id, limit=100)
        image_assets = services.db.list_image_assets(project.id, limit=50)
        docs = services.db.list_documents(project.id)

        h1, h2, h3 = st.columns(3)
        h1.metric("已归档对话消息", f"{len(chat_msgs)} 条")
        h2.metric("已生成概念原型图", f"{len(image_assets)} 张")
        h3.metric("当前项目设定文档", f"{len(docs)} 篇")

        st.divider()
        st.markdown("#### 💬 最近对话记录")
        if not chat_msgs:
            st.caption("当前项目暂无对话历史，可在 **💬 智能体创作台** 发起问答或创作辅助。")
        else:
            export_chat = json.dumps(
                [m.model_dump() for m in chat_msgs],
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")
            st.download_button(
                "⬇️ 导出会话历史 JSON",
                data=export_chat,
                file_name=f"chat_history_{project.id[:8]}.json",
                mime="application/json",
                key="history_export_chat_btn",
            )
            for msg in reversed(chat_msgs[-30:]):
                role_icon = "🧑 用户" if msg.role == "user" else "🤖 助手"
                mode_label = MODE_LABELS.get(msg.mode, msg.mode)
                with st.container(border=True):
                    st.caption(
                        f"{role_icon} ｜ 模式：{mode_label} ｜ {format_timestamp(msg.created_at)}"
                    )
                    st.markdown(msg.content[:500] + ("…" if len(msg.content) > 500 else ""))
                    if msg.citations:
                        render_citations_expander(
                            msg.citations,
                            label_prefix="📖 本条回答引用溯源",
                        )

        st.divider()
        st.markdown("#### 🎨 概念原型图生成记录")
        if not image_assets:
            st.caption("当前项目暂无图像资产，可在 **🎨 OC/场景原型图工坊** 提炼 Prompt 并生成原型图。")
        else:
            asset_rows = [
                {
                    "实体名称": a.entity_name,
                    "画风预设": a.style_preset,
                    "尺寸": a.image_size,
                    "模型": a.model_name,
                    "模式": "Mock" if a.used_mock else "API",
                    "生成时间": format_timestamp(a.created_at),
                    "文件路径": a.image_path,
                }
                for a in image_assets
            ]
            st.dataframe(pd.DataFrame(asset_rows), width="stretch", hide_index=True)
