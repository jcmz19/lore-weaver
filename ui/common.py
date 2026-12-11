"""Shared Streamlit service container, sidebar configuration, and UI helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import streamlit as st

from src.agent.orchestrator import LoreAgentOrchestrator
from src.agent.tools import LoreTools
from src.api_client import LoreAPIClient
from src.config import AppConfig
from src.eval.benchmark import BenchmarkRunner
from src.models import ProjectRecord, RetrievedChunk
from src.multimodal.image_gen import ImageStudioService
from src.storage.db import LoreDatabase
from src.storage.vector_store import HybridVectorStore

NAV_PAGES: list[str] = [
    "📚 设定资料库",
    "💬 智能体创作台",
    "🎨 OC/场景原型图工坊",
    "📊 评测与历史记录",
]

_CONFIG_SESSION_KEY = "lore_runtime_config_overrides"
_SERVICES_KEY = "lore_services_instance"
_SERVICES_SIG_KEY = "lore_services_signature"
_ACTIVE_PAGE_KEY = "lore_active_page"
_ACTIVE_PROJECT_KEY = "lore_active_project_id"


@dataclass
class LoreServices:
    """Dependency container wired from the current runtime AppConfig."""

    config: AppConfig
    api_client: LoreAPIClient
    db: LoreDatabase
    vector_store: HybridVectorStore
    tools: LoreTools
    orchestrator: LoreAgentOrchestrator
    image_studio: ImageStudioService
    benchmark_runner: BenchmarkRunner

    def close(self) -> None:
        """Release underlying HTTP client resources cleanly."""
        try:
            self.api_client.close()
        except Exception:
            pass


def build_services(config: AppConfig) -> LoreServices:
    """Instantiate a clean, fully wired LoreServices container for `config`."""
    config.ensure_dirs()
    api_client = LoreAPIClient(config=config)
    db = LoreDatabase(db_path=config.db_path)
    vector_store = HybridVectorStore(config=config, api_client=api_client, db=db)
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
    benchmark_runner = BenchmarkRunner(config=config, api_client=api_client)
    return LoreServices(
        config=config,
        api_client=api_client,
        db=db,
        vector_store=vector_store,
        tools=tools,
        orchestrator=orchestrator,
        image_studio=image_studio,
        benchmark_runner=benchmark_runner,
    )


def _config_signature(config: AppConfig) -> tuple[Any, ...]:
    return (
        config.api_base_url,
        config.api_key,
        config.chat_model,
        config.embedding_model,
        config.image_model,
        bool(config.mock_mode),
        str(config.data_dir),
        str(config.db_path),
        str(config.chroma_dir),
        int(config.chunk_size),
        int(config.chunk_overlap),
        int(config.top_k),
        int(config.rrf_k),
    )


def get_runtime_config() -> AppConfig:
    """Return AppConfig loaded from env with any sidebar session overrides applied."""
    base = AppConfig.from_env()
    overrides = st.session_state.get(_CONFIG_SESSION_KEY)
    if isinstance(overrides, dict) and overrides:
        return base.with_overrides(**overrides)
    return base


def get_or_build_services(config: AppConfig | None = None) -> LoreServices:
    """Return cached LoreServices from session_state, rebuilding cleanly on config change."""
    cfg = config if config is not None else get_runtime_config()
    sig = _config_signature(cfg)
    existing: LoreServices | None = st.session_state.get(_SERVICES_KEY)
    existing_sig = st.session_state.get(_SERVICES_SIG_KEY)

    if existing is not None and existing_sig == sig:
        return existing

    if existing is not None:
        existing.close()

    services = build_services(cfg)
    st.session_state[_SERVICES_KEY] = services
    st.session_state[_SERVICES_SIG_KEY] = sig
    return services


def get_active_page() -> str:
    """Return the currently selected navigation view."""
    page = st.session_state.get(_ACTIVE_PAGE_KEY, NAV_PAGES[0])
    return page if page in NAV_PAGES else NAV_PAGES[0]


def format_timestamp(iso_str: str) -> str:
    """Format an ISO-8601 UTC timestamp into a concise display string."""
    if not iso_str:
        return "-"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return iso_str[:19].replace("T", " ")


def inject_custom_css() -> None:
    """Inject subtle, light/dark-theme-compatible CSS polish."""
    st.markdown(
        """
        <style>
        .lw-header-card {
            padding: 0.9rem 1.15rem;
            border-radius: 0.75rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.08), rgba(14, 165, 233, 0.06));
            margin-bottom: 1rem;
        }
        .lw-badge {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(128, 128, 128, 0.30);
            background: rgba(99, 102, 241, 0.12);
            margin-right: 0.35rem;
        }
        .lw-pill-mock {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .lw-pill-cloud {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(59, 130, 246, 0.16);
            border: 1px solid rgba(59, 130, 246, 0.45);
        }
        .lw-citation-card {
            padding: 0.65rem 0.85rem;
            border-radius: 0.55rem;
            border-left: 3px solid rgba(99, 102, 241, 0.75);
            border-top: 1px solid rgba(128, 128, 128, 0.18);
            border-right: 1px solid rgba(128, 128, 128, 0.18);
            border-bottom: 1px solid rgba(128, 128, 128, 0.18);
            background: rgba(128, 128, 128, 0.05);
            margin-bottom: 0.55rem;
        }
        .lw-muted {
            font-size: 0.84rem;
            opacity: 0.78;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_citations_expander(
    citations: list[RetrievedChunk] | list[dict[str, Any]],
    label_prefix: str = "📖 查看原文引用溯源",
    expanded: bool = False,
) -> None:
    """Render numbered `[1]`, `[2]` citations from either RetrievedChunk or serialized dicts."""
    if not citations:
        return

    with st.expander(f"{label_prefix}（{len(citations)} 条）", expanded=expanded):
        for idx, item in enumerate(citations, start=1):
            if isinstance(item, RetrievedChunk):
                num = idx
                doc_title = item.doc_title or item.doc_id or "未命名文档"
                category = item.category or "未分类"
                section = item.section_path or "正文"
                score = float(item.score)
                method = item.source_method or "hybrid"
                snippet = item.text.strip()
            else:
                num = int(item.get("index", idx))
                doc_title = str(item.get("doc_title") or item.get("doc_id") or "未命名文档")
                category = str(item.get("category") or "未分类")
                section = str(item.get("section_path") or "正文")
                score = float(item.get("score", 0.0) or 0.0)
                method = str(item.get("source_method") or "hybrid")
                snippet = str(item.get("snippet") or item.get("text") or "").strip()

            st.markdown(
                f"**[{num}] 《{doc_title}》** "
                f"`{category}` · `{section}` · "
                f"<span class='lw-muted'>来源: {method} | 相关性: {score:.4f}</span>",
                unsafe_allow_html=True,
            )
            st.caption(snippet[:320] + ("…" if len(snippet) > 320 else ""))
            if idx < len(citations):
                st.divider()


def render_sidebar() -> tuple[LoreServices, ProjectRecord]:
    """Render shared sidebar (header, navigation, project switcher, API config)."""
    base_env_cfg = AppConfig.from_env()
    current_cfg = get_runtime_config()

    with st.sidebar:
        st.markdown("## 🧵 LoreWeaver")
        st.caption("世界观知识管理与辅助创作系统")

        # Mode status pill
        if current_cfg.effective_mock_mode:
            st.markdown(
                "<span class='lw-pill-mock'>🟢 离线 Mock 演示模式</span>",
                unsafe_allow_html=True,
            )
            if not current_cfg.mock_mode and not current_cfg.api_key.strip():
                st.caption("⚠️ 未填写 API Key，已自动回退至离线 Mock 模式。")
        else:
            st.markdown(
                "<span class='lw-pill-cloud'>☁️ 云端 API 模式</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"对话模型：`{current_cfg.chat_model}`")

        st.divider()

        # Navigation
        if _ACTIVE_PAGE_KEY not in st.session_state:
            st.session_state[_ACTIVE_PAGE_KEY] = NAV_PAGES[0]
        selected_page = st.radio(
            "功能导航",
            options=NAV_PAGES,
            index=NAV_PAGES.index(get_active_page()),
            key="sidebar_nav_radio",
        )
        st.session_state[_ACTIVE_PAGE_KEY] = selected_page

        st.divider()

        # Build / fetch services before project queries
        services = get_or_build_services(current_cfg)

        # Project management
        st.markdown("#### 🌍 世界观项目")
        projects = services.db.list_projects()
        if not projects:
            default_proj = services.db.get_or_create_default_project()
            projects = [default_proj]

        project_ids = [p.id for p in projects]
        project_map = {p.id: p for p in projects}
        active_id = st.session_state.get(_ACTIVE_PROJECT_KEY)
        if active_id not in project_map:
            active_id = project_ids[0]
            st.session_state[_ACTIVE_PROJECT_KEY] = active_id

        chosen_project_id = st.selectbox(
            "当前项目",
            options=project_ids,
            index=project_ids.index(active_id),
            format_func=lambda pid: project_map[pid].name,
            key="sidebar_project_select",
        )
        st.session_state[_ACTIVE_PROJECT_KEY] = chosen_project_id
        active_project = project_map[chosen_project_id]

        if active_project.description:
            st.caption(active_project.description)

        with st.expander("➕ 新建世界观项目", expanded=False):
            with st.form("create_project_form", clear_on_submit=True):
                new_proj_name = st.text_input("项目名称", placeholder="例如：星海铁道纪元")
                new_proj_desc = st.text_area(
                    "世界观简介",
                    placeholder="简述核心时代背景、冲突或题材基调",
                    height=70,
                )
                create_submitted = st.form_submit_button("创建并切换", width="stretch")
                if create_submitted:
                    cleaned_name = new_proj_name.strip()
                    if not cleaned_name:
                        st.warning("请输入项目名称。")
                    else:
                        created = services.db.create_project(
                            name=cleaned_name,
                            description=new_proj_desc.strip(),
                        )
                        st.session_state[_ACTIVE_PROJECT_KEY] = created.id
                        st.toast(f"已创建项目：{created.name}", icon="🌍")
                        st.rerun()

        st.divider()

        # API & Model Configuration
        with st.expander("⚙️ API 与模型配置", expanded=False):
            with st.form("api_config_form"):
                mock_mode = st.toggle(
                    "离线 Mock 演示模式",
                    value=bool(current_cfg.mock_mode),
                    help="开启后无需网络和 API Key 即可完整体验 RAG、Agent、生图与评测闭环。",
                )
                api_base_url = st.text_input(
                    "API Base URL",
                    value=current_cfg.api_base_url,
                    placeholder="https://api.siliconflow.cn/v1",
                )
                api_key = st.text_input(
                    "API Key",
                    value=current_cfg.api_key,
                    type="password",
                    placeholder="sk-...",
                )
                chat_model = st.text_input(
                    "对话模型",
                    value=current_cfg.chat_model,
                    placeholder="deepseek-ai/DeepSeek-V3",
                )
                embedding_model = st.text_input(
                    "向量模型",
                    value=current_cfg.embedding_model,
                    placeholder="BAAI/bge-m3",
                )
                image_model = st.text_input(
                    "生图模型",
                    value=current_cfg.image_model,
                    placeholder="black-forest-labs/FLUX.1-schnell",
                    help="支持 black-forest-labs/FLUX.1-schnell 或 Kwai-Kolors/Kolors 等 OpenAI 兼容生图模型。",
                )

                col_apply, col_reset = st.columns(2)
                apply_clicked = col_apply.form_submit_button(
                    "应用配置",
                    type="primary",
                    width="stretch",
                )
                reset_clicked = col_reset.form_submit_button(
                    "重置默认",
                    width="stretch",
                )

                if apply_clicked:
                    st.session_state[_CONFIG_SESSION_KEY] = {
                        "mock_mode": bool(mock_mode),
                        "api_base_url": api_base_url.strip() or "https://api.siliconflow.cn/v1",
                        "api_key": api_key.strip(),
                        "chat_model": chat_model.strip() or "deepseek-ai/DeepSeek-V3",
                        "embedding_model": embedding_model.strip() or "BAAI/bge-m3",
                        "image_model": image_model.strip() or "black-forest-labs/FLUX.1-schnell",
                    }
                    st.toast("配置已更新", icon="✅")
                    st.rerun()

                if reset_clicked:
                    st.session_state[_CONFIG_SESSION_KEY] = {
                        "mock_mode": bool(base_env_cfg.mock_mode),
                        "api_base_url": base_env_cfg.api_base_url,
                        "api_key": base_env_cfg.api_key,
                        "chat_model": base_env_cfg.chat_model,
                        "embedding_model": base_env_cfg.embedding_model,
                        "image_model": base_env_cfg.image_model,
                    }
                    st.toast("已重置为默认环境配置", icon="↩️")
                    st.rerun()

    return services, active_project
