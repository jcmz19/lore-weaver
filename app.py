"""Streamlit entrypoint for LoreWeaver (世界观知识管理与辅助创作系统)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ui.chat_page import render_chat_page
from ui.common import NAV_PAGES, get_active_page, inject_custom_css, render_sidebar
from ui.eval_page import render_eval_page
from ui.kb_page import render_kb_page
from ui.studio_page import render_studio_page


def main() -> None:
    """Configure page layout, render shared sidebar, and dispatch to the active page."""
    st.set_page_config(
        page_title="LoreWeaver · 世界观知识管理与辅助创作系统",
        page_icon="🧵",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    services, active_project = render_sidebar()
    active_page = get_active_page()

    if active_page == NAV_PAGES[0]:
        render_kb_page(services, active_project)
    elif active_page == NAV_PAGES[1]:
        render_chat_page(services, active_project)
    elif active_page == NAV_PAGES[2]:
        render_studio_page(services, active_project)
    else:
        render_eval_page(services, active_project)


if __name__ == "__main__":
    main()
