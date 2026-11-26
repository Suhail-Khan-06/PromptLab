"""PromptLab Streamlit entry point. Launch with `promptlab ui` (or `streamlit run` on this file with PROMPTLAB_ROOT set)."""

from pathlib import Path

import streamlit as st

from promptlab.ui import common

st.set_page_config(page_title="PromptLab", page_icon=":material/science:", layout="wide")

HERE = Path(__file__).resolve().parent
pages = [
    st.Page(str(HERE / "views" / "playground.py"), title="Prompt Playground", icon=":material/chat:", default=True),
    st.Page(str(HERE / "views" / "runner_page.py"), title="Experiment Runner", icon=":material/play_circle:"),
    st.Page(str(HERE / "views" / "dashboard.py"), title="Evaluation Dashboard", icon=":material/monitoring:"),
    st.Page(str(HERE / "views" / "guardrail_lab.py"), title="Guardrail Lab", icon=":material/shield:"),
]
common.sidebar()
st.navigation(pages).run()
