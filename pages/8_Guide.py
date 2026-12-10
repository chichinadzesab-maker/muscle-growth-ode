from pathlib import Path

import streamlit as st

from appcommon import sidebar_parameters

st.set_page_config(page_title="Guide", layout="wide")
sidebar_parameters()

guide = Path(__file__).resolve().parent.parent / "GUIDE.md"
if guide.exists():
    st.markdown(guide.read_text(encoding="utf-8"))
else:
    st.error("GUIDE.md was not found next to Home.py.")
