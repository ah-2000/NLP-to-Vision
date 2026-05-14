"""Reusable clip viewer component."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import streamlit as st

from src.storage import SearchHit


def render_hit(hit: SearchHit) -> None:
    st.caption(
        f"**cam:** {hit.camera_id}   "
        f"**time:** {datetime.fromtimestamp(hit.timestamp):%Y-%m-%d %H:%M:%S}   "
        f"**score:** {hit.score:.3f}"
    )
    if hit.clip_path and Path(hit.clip_path).exists():
        st.video(hit.clip_path)
    else:
        st.write("_(clip file missing)_")
