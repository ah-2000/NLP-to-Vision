"""Streamlit UI for semantic video search."""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Make project root importable when launched via `streamlit run`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import streamlit as st

from config.settings import load_settings
from src.embeddings import ClipEncoder
from src.search import SemanticSearcher
from src.storage import build_vector_store
from src.utils import setup_logging


@st.cache_resource(show_spinner="Loading models and index…")
def bootstrap():
    settings = load_settings()
    setup_logging(settings.logging.level, settings.logging.file)
    encoder = ClipEncoder(
        model_name=settings.embeddings.clip.model,
        pretrained=settings.embeddings.clip.pretrained,
        device=settings.embeddings.clip.device,
    )
    store = build_vector_store(settings.storage)
    searcher = SemanticSearcher(
        encoder=encoder,
        store=store,
        top_k=settings.search.top_k,
        score_threshold=settings.search.score_threshold,
    )
    return settings, searcher


def _open_capture(source):
    if isinstance(source, str) and source.startswith("rtsp://"):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    elif isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    # Keep latency low — the dashboard cares about "now", not buffered history.
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def render_search_tab(settings, searcher) -> None:
    with st.sidebar:
        st.subheader("Search settings")
        top_k = st.slider("Top-K results", 1, 50, settings.search.top_k)
        threshold = st.slider(
            "Score threshold", 0.0, 1.0,
            float(settings.search.score_threshold), step=0.01,
        )

    query = st.text_input(
        "Describe what you're looking for",
        placeholder="e.g. a man in a yellow shirt running",
    )

    if not query:
        st.info("Type a query above to search indexed footage.")
        return

    hits = searcher.query(query, top_k=top_k)
    hits = [h for h in hits if h.score >= threshold]

    if not hits:
        st.warning("No matches above the threshold.")
        return

    cols = st.columns(2)
    for i, hit in enumerate(hits):
        with cols[i % 2]:
            st.caption(
                f"**cam:** {hit.camera_id}   "
                f"**time:** {datetime.fromtimestamp(hit.timestamp):%Y-%m-%d %H:%M:%S}   "
                f"**score:** {hit.score:.3f}"
            )
            if hit.clip_path and Path(hit.clip_path).exists():
                st.video(hit.clip_path)
            else:
                st.write("_(clip file missing)_")


def render_live_tab(settings) -> None:
    enabled_cams = [c for c in settings.cameras if c.enabled]
    if not enabled_cams:
        st.warning("No enabled cameras in config.")
        return

    cam_labels = {c.id: c for c in enabled_cams}
    cam_id = st.selectbox("Camera", list(cam_labels.keys()))
    cam = cam_labels[cam_id]

    running = st.toggle("Live preview", value=False, key="live_running")
    placeholder = st.empty()
    caption = st.empty()

    cap_key = f"live_cap_{cam_id}"

    if not running:
        # Tear down any open capture when the user turns the toggle off.
        cap = st.session_state.pop(cap_key, None)
        if cap is not None:
            cap.release()
        placeholder.info("Toggle “Live preview” to start the camera feed.")
        return

    if cap_key not in st.session_state:
        with st.spinner(f"Connecting to {cam_id}…"):
            cap = _open_capture(cam.source)
            if not cap.isOpened():
                st.error(f"Could not open stream: {cam.source}")
                return
            st.session_state[cap_key] = cap

    cap = st.session_state[cap_key]
    # Drain stale buffered frames so we show "now".
    for _ in range(3):
        cap.grab()
    ok, frame = cap.read()
    if not ok or frame is None:
        placeholder.warning("Lost connection — turn the toggle off and back on to reconnect.")
        return

    placeholder.image(frame[:, :, ::-1], channels="RGB", use_container_width=True)
    caption.caption(f"**{cam_id}** · {datetime.now():%H:%M:%S} · {frame.shape[1]}×{frame.shape[0]}")

    # Pace the refresh and trigger another rerun for the next frame.
    time.sleep(0.1)
    st.rerun()


def main() -> None:
    settings, searcher = bootstrap()

    st.set_page_config(page_title=settings.dashboard.title, layout="wide")
    st.title(settings.dashboard.title)

    search_tab, live_tab = st.tabs(["🔎 Search", "📹 Live preview"])
    with search_tab:
        render_search_tab(settings, searcher)
    with live_tab:
        render_live_tab(settings)


if __name__ == "__main__":
    main()
