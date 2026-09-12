"""Streamlit front end: scanned negatives in, finished positives out."""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import asdict, fields

import numpy as np
import streamlit as st
from PIL import Image

import negative as neg
import vision

st.set_page_config(page_title="Negative Filter", page_icon="🎞", layout="wide")

SLIDERS = (
    # field, label, min, max, step, help
    ("exposure", "Exposure", -0.30, 0.30, 0.01, "Offset in log space, like printing time."),
    ("contrast", "Contrast", 0.80, 1.40, 0.01, "Steepness of the tone curve."),
    ("temperature", "Temperature", -0.50, 0.50, 0.01, "Negative cools, positive warms."),
    ("tint", "Tint", -0.50, 0.50, 0.01, "Negative magenta, positive green."),
    ("saturation", "Saturation", 0.00, 2.00, 0.01, "Inert on black and white frames."),
    (
        "balance_strength",
        "Neutral balance",
        0.00,
        1.00,
        0.01,
        "1.0 fully neutralises the colour. Lower it when a scene is genuinely one "
        "colour -- a sunset or snow -- and the cast belongs to the photograph.",
    ),
)


# ------------------------------------------------------------------ cached work


@st.cache_data(show_spinner=False, max_entries=32)
def analyse(data: bytes, filename: str) -> neg.Negative:
    return neg.analyze(data, filename)


@st.cache_data(show_spinner=False, ttl=15)
def probe(host: str, model: str) -> tuple[bool, str]:
    return vision.probe(host, model)


@st.cache_data(show_spinner=False, max_entries=64)
def refine(_rgb: np.ndarray, cache_key: str, mono: bool, host: str, model: str):
    """Ask the model to judge an already-developed image.

    `_rgb` is underscore-prefixed so Streamlit skips hashing the array; `cache_key`
    carries the identity instead, which keeps a slider drag from re-running a call
    that takes seconds.
    """
    try:
        return vision.judge(_rgb, mono, host=host, model=model), None
    except vision.VisionError as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False, max_entries=16)
def export_png(data: bytes, filename: str, adj_items: tuple, mono: bool) -> bytes:
    """Full-resolution render. Re-decodes, so it only runs when actually exported."""
    negative = analyse(data, filename)
    rgb = neg.develop_full(data, filename, negative, neg.Adjustments(**dict(adj_items)), mono)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


# ----------------------------------------------------------------------- helpers


def seed_state(prefix: str, adj: neg.Adjustments) -> None:
    """Pre-fill the sliders. setdefault means a user's own edits survive reruns."""
    for field, value in asdict(adj).items():
        st.session_state.setdefault(f"{prefix}_{field}", float(value))


def read_state(prefix: str) -> neg.Adjustments:
    return neg.Adjustments(
        **{f.name: st.session_state[f"{prefix}_{f.name}"] for f in fields(neg.Adjustments)}
    )


def reset(prefix: str) -> None:
    for f in fields(neg.Adjustments):
        st.session_state.pop(f"{prefix}_{f.name}", None)
    st.session_state.pop(f"{prefix}_film", None)


# -------------------------------------------------------------------- the sidebar

with st.sidebar:
    st.subheader("Vision refinement")
    use_ai = st.toggle("Refine with Llama 3.2 Vision", value=True)
    host = st.text_input("Ollama host", value=vision.DEFAULT_HOST)
    model = st.text_input("Model", value=vision.DEFAULT_MODEL)

    ai_ready = False
    if use_ai:
        ai_ready, message = probe(host, model)
        (st.success if ai_ready else st.warning)(message, icon="✅" if ai_ready else "⚠️")
        if not ai_ready:
            st.caption("Developing continues without it -- the sliders still work.")

    st.divider()
    st.caption(
        "The model never touches pixels. It judges a small preview of the finished "
        "image and returns bounded corrections, which numpy applies at full size."
    )

# ----------------------------------------------------------------------- the page

st.title("🎞 Negative Filter")
st.caption(
    "Scans of colour or black and white film negatives, developed into positives. "
    "The orange C-41 mask is removed by dividing by the film base, not by shifting hue."
)

uploads = st.file_uploader(
    "Negative scans",
    type=neg.SUPPORTED_EXTENSIONS,
    accept_multiple_files=True,
    help="JPEG, PNG, 16-bit TIFF, or camera RAW from digitising on a lightbox.",
)

if not uploads:
    st.info("Upload one or more scans to begin.")
    st.stop()

exports: list[tuple[str, bytes, tuple, bool]] = []

for upload in uploads:
    data = upload.getvalue()
    prefix = hashlib.sha1(data).hexdigest()[:12]

    with st.container(border=True):
        st.subheader(upload.name, anchor=False)

        try:
            negative = analyse(data, upload.name)
        except Exception as exc:  # a corrupt file must not take the batch down
            st.error(f"Could not read this file: {exc}")
            continue

        detected = "black and white" if negative.mono else "colour"
        controls, preview = st.columns([1, 2.4], gap="large")

        with controls:
            choice = st.radio(
                f"Film type — detected {detected}",
                ["Auto", "Colour", "B&W"],
                horizontal=True,
                key=f"{prefix}_film",
            )
            mono = {"Auto": negative.mono, "Colour": False, "B&W": True}[choice]

            # Develop with defaults first: the model judges the finished image.
            provisional = neg.develop(negative, neg.Adjustments(), mono)

            if ai_ready:
                with st.spinner("Judging…"):
                    result, error = refine(
                        provisional, f"{prefix}:{mono}", mono, host, model
                    )
                if error:
                    st.warning(error, icon="⚠️")
                    seed_state(prefix, neg.Adjustments())
                else:
                    seed_state(prefix, result.adjustments)
                    st.success(f"**{result.scene}** — {result.note}", icon="🤖")
            else:
                seed_state(prefix, neg.Adjustments())

            for field, label, lo, hi, step, tip in SLIDERS:
                if mono and field in ("balance_strength", "saturation"):
                    continue  # both are meaningless once the channels are merged
                st.slider(label, lo, hi, step=step, key=f"{prefix}_{field}", help=tip)

            st.button("Reset", key=f"{prefix}_reset", on_click=reset, args=(prefix,))

        adj = read_state(prefix)

        with preview:
            before, after = st.columns(2, gap="small")
            before.image(negative.scan_preview, caption="Scan", use_container_width=True)
            after.image(
                neg.develop(negative, adj, mono),
                caption="Developed",
                use_container_width=True,
            )

        exports.append((upload.name, data, tuple(asdict(adj).items()), mono))

# --------------------------------------------------------------------- exporting

st.divider()
st.subheader("Export", anchor=False)
st.caption("Rendered at full resolution, which re-decodes each file — slowest step.")

if st.button("Build full-resolution export", type="primary"):
    buf = io.BytesIO()
    progress = st.progress(0.0)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as archive:
        for index, (name, data, adj_items, mono) in enumerate(exports, start=1):
            progress.progress(index / len(exports), text=f"Rendering {name}")
            stem = name.rsplit(".", 1)[0]
            archive.writestr(f"{stem}_positive.png", export_png(data, name, adj_items, mono))
    progress.empty()
    st.session_state["zip"] = buf.getvalue()

if zipped := st.session_state.get("zip"):
    st.download_button(
        f"Download {len(exports)} image{'s' if len(exports) > 1 else ''} (ZIP)",
        data=zipped,
        file_name="negatives_developed.zip",
        mime="application/zip",
    )
