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

st.set_page_config(
    page_title="Negative filter",
    page_icon=":material/camera_roll:",
    layout="wide",
)

# Exposure, contrast and neutral balance carry almost every frame; the rest are
# for the occasional one, so they live behind an expander.
PRIMARY_SLIDERS = (
    ("exposure", "Exposure", -0.30, 0.30, 0.01, "An offset in log space, like printing time."),
    ("contrast", "Contrast", 0.80, 1.40, 0.01, "Steepness of the tone curve."),
    (
        "balance_strength",
        "Neutral balance",
        0.00,
        1.00,
        0.01,
        "1.0 fully neutralises the colour. Lower it when a scene is genuinely one "
        "colour — a sunset, snow — and the cast belongs to the photograph.",
    ),
)
SECONDARY_SLIDERS = (
    ("temperature", "Temperature", -0.50, 0.50, 0.01, "Negative cools, positive warms."),
    ("tint", "Tint", -0.50, 0.50, 0.01, "Negative magenta, positive green."),
    ("saturation", "Saturation", 0.00, 2.00, 0.01, "Inert on black and white frames."),
)
MONO_HIDDEN = {"balance_strength", "saturation"}  # meaningless once channels merge

SCENE_COLORS = {
    "neutral": "gray",
    "warm_intentional": "orange",
    "cool_intentional": "blue",
    "mixed": "violet",
    "monochrome": "gray",
}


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
    rendered = neg.develop_full(
        data, filename, analyse(data, filename), neg.Adjustments(**dict(adj_items)), mono
    )
    buf = io.BytesIO()
    Image.fromarray(rendered).save(buf, format="PNG")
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


def signature(cards: dict) -> str:
    """Identity of the current settings across every card, so a built ZIP can be
    recognised as stale once a slider moves."""
    return hashlib.sha1(repr(sorted(cards.items())).encode()).hexdigest()


# -------------------------------------------------------------------- the sidebar

with st.sidebar:
    st.subheader("Vision refinement", icon=":material/smart_toy:")
    use_ai = st.toggle("Refine with Llama 3.2 Vision", value=True)
    host = st.text_input("Ollama host", value=vision.DEFAULT_HOST)
    model = st.text_input("Model", value=vision.DEFAULT_MODEL)

    ai_ready = False
    if use_ai:
        ai_ready, message = probe(host, model)
        if ai_ready:
            st.success(message, icon=":material/check_circle:")
        else:
            st.warning(message, icon=":material/warning:")
            st.caption("Developing continues without it — the sliders still work.")

    st.space("medium")
    st.caption(
        "The model never touches pixels. It judges a small preview of the finished "
        "image and returns bounded corrections, which numpy applies at full size."
    )


# ---------------------------------------------------------------------- one card


@st.fragment
def render_card(name: str, data: bytes, prefix: str) -> None:
    """One negative. A fragment, so moving a slider reruns only this card
    rather than every image in the batch."""
    with st.container(border=True):
        st.subheader(name, anchor=False)

        try:
            with st.skeleton(height=260):
                negative = analyse(data, name)
        except Exception as exc:  # one corrupt file must not take the batch down
            st.error(f"Could not read this file: {exc}", icon=":material/error:")
            return

        controls, preview = st.columns([1, 2.4], gap="large")

        with controls:
            detected = "black and white" if negative.mono else "colour"
            choice = st.segmented_control(
                "Film type",
                ["Auto", "Colour", "B&W"],
                default="Auto",
                key=f"{prefix}_film",
            )
            mono = {"Auto": negative.mono, "Colour": False, "B&W": True}[choice or "Auto"]
            st.caption(f"Detected {detected}")

            # Develop with defaults first: the model judges the finished image.
            provisional = neg.develop(negative, neg.Adjustments(), mono)

            if st.session_state.get("ai_ready"):
                with st.spinner("Judging…"):
                    result, error = refine(
                        provisional,
                        f"{prefix}:{mono}",
                        mono,
                        st.session_state["ai_host"],
                        st.session_state["ai_model"],
                    )
                if error:
                    st.warning(error, icon=":material/warning:")
                    seed_state(prefix, neg.Adjustments())
                else:
                    seed_state(prefix, result.adjustments)
                    st.badge(
                        result.scene.replace("_", " "),
                        icon=":material/auto_awesome:",
                        color=SCENE_COLORS.get(result.scene, "blue"),
                    )
                    st.caption(result.note)
            else:
                seed_state(prefix, neg.Adjustments())

            for field, label, lo, hi, step, tip in PRIMARY_SLIDERS:
                if mono and field in MONO_HIDDEN:
                    continue
                st.slider(label, lo, hi, step=step, key=f"{prefix}_{field}", help=tip)

            with st.expander("Fine tuning", icon=":material/tune:"):
                for field, label, lo, hi, step, tip in SECONDARY_SLIDERS:
                    if mono and field in MONO_HIDDEN:
                        continue
                    st.slider(label, lo, hi, step=step, key=f"{prefix}_{field}", help=tip)

            st.button(
                "Reset",
                icon=":material/restart_alt:",
                key=f"{prefix}_reset",
                on_click=reset,
                args=(prefix,),
            )

        adj = read_state(prefix)

        with preview:
            scan, developed = st.columns(2, gap="small")
            scan.image(negative.scan_preview, caption="Scan", width="stretch")
            developed.image(
                neg.develop(negative, adj, mono), caption="Developed", width="stretch"
            )

    st.session_state["cards"][prefix] = {
        "name": name,
        "adj": tuple(asdict(adj).items()),
        "mono": mono,
    }


# ----------------------------------------------------------------------- the page

st.title("Negative filter", icon=":material/camera_roll:")
st.caption(
    "Scans of colour or black and white film negatives, developed into positives. "
    "The orange C-41 mask is removed by dividing by the film base, not by shifting hue."
)

# Fragments do not re-read module scope on their own reruns, so the sidebar's
# current values are handed over through session state.
st.session_state["ai_ready"] = ai_ready
st.session_state["ai_host"] = host
st.session_state["ai_model"] = model
st.session_state.setdefault("cards", {})

uploads = st.file_uploader(
    "Negative scans",
    type=neg.SUPPORTED_EXTENSIONS,
    accept_multiple_files=True,
    help="JPEG, PNG, 16-bit TIFF, or camera RAW from digitising on a lightbox.",
)

if not uploads:
    st.info("Upload one or more scans to begin.", icon=":material/photo_library:")
    st.stop()

present = []
for upload in uploads:
    payload = upload.getvalue()
    key = hashlib.sha1(payload).hexdigest()[:12]
    present.append((upload.name, payload, key))
    render_card(upload.name, payload, key)

# Drop cards for files the user has since removed.
st.session_state["cards"] = {
    k: v for k, v in st.session_state["cards"].items() if k in {p[2] for p in present}
}

# --------------------------------------------------------------------- exporting

st.subheader("Export", anchor=False, icon=":material/archive:")
st.caption("Rendered at full resolution, which re-decodes each file — the slowest step.")

cards = st.session_state["cards"]
current = signature(cards)

with st.container(horizontal=True):
    if st.button("Build export", type="primary", icon=":material/settings:"):
        buf = io.BytesIO()
        progress = st.progress(0.0)
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as archive:
            for index, (name, payload, key) in enumerate(present, start=1):
                progress.progress(index / len(present), text=f"Rendering {name}")
                card = cards[key]
                stem = name.rsplit(".", 1)[0]
                archive.writestr(
                    f"{stem}_positive.png",
                    export_png(payload, name, card["adj"], card["mono"]),
                )
        progress.empty()
        st.session_state["zip"] = (current, buf.getvalue())

    built = st.session_state.get("zip")
    if built and built[0] == current:
        st.download_button(
            f"Download {len(present)} image{'s' if len(present) > 1 else ''}",
            data=built[1],
            file_name="negatives_developed.zip",
            mime="application/zip",
            icon=":material/download:",
        )

if built := st.session_state.get("zip"):
    if built[0] != current:
        st.caption("Settings changed since the last build — rebuild to include them.")
