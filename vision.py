"""A local vision model as a judge of the developed image -- never as an editor.

The model never touches pixels. It looks at a small preview of the *already
corrected* result and returns a few bounded corrections, which the numpy
pipeline then applies at full resolution.

A small model is unreliable at quantitative colour estimation -- ask it "how many
units of green cast?" and the confident number you get back is effectively noise.
So it is asked only for what a small model is genuinely good at: classifying the
scene, and nudging within stated bounds.

Nothing here is tied to a particular model: swap DEFAULT_MODEL, or type another
tag in the sidebar. (The original default, llama3.2-vision, became unloadable
when Ollama v0.30.0 moved to llama.cpp, which has no support for its `mllama`
architecture -- hence a model-agnostic design.)
"""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from negative import Adjustments

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = "gemma4:12b"
# Offered when a model turns out to be unloadable; both are current and multimodal.
SUGGESTED_MODELS = ("gemma4:12b", "qwen3.5:9b")
PREVIEW_PX = 512


class VisionError(RuntimeError):
    """Ollama unreachable, model missing, or an unusable response."""


# Ranges live in the field descriptions rather than in ge/le validators: Ollama
# constrains JSON *shape* through the grammar but does not enforce numeric
# bounds, so a ge/le validator would throw away an otherwise usable judgment
# over one stray field. Descriptions reach the model; clamping happens below.


class ColorJudgment(BaseModel):
    # scene_color is deliberately first: fields generate in order, so the model
    # commits to a classification before it has to pick balance_strength.
    scene_color: Literal["neutral", "warm_intentional", "cool_intentional", "mixed"] = Field(
        description="Whether the colour belongs to the scene or is a correction artefact"
    )
    balance_strength: float = Field(
        description="0.0 to 1.0. How much neutral correction to keep. 1.0 for ordinary "
        "scenes; 0.3 to 0.6 when the colour is intentional and must be preserved."
    )
    exposure: float = Field(description="-0.3 (darker) to 0.3 (brighter). 0.0 if already right.")
    contrast: float = Field(description="0.8 (flatter) to 1.4 (punchier). 1.0 if already right.")
    saturation: float = Field(description="0.7 to 1.3. 1.0 if already right.")
    note: str = Field(description="One short sentence on what you saw.")


class MonoJudgment(BaseModel):
    exposure: float = Field(description="-0.3 (darker) to 0.3 (brighter). 0.0 if already right.")
    contrast: float = Field(description="0.8 (flatter) to 1.4 (punchier). 1.0 if already right.")
    note: str = Field(description="One short sentence on what you saw.")


COLOR_PROMPT = """\
This photograph was developed automatically from a scanned colour film negative.

The automatic step normalised each colour channel independently, which assumes the
scene averages out to neutral grey. That assumption is wrong whenever a scene is
genuinely one colour -- a sunset, snow at dusk, candlelight, a tungsten-lit room --
and in those cases it strips out colour that really belongs to the photograph.

Judge the image and return JSON.

scene_color -- is the colour here what the scene actually looked like?
  neutral          ordinary daylight; the neutral balance is correct
  warm_intentional the warmth belongs to the scene (sunset, firelight, tungsten)
  cool_intentional the coolness belongs to the scene (snow, shade, dusk, water)
  mixed            both warm and cool light sources are present

Then set balance_strength, exposure, contrast and saturation.

Prefer small corrections. If the photograph already looks right, return the
defaults: balance_strength 1.0, exposure 0.0, contrast 1.0, saturation 1.0."""

MONO_PROMPT = """\
This photograph was developed automatically from a scanned black and white film
negative. Judge its tonal rendering and return JSON.

With no colour to carry the image, the placement of the blacks and the contrast
grade are the whole result. Look for milky or lifted blacks, blown highlights, an
overall flat grey look, or contrast so high it has crushed the shadow detail.

Prefer small corrections. If the photograph already looks right, return the
defaults: exposure 0.0, contrast 1.0."""


@dataclass
class Refinement:
    adjustments: Adjustments
    note: str
    scene: str


def _clamp(value: float, lo: float, hi: float, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return min(max(v, lo), hi)


def _preview_png(rgb: np.ndarray) -> bytes:
    from PIL import Image

    im = Image.fromarray(rgb)
    im.thumbnail((PREVIEW_PX, PREVIEW_PX))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _friendly(exc: Exception, host: str, model: str) -> str:
    text = str(exc).lower()
    if any(w in text for w in ("connect", "refused", "timeout", "unreachable")):
        return f"Cannot reach Ollama at {host} -- is `ollama serve` running?"
    if "not found" in text or "404" in text:
        return f"Model {model} is not installed. Run: ollama pull {model}"
    if "unknown model architecture" in text or "unknown architecture" in text:
        family = model.split(":")[0]
        suggestions = [m for m in SUGGESTED_MODELS if m.split(":")[0] != family]
        return (
            f"This Ollama build cannot load {model} -- llama.cpp has no support "
            f"for its architecture, so no re-pull will fix it. Try "
            f"{' or '.join(suggestions)} instead."
        )
    return f"Ollama call failed: {exc}"


def probe(host: str = DEFAULT_HOST, model: str = DEFAULT_MODEL) -> tuple[bool, str]:
    """Cheap reachability check for the sidebar status line."""
    from ollama import Client

    try:
        listed = Client(host=host).list()
    except Exception:
        return False, f"No Ollama at {host} -- run `ollama serve`"
    names = {m.model for m in listed.models if m.model}
    if not any(n == model or n.split(":")[0] == model.split(":")[0] for n in names):
        return False, f"{model} not pulled -- run `ollama pull {model}`"
    return True, f"{model} ready"


def judge(
    rgb: np.ndarray,
    mono: bool,
    host: str = DEFAULT_HOST,
    model: str = DEFAULT_MODEL,
) -> Refinement:
    """Ask the model to refine an already-developed image. Raises VisionError."""
    from ollama import Client
    from pydantic import ValidationError

    schema = MonoJudgment if mono else ColorJudgment
    prompt = MONO_PROMPT if mono else COLOR_PROMPT

    try:
        response = Client(host=host).chat(
            model=model,
            messages=[{"role": "user", "content": prompt, "images": [_preview_png(rgb)]}],
            format=schema.model_json_schema(),
            options={"temperature": 0.2},
        )
    except Exception as exc:
        raise VisionError(_friendly(exc, host, model)) from exc

    try:
        parsed = schema.model_validate_json(response.message.content or "")
    except ValidationError as exc:
        raise VisionError(f"{model} returned an unusable response") from exc

    adj = Adjustments(
        exposure=_clamp(parsed.exposure, -0.3, 0.3, 0.0),
        contrast=_clamp(parsed.contrast, 0.8, 1.4, 1.0),
    )
    scene = "monochrome"
    if not mono:
        adj.saturation = _clamp(parsed.saturation, 0.7, 1.3, 1.0)
        adj.balance_strength = _clamp(parsed.balance_strength, 0.0, 1.0, 1.0)
        scene = parsed.scene_color

    return Refinement(adjustments=adj, note=(parsed.note or "").strip(), scene=scene)
