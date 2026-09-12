"""Turn scans of photographic negatives into positives.

Pure numpy plus image decoding: no UI and no network, so the color science can be
tested on its own.

The pipeline, in order:

    decode -> estimate film base -> divide & invert -> normalize -> tone curve

The orange mask of C-41 film is not a cast laid over the picture, it is the film's
own base density, and it combines multiplicatively:

    measured_transmittance = film_base * scene_modulation

so it is removed by *dividing* by the base colour, never by a hue rotation.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass

import numpy as np

RAW_EXTENSIONS = frozenset(
    {".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw"}
)
TIFF_EXTENSIONS = frozenset({".tif", ".tiff"})
SUPPORTED_EXTENSIONS = sorted(
    e.lstrip(".") for e in RAW_EXTENSIONS | TIFF_EXTENSIONS | {".jpg", ".jpeg", ".png"}
)

# High/low percentiles rather than max/min, so dust, scratches and scanner hot
# pixels cannot set the reference.
BASE_PERCENTILE = 99.5
BLACK_PERCENTILE = 0.5
WHITE_PERCENTILE = 99.5

# Film can only attenuate light from its own clear base, so anything brighter
# than base in every channel is not film -- it is the scanner lid, lightbox
# spill, or an unmasked holder. The tolerance leaves room for sensor noise.
NON_FILM_TOLERANCE = 1.05
MIN_FILM_FRACTION = 0.05  # below this the mask is not believable; use everything

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


# --------------------------------------------------------------------------- decode


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055).astype(np.float32)


def _to_rgb(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr[..., :3]


def _to_unit_float(arr: np.ndarray) -> np.ndarray:
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32) / np.iinfo(arr.dtype).max
    return arr.astype(np.float32)


def _decode_raw(data: bytes) -> np.ndarray:
    import rawpy

    with rawpy.imread(io.BytesIO(data)) as raw:
        rgb = raw.postprocess(
            gamma=(1, 1),  # stay linear; density maths wants linear transmittance
            no_auto_bright=True,  # never rescale, we measure the base ourselves
            output_bps=16,
            user_wb=[1.0, 1.0, 1.0, 1.0],  # the film base *is* the white balance
        )
    return _to_unit_float(rgb)  # already linear, no gamma to undo


def _decode_tiff(data: bytes) -> np.ndarray:
    import tifffile

    # tifffile rather than Pillow: Pillow's 16-bit RGB TIFF support is unreliable.
    arr = _to_rgb(tifffile.imread(io.BytesIO(data)))
    return srgb_to_linear(_to_unit_float(arr))


def _decode_pillow(data: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        arr = np.asarray(im.convert("RGB"))
    return srgb_to_linear(_to_unit_float(arr))


def decode(data: bytes, filename: str) -> np.ndarray:
    """Decode an uploaded file to float32 linear RGB in [0, 1]."""
    ext = os.path.splitext(filename)[1].lower()
    if ext in RAW_EXTENSIONS:
        return _decode_raw(data)
    if ext in TIFF_EXTENSIONS:
        return _decode_tiff(data)
    return _decode_pillow(data)


# ----------------------------------------------------------------------- inversion


def film_base(linear: np.ndarray, margin: float = 0.25) -> np.ndarray:
    """Estimate the unexposed film base (the orange mask), per channel.

    The *brightest* areas of a negative are its *least exposed* film, i.e. the
    scene's deep shadows, which sit closest to bare base.

    Sampling the central half rather than the whole frame keeps an uncropped
    surround out of the estimate. A surround only has to occupy 0.5% of the
    sampled pixels to capture a 99.5th percentile, so a generous margin matters
    more than it looks; the central half survives a border a quarter of the
    frame wide. Sampling less of the image costs nothing, because a base that
    is uniformly too low shifts every channel by a constant that `normalize`
    subtracts straight back out.
    """
    h, w = linear.shape[:2]
    my, mx = int(h * margin), int(w * margin)
    center = linear[my : h - my, mx : w - mx] if my and mx else linear
    base = np.percentile(center.reshape(-1, 3), BASE_PERCENTILE, axis=0)
    return np.maximum(base, 1e-4).astype(np.float32)


def film_mask(linear: np.ndarray, base: np.ndarray) -> np.ndarray | None:
    """Pixels that are plausibly film. None when everything qualifies.

    A bright neutral surround is the one thing that reliably wrecks the
    correction, and not only through the base estimate: divided by an orange
    base it lands at a *different density in each channel*, dragging each
    channel's black point down by a different amount. That per-channel spread
    is precisely the cast. Excluding it from every statistic is the fix.
    """
    keep = ~np.all(linear > base * NON_FILM_TOLERANCE, axis=2)
    if keep.all():
        return None  # nothing to exclude; skip the copies entirely
    if keep.mean() < MIN_FILM_FRACTION:
        return None  # implausible - trust the whole frame rather than a sliver
    return keep


def to_density(linear: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Divide out the film base and invert, in one step.

    The result *is* the positive image, in log space: where the film sits near
    base (scene shadow) density is ~0; where the film is dense (scene highlight)
    density is large. The mask is gone because the division cancelled it.

    Only the floor is clamped, never the ceiling. If the base estimate runs low --
    which happens on any high-key frame whose darkest region never reaches bare
    base -- density legitimately goes negative, and clamping it at zero would
    flatten the deepest shadows into a solid block. A low estimate shifts every
    channel by a constant, and `normalize` subtracts that constant right back out.
    """
    return (-np.log10(np.maximum(linear / base, 1e-5))).astype(np.float32)


def is_monochrome(
    density: np.ndarray, mask: np.ndarray | None = None, threshold: float = 0.05
) -> bool:
    """Detect B&W film.

    Must run on density (*after* the base division), never on the incoming scan:
    chromogenic B&W stocks (Ilford XP2, Kodak BW400CN) are monochrome emulsions
    on orange C-41 base, so a detector looking at the raw scan calls them colour
    and gets them exactly wrong.
    """
    sample = _sample(density, mask)
    span = float(np.ptp(sample))
    if span <= 0.0:
        return True
    chroma = sample.max(axis=1) - sample.min(axis=1)
    return float(np.percentile(chroma, 95)) < threshold * span


def downscale(arr: np.ndarray, longest: int) -> np.ndarray:
    """Box-filtered integer-factor downscale (antialiased, unlike striding)."""
    h, w = arr.shape[:2]
    factor = int(max(h, w) // longest)
    if factor < 2:
        return arr
    h2, w2 = (h // factor) * factor, (w // factor) * factor
    blocks = arr[:h2, :w2].reshape(h2 // factor, factor, w2 // factor, factor, -1)
    return blocks.mean(axis=(1, 3)).astype(np.float32)


# --------------------------------------------------------------------------- render


@dataclass
class Adjustments:
    """Per-image corrections, in the order the render applies them."""

    exposure: float = 0.0  # offset in log space, not a multiply
    contrast: float = 1.0
    temperature: float = 0.0  # >0 warmer
    tint: float = 0.0  # >0 greener
    saturation: float = 1.0
    balance_strength: float = 1.0  # 1 = full neutralisation, 0 = keep scene colour


def normalize(
    density: np.ndarray,
    mono: bool,
    levels: tuple,
    balance_strength: float = 1.0,
) -> np.ndarray:
    """Map the density range onto [0, 1].

    For colour this is where the residual cast dies: normalising each channel
    independently is simultaneously auto-white-balance and auto-levels. That
    assumes the scene averages to neutral, which is wrong for a genuinely
    monochromatic frame (sunset, snow, tungsten interior) -- hence the blend
    toward a shared, luminance-preserving normalisation.
    """
    lo, hi = levels
    if mono:
        flat = density.mean(axis=2)
        norm = (flat - lo) / max(float(hi - lo), 1e-6)
        return np.repeat(norm[..., None], 3, axis=2).astype(np.float32)

    s = float(np.clip(balance_strength, 0.0, 1.0))
    lo = lo * s + lo.mean() * (1.0 - s)
    hi = hi * s + hi.mean() * (1.0 - s)
    return ((density - lo) / np.maximum(hi - lo, 1e-6)).astype(np.float32)


def tone_curve(x: np.ndarray, contrast: float = 1.0) -> np.ndarray:
    """Gentle filmic S-curve; normalized density displayed raw looks flat and milky."""
    x = np.clip(x, 0.0, 1.0)
    x = np.clip((x - 0.5) * contrast + 0.5, 0.0, 1.0)
    s = x * x * (3.0 - 2.0 * x)  # smoothstep
    return 0.75 * s + 0.25 * x  # blended, so it never fully crushes either end


def render(norm: np.ndarray, adj: Adjustments) -> np.ndarray:
    """Normalized density -> display-referred uint8 RGB.

    Deliberately no sRGB encode at the end: the log-space normalisation plus the
    S-curve already produce display-referred values, and a gamma on top would
    double-brighten the image.
    """
    img = tone_curve(norm + adj.exposure, adj.contrast)

    if adj.temperature or adj.tint:
        gains = np.array(
            [
                1.0 + 0.3 * adj.temperature,
                1.0 + 0.15 * adj.tint,
                1.0 - 0.3 * adj.temperature,
            ],
            dtype=np.float32,
        )
        img = np.clip(img * gains, 0.0, 1.0)

    # Inert on mono images, where every channel is equal -- no special case needed.
    if adj.saturation != 1.0:
        lum = (img @ LUMA)[..., None]
        img = lum + (img - lum) * adj.saturation

    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------------ pipeline


@dataclass
class Negative:
    """The analysed negative: a preview-sized proxy plus full-resolution statistics.

    Full-resolution density is deliberately *not* retained -- at 24MP it is 288MB
    per image, which a batch cannot afford. Export re-decodes instead, reusing
    these levels so the exported tones match the preview exactly.
    """

    proxy: np.ndarray  # downscaled density, for interactive re-rendering
    scan_preview: np.ndarray  # downscaled sRGB of the original scan, the "before"
    mono: bool
    color_levels: tuple
    mono_levels: tuple
    base: np.ndarray


def _sample(density: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Pixels used for every statistic, as an (N, 3) array.

    Deliberately the *whole* frame minus non-film pixels, not a central crop.
    Confining statistics to the centre would also neutralise a dark surround,
    but it would silently clip any photograph whose brightest highlight or
    deepest shadow sits near an edge -- irrecoverable data loss, to fix a cast
    the neutral-balance slider already handles. A guard that can destroy real
    picture information is worse than the cast it prevents.
    """
    return density[mask] if mask is not None else density.reshape(-1, 3)


def _levels(density: np.ndarray, mask: np.ndarray | None = None) -> tuple[tuple, tuple]:
    sample = _sample(density, mask)
    color = (
        np.percentile(sample, BLACK_PERCENTILE, axis=0),
        np.percentile(sample, WHITE_PERCENTILE, axis=0),
    )
    mono = tuple(np.percentile(sample.mean(axis=1), (BLACK_PERCENTILE, WHITE_PERCENTILE)))
    return color, mono


def from_linear(linear: np.ndarray, proxy_size: int = 1600) -> Negative:
    """Analyse an already-decoded linear RGB array."""
    base = film_base(linear)
    mask = film_mask(linear, base)
    density = to_density(linear, base)
    color_levels, mono_levels = _levels(density, mask)
    return Negative(
        proxy=downscale(density, proxy_size),
        scan_preview=(linear_to_srgb(downscale(linear, 800)) * 255.0).astype(np.uint8),
        mono=is_monochrome(density, mask),
        color_levels=color_levels,
        mono_levels=mono_levels,
        base=base,
    )


def analyze(data: bytes, filename: str, proxy_size: int = 1600) -> Negative:
    """Decode, remove the mask and invert. The expensive, cacheable half."""
    return from_linear(decode(data, filename), proxy_size)


def develop(neg: Negative, adj: Adjustments, mono: bool | None = None) -> np.ndarray:
    """Fast path: re-render the cached proxy. Cheap enough to run on every slider drag."""
    mono = neg.mono if mono is None else mono
    levels = neg.mono_levels if mono else neg.color_levels
    return render(normalize(neg.proxy, mono, levels, adj.balance_strength), adj)


def develop_full(
    data: bytes,
    filename: str,
    neg: Negative,
    adj: Adjustments,
    mono: bool | None = None,
) -> np.ndarray:
    """Export path: re-decode at full resolution, reusing the cached levels."""
    mono = neg.mono if mono is None else mono
    levels = neg.mono_levels if mono else neg.color_levels
    linear = decode(data, filename)
    density = to_density(linear, film_base(linear))
    # `levels` come from `neg`, which already excluded non-film pixels, so the
    # export inherits exactly the correction the preview showed.
    return render(normalize(density, mono, levels, adj.balance_strength), adj)
