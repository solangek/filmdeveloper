"""Round-trip tests for the negative pipeline.

No sample scans are needed: we build a known positive, apply the *forward* film
model to turn it into a negative, then assert the pipeline recovers the original.
If the base estimation or the mask division is wrong, these fail loudly.
"""

import io

import numpy as np
import pytest

import negative as neg

ORANGE_BASE = np.array([0.55, 0.30, 0.14], dtype=np.float32)  # a typical C-41 mask
CLEAR_BASE = np.array([0.85, 0.85, 0.86], dtype=np.float32)  # B&W acetate, near neutral
DMAX = np.array([1.7, 1.8, 1.9], dtype=np.float32)  # per-layer gammas differ on real film


def to_negative(positive, base=ORANGE_BASE, dmax=DMAX):
    """Forward film model: a log-space positive becomes scanned transmittance."""
    return (base * 10.0 ** (-positive * dmax)).astype(np.float32)


def colorful_target(h=96, w=96):
    """Each channel spans 0..1 through a different spatial pattern, so the frame is
    genuinely coloured rather than accidentally monochrome.

    Every channel is *uniformly* distributed on purpose. The pipeline anchors its
    black and white points at the 0.5/99.5 percentiles, so recovery is only exact
    when those percentiles sit at 0.005/0.995 of the value range. A diagonal ramp
    would be triangular-distributed, putting its 0.5th percentile at 0.05 and
    shifting recovery by ~5% -- a property of the test image, not of the pipeline.
    """
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack(
        [x / (w - 1), y / (h - 1), 1.0 - x / (w - 1)], axis=-1
    ).astype(np.float32)


def mono_target(h=96, w=96):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    flat = (x + y) / (w + h - 2)
    return np.stack([flat] * 3, axis=-1).astype(np.float32)


def recover(linear, mono=False, strength=1.0):
    n = neg.from_linear(linear, proxy_size=10_000)  # proxy == full resolution
    levels = n.mono_levels if mono else n.color_levels
    return neg.normalize(n.proxy, mono, levels, strength), n


# ------------------------------------------------------------------ the core claim


def test_orange_mask_removed_and_image_inverted():
    """The whole point: divide by base, invert, normalize -> the original positive."""
    target = colorful_target()
    recovered, _ = recover(to_negative(target))
    assert np.allclose(recovered, target, atol=0.02)


def test_grey_scene_comes_back_neutral():
    """A neutral subject shot through an orange mask must not stay orange."""
    target = mono_target()
    # Forced down the colour path: this is a grey card on colour film.
    recovered, _ = recover(to_negative(target), mono=False)
    spread = recovered.max(axis=2) - recovered.min(axis=2)
    assert spread.mean() < 0.02, "residual colour cast on a neutral subject"


def test_base_misestimation_is_absorbed():
    """A wrong base shifts density by a per-channel constant, which the per-channel
    normalization then subtracts out. The pipeline tolerates imperfect estimation."""
    linear = to_negative(colorful_target())
    good = neg.to_density(linear, neg.film_base(linear))
    bad = neg.to_density(linear, neg.film_base(linear) * np.array([0.7, 1.2, 0.9]))

    def norm(d):
        lo = np.percentile(d, neg.BLACK_PERCENTILE, axis=(0, 1))
        hi = np.percentile(d, neg.WHITE_PERCENTILE, axis=(0, 1))
        return neg.normalize(d, False, (lo, hi), 1.0)

    assert np.allclose(norm(good), norm(bad), atol=1e-4)


# -------------------------------------------------------------- B&W classification


def test_chromogenic_bw_on_orange_base_detected_as_mono():
    """Ilford XP2 / Kodak BW400CN: a mono emulsion on C-41 base. A detector that
    looked at the raw scan would see orange and call this colour film."""
    n = neg.from_linear(to_negative(mono_target(), base=ORANGE_BASE, dmax=np.float32(1.8)))
    assert n.mono is True


def test_conventional_bw_detected_as_mono():
    n = neg.from_linear(to_negative(mono_target(), base=CLEAR_BASE, dmax=np.float32(1.8)))
    assert n.mono is True


def test_colour_negative_not_detected_as_mono():
    assert neg.from_linear(to_negative(colorful_target())).mono is False


def test_mono_path_merges_channels():
    linear = to_negative(mono_target(), base=ORANGE_BASE)
    n = neg.from_linear(linear, proxy_size=10_000)
    out = neg.develop(n, neg.Adjustments(), mono=True)
    assert np.array_equal(out[..., 0], out[..., 1])
    assert np.array_equal(out[..., 1], out[..., 2])


# ------------------------------------------------------------------ balance_strength


def test_balance_strength_controls_cast_preservation():
    """A warm scene: full strength neutralises it, zero strength keeps it."""
    y, x = np.mgrid[0:96, 0:96].astype(np.float32)
    ramp = x / 95.0
    warm = np.stack([ramp, ramp * 0.8, ramp * 0.55], axis=-1).astype(np.float32)
    linear = to_negative(warm)

    neutralised, _ = recover(linear, strength=1.0)
    preserved, _ = recover(linear, strength=0.0)

    gap_neutral = abs(neutralised[..., 0].mean() - neutralised[..., 2].mean())
    gap_preserved = abs(preserved[..., 0].mean() - preserved[..., 2].mean())
    assert gap_neutral < 0.02, "full strength should equalise the channels"
    assert gap_preserved > gap_neutral * 3, "zero strength should keep the warmth"


# ----------------------------------------------------------------------- rendering


def test_tone_curve_is_monotonic_and_bounded():
    x = np.linspace(-0.5, 1.5, 400, dtype=np.float32)
    y = neg.tone_curve(x, contrast=1.2)
    assert np.all(np.diff(y) >= -1e-6)
    assert y.min() >= 0.0 and y.max() <= 1.0


def test_no_double_gamma_mid_grey_stays_mid():
    """Regression guard: an sRGB encode on top of the S-curve would visibly lift this."""
    mid = np.full((8, 8, 3), 0.5, dtype=np.float32)
    out = neg.render(mid, neg.Adjustments())
    assert 118 <= out.mean() <= 138


def test_exposure_brightens_and_contrast_expands():
    target = colorful_target()
    n = neg.from_linear(to_negative(target), proxy_size=10_000)
    base = neg.develop(n, neg.Adjustments())
    brighter = neg.develop(n, neg.Adjustments(exposure=0.2))
    punchier = neg.develop(n, neg.Adjustments(contrast=1.4))
    assert brighter.mean() > base.mean()
    assert punchier.std() > base.std()


def test_saturation_is_inert_on_mono():
    linear = to_negative(mono_target(), base=ORANGE_BASE)
    n = neg.from_linear(linear, proxy_size=10_000)
    plain = neg.develop(n, neg.Adjustments(), mono=True)
    desat = neg.develop(n, neg.Adjustments(saturation=0.0), mono=True)
    assert np.array_equal(plain, desat)


# --------------------------------------------------------------------- file decode


@pytest.mark.parametrize("fmt,ext", [("PNG", ".png"), ("TIFF", ".tiff")])
def test_end_to_end_through_a_real_file(fmt, ext):
    from PIL import Image

    target = colorful_target()
    scan = (neg.linear_to_srgb(to_negative(target)) * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(scan).save(buf, format=fmt)

    n = neg.analyze(buf.getvalue(), f"roll01{ext}", proxy_size=10_000)
    assert n.mono is False
    out = neg.develop(n, neg.Adjustments())
    assert out.dtype == np.uint8 and out.shape == target.shape
    assert out.min() < 40 and out.max() > 215, "should use most of the tonal range"


def test_grayscale_input_does_not_crash():
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.linspace(0, 255, 64 * 64).reshape(64, 64).astype(np.uint8)).save(
        buf, format="PNG"
    )
    n = neg.analyze(buf.getvalue(), "scan.png", proxy_size=10_000)
    assert neg.develop(n, neg.Adjustments()).shape == (64, 64, 3)


def test_downscale_is_a_box_filter():
    arr = np.arange(64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3)
    small = neg.downscale(arr, longest=32)
    assert small.shape == (32, 32, 3)
    assert np.isclose(small[0, 0, 0], arr[0:2, 0:2, 0].mean())
