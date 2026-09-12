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


# ------------------------------------------------------------------ uncropped scans


def surround(kind, frac=0.15, h=240, w=240):
    """A negative embedded in a surround, as an uncropped scan would arrive.

    Returns (scan, slice) where the slice selects the picture area, so a cast can
    be measured on the photograph rather than on the border itself -- the border
    renders bright in the positive and would otherwise dominate the average.
    """
    ramp = np.repeat(np.linspace(0.02, 0.98, w, dtype=np.float32)[None, :], h, 0)
    frame = to_negative(np.stack([ramp] * 3, -1))
    fill = {
        "white": [0.95, 0.95, 0.95],  # scanner lid, lightbox spill
        "black": [0.01, 0.01, 0.01],  # open lid, dark film holder
        "orange": list(ORANGE_BASE),  # the film's own rebate
    }[kind]
    m = int(h * frac)
    scan = np.full((h + 2 * m, w + 2 * m, 3), fill, np.float32)
    scan[m : m + h, m : m + w] = frame
    return scan, (slice(m, m + h), slice(m, m + w))


def cast_of(scan, where):
    n = neg.from_linear(scan, proxy_size=10_000)
    picture = neg.develop(n, neg.Adjustments())[where].astype(np.float32)
    return picture[..., 0].mean() - picture[..., 2].mean()


@pytest.mark.parametrize("kind", ["white", "orange"])
@pytest.mark.parametrize("frac", [0.08, 0.15, 0.25])
def test_bright_surround_does_not_tint_the_picture(kind, frac):
    """A bright surround drags each channel's black point down by a different
    amount, and that per-channel spread is a colour cast. An uncropped scan
    used to produce a -21 blue shift here -- the complement of the orange mask
    going unremoved. The film's own orange rebate is harmless, and in fact
    gives the base estimate the exact reference it is looking for."""
    scan, where = surround(kind, frac)
    assert abs(cast_of(scan, where)) < 4.0


@pytest.mark.parametrize("frac", [0.08, 0.15, 0.25])
def test_dark_surround_leaves_only_a_mild_cast(frac):
    """A dark surround pushes each white point up by a different amount. It
    cannot be masked out -- black card is no denser than genuinely dense film,
    so no threshold separates them -- and the only guard that would fix it
    (confining statistics to the frame centre) risks clipping real highlights.
    So a residual is accepted here, documented, and left to the slider."""
    scan, where = surround("black", frac)
    assert abs(cast_of(scan, where)) < 10.0


def test_film_mask_skips_work_when_everything_is_film():
    """A cropped scan has nothing to exclude; the mask should short-circuit to None
    rather than copy the array."""
    linear = to_negative(colorful_target())
    assert neg.film_mask(linear, neg.film_base(linear)) is None


def test_film_mask_finds_a_bright_surround():
    scan, _ = surround("white", 0.15)
    mask = neg.film_mask(scan, neg.film_base(scan))
    assert mask is not None
    assert 0.4 < mask.mean() < 0.95, "should exclude the border but keep the picture"


def test_implausible_mask_is_ignored():
    """If almost nothing survives the brightness test, trust the whole frame
    rather than compute statistics from a sliver."""
    nearly_all_bright = np.full((64, 64, 3), 0.9, np.float32)
    nearly_all_bright[:2, :2] = 0.01
    assert neg.film_mask(nearly_all_bright, np.array([0.1, 0.1, 0.1], np.float32)) is None
