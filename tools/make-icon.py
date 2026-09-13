"""Generate the app icon: a film frame, half negative and half developed.

Writes assets/icon.icns directly rather than shelling out to `iconutil`, so the
icon can be rebuilt anywhere, not only on a Mac.

The artwork is drawn from the pipeline's own colour model: the left half is a
scene multiplied by a real C-41 film base and inverted, the right half is that
same scene developed. The orange is therefore the actual mask colour, not a
guess at one.
"""

from __future__ import annotations

import struct
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import negative as neg  # noqa: E402

S = 1024                      # master size; every icns entry is resampled from this
PAD = 76                      # macOS icons sit inset within their canvas
RADIUS = 225                  # Big Sur-ish rounded square
BACKDROP = (26, 26, 26, 255)  # matches the app's neutral dark theme
FILM_BASE = np.array([0.55, 0.30, 0.14], np.float32)
DMAX = np.array([1.70, 1.80, 1.90], np.float32)


def scene(h: int, w: int) -> np.ndarray:
    """A simple landscape: sky, sun, ground. Legible even at 16 px."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    yn, xn = y / (h - 1), x / (w - 1)
    sky = np.stack([0.30 + 0.10 * yn, 0.52 + 0.16 * yn, 0.90 - 0.04 * yn], -1)
    ground = np.stack([0.26 + 0.20 * yn, 0.46 + 0.26 * yn, 0.14 + 0.08 * yn], -1)
    img = np.where((yn > 0.62)[..., None], ground, sky).astype(np.float32)
    sun = np.exp(-(((xn - 0.50) ** 2 + (yn - 0.28) ** 2) / 0.0075))
    return np.clip(img + sun[..., None] * np.array([0.85, 0.74, 0.45], np.float32), 0, 1)


def halves(h: int, w: int) -> Image.Image:
    """Left: the negative as scanned. Right: the same scene developed."""
    positive = scene(h, w)
    negative = FILM_BASE * 10.0 ** (-positive * DMAX)  # forward film model
    left = neg.linear_to_srgb(negative)
    right = neg.linear_to_srgb(positive)
    split = w // 2
    out = np.concatenate([left[:, :split], right[:, split:]], axis=1)
    return Image.fromarray((out * 255).astype(np.uint8), "RGB")


def render() -> Image.Image:
    icon = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(icon)
    draw.rounded_rectangle([PAD, PAD, S - PAD, S - PAD], RADIUS, fill=BACKDROP)

    # The colour split is the whole message, so the frame is given as much of
    # the canvas as the sprockets can spare -- at 16 px everything else is mush.
    fx0, fx1 = PAD + 78, S - PAD - 78
    fy0, fy1 = PAD + 178, S - PAD - 178
    frame = halves(fy1 - fy0, fx1 - fx0)

    rounded = Image.new("L", frame.size, 0)
    ImageDraw.Draw(rounded).rounded_rectangle([0, 0, frame.size[0], frame.size[1]], 18, fill=255)
    icon.paste(frame, (fx0, fy0), rounded)

    # A hairline down the split sells it as one frame rather than two pictures.
    mid = fx0 + (fx1 - fx0) // 2
    draw.line([(mid, fy0), (mid, fy1)], fill=(26, 26, 26, 190), width=5)

    # Sprocket holes, the one shape that reads instantly as "film".
    hole_w, hole_h, gap = 62, 44, 38
    count = (fx1 - fx0 + gap) // (hole_w + gap)
    span = count * hole_w + (count - 1) * gap
    start = fx0 + ((fx1 - fx0) - span) // 2
    for row_y in (fy0 - 112, fy1 + 68):
        for i in range(count):
            x = start + i * (hole_w + gap)
            draw.rounded_rectangle([x, row_y, x + hole_w, row_y + hole_h], 11,
                                   fill=(235, 235, 235, 255))
    return icon


# ------------------------------------------------------------------ icns writing

# type -> pixel size. Retina entries deliberately repeat sizes; macOS picks by type.
ENTRIES = [
    (b"icp4", 16), (b"icp5", 32), (b"ic11", 32), (b"ic12", 64),
    (b"ic07", 128), (b"ic13", 256), (b"ic08", 256),
    (b"ic14", 512), (b"ic09", 512), (b"ic10", 1024),
]


def write_icns(master: Image.Image, path: Path) -> None:
    chunks = []
    for kind, size in ENTRIES:
        buf = BytesIO()
        master.resize((size, size), Image.LANCZOS).save(buf, format="PNG")
        data = buf.getvalue()
        chunks.append(kind + struct.pack(">I", len(data) + 8) + data)
    body = b"".join(chunks)
    path.write_bytes(b"icns" + struct.pack(">I", len(body) + 8) + body)


if __name__ == "__main__":
    master = render()
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    write_icns(master, out / "icon.icns")
    master.save(out / "icon.png")
    print(f"wrote {out/'icon.icns'} and {out/'icon.png'}")
