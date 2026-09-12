# Negative Filter

Streamlit app that turns scans of photographic film negatives into finished positives.
Handles colour (C-41) and black and white, in batches.

A naive `255 - pixel` inversion of a colour negative comes out heavily cyan-blue,
because C-41 film carries an **orange mask** — coloured couplers in the film base that
correct for imperfect dye absorption. The mask is not a cast layered over the picture,
it is the film's own base density, and it combines multiplicatively:

```
measured_transmittance = film_base × scene_modulation
```

So it is removed by **dividing** by the base colour, never by a hue rotation or a
subtraction. That one operation is what separates a usable result from a blue mess.

## Setup

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streamlit run app.py
```

That is enough to use the app. For the optional vision refinement, also install
[Ollama](https://ollama.com) and pull the model:

```bash
ollama pull gemma4:12b   # 7.6 GB, one time
```

The macOS app starts the server itself and runs it at login; if you installed the CLI
only, run `ollama serve`. Check it with `curl http://localhost:11434/api/tags`.

Roughly 16 GB of RAM (or unified memory) makes a 12B model comfortable. On Apple
Silicon the MLX build (`gemma4:12b-mlx`) is usually faster. If you want something
lighter, `qwen3.5:9b` is 6.6 GB and also multimodal — change it in the sidebar, no
code edit needed.

**Without Ollama the app still works** — the sidebar shows a warning and you get the
automatic result plus the sliders.

Point it at a non-default endpoint with `OLLAMA_HOST`, or edit the host in the sidebar:

```bash
OLLAMA_HOST=http://192.168.1.10:11434 uv run streamlit run app.py
```

## Usage

Drop one or more scans into the uploader. Each is developed automatically, then:

- **Film type** is detected per image, with an **Auto / Colour / B&W** override.
- **Sliders** come pre-filled with the computed values — touch them only when a frame
  needs it. `Reset` restores the automatic result.
- **Build full-resolution export** renders everything at full size into a ZIP. It is
  the slowest step, so it only runs when you ask.

Accepts JPEG, PNG, 16-bit TIFF, and camera RAW (CR2, CR3, NEF, ARW, DNG, RAF, ORF,
RW2, PEF, SRW) for negatives digitised with a camera on a lightbox.

### The neutral balance slider

The automatic correction normalises each colour channel independently, which assumes
the scene averages out to neutral grey. That is wrong for any frame that is genuinely
one colour — a sunset, snow at dusk, a tungsten-lit room — where it strips out colour
that belongs to the photograph.

`Neutral balance` is the escape hatch: `1.0` fully neutralises, `0.0` preserves the
scene's own colour. It is also the main thing the vision model decides.

## How it works

| Stage | What happens |
|---|---|
| 1. Decode | To linear RGB. RAW is decoded with no auto-brightness and no white balance — the film base *is* the white balance, and letting libraw guess first would corrupt the measurement. |
| 2. Film base | The brightest scan areas are the *least exposed* film, i.e. the scene's deep shadows. A 99.5th percentile per channel estimates the mask — not `max`, which finds dust and hot pixels. |
| 3. Invert | `-log10(linear / base)`. The result *is* the positive, in log space, and the mask is already gone because the division cancelled it. |
| 4. Normalize | Per-channel percentile normalisation, which is simultaneously auto-white-balance and auto-levels. B&W instead merges the three channels, which is a genuine ~√3 noise reduction. |
| 5. Tone curve | A gentle filmic S-curve; log-encoded data displayed raw looks flat and milky. |
| 6. Output | Clip to `uint8`. Deliberately **no** sRGB encode — stages 4–5 already produce display-referred values, and a gamma on top would double-brighten. |

### Why B&W is detected after the inversion, not before

Chromogenic B&W stocks (Ilford XP2, Kodak BW400CN) are monochrome emulsions coated on
colour C-41 base, so they come off the scanner bright orange despite carrying no colour
information. A detector that inspects the incoming scan calls them colour film and gets
them exactly wrong. Run on the post-division density image, a mono frame has three
near-identical channels regardless of what its base looked like.

### What the model actually does

It never touches pixels. It sees a 512 px preview of the *already corrected* image and
returns a few bounded corrections, which numpy then applies at full resolution.

A small model is unreliable at quantitative colour estimation — ask it "how many units of
green cast?" and the confident number you get back is noise. So it is asked only for
what a small model is good at: classifying the scene, and nudging within stated bounds.
Ollama's structured outputs constrain decoding to the Pydantic schema, and every value
is re-clamped in code, so a bad answer degrades into a small no-op rather than a ruined
photo.

Nothing here is tied to a particular model. The tag is a constant at the top of
`vision.py` and a text field in the sidebar, so switching is a one-line change — which
turned out to matter. The original default was `llama3.2-vision:11b`, and Ollama
v0.30.0 (May 2026) moved model loading to llama.cpp, which has no support for that
model's `mllama` architecture. Ollama had been carrying it on an unupstreamed fork, so
those models now fail to load with `unknown model architecture: 'mllama'` and no
re-pull helps. `vision.py` detects that error and names the alternatives.

## Layout

```
app.py        Streamlit UI: upload, sliders, before/after, ZIP export
negative.py   The pipeline. Pure numpy + decoding — no UI, no network
vision.py     One Ollama call and its schemas. Fails soft
tests/        Round-trip tests; no sample scans required
```

## Tests

```bash
uv run pytest
```

No fixtures on disk: the tests build a known positive, apply the *forward* film model to
turn it into a negative, then assert the pipeline recovers the original. If the base
estimation or the mask division breaks, they fail loudly. The chromogenic case (mono
image on an orange base) is tested explicitly, since that is the one a naive detector
gets wrong.

## Known limits

- **B&W detection is a heuristic.** A colour frame of a genuinely desaturated scene —
  fog, a grey wall, heavy overcast — can read as mono and lose its remaining colour.
  Use the per-image override; if it misfires often, `is_monochrome`'s `threshold` in
  `negative.py` is the one constant to tune.
- **Uncropped scans.** A scan that includes the scanner lid or bright border outside the
  film can have its base measured from that instead of the film. The base is sampled
  from the central 80% to avoid this, which covers most cases but not all.
- **Not handled:** dust and scratch removal, splitting a multi-frame strip scan into
  individual frames, B&W toning presets beyond what the temperature/tint sliders give.
