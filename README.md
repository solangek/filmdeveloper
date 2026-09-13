# Film developer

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

### Double-clicking it

`FilmDeveloper.command` launches the app from Finder — no Terminal commands. It finds
`uv` by path (Finder does not run your shell profile, so `uv` is almost never on a
launcher's `PATH`), picks the first free port from 8501, waits for the server to answer,
then opens your browser. Close the window or press Ctrl-C to stop.

For a version with no Terminal window at all:

```bash
./tools/make-mac-app.sh          # builds FilmDeveloper.app
```

The project path is baked in at build time, so the `.app` works from `/Applications` or
the Dock — re-run the builder if you move the project. While it runs it shows a small
dialog with a Stop button, which is the only quit affordance a shell-script `.app` has;
without it the server would keep running invisibly.

Neither launcher bundles Python, uv, or Ollama — they start the app you already have. For
a genuinely standalone binary you would need PyInstaller, which is a much larger job.

### The icon

`assets/icon.icns` is a film frame split down the middle: orange negative on the left,
developed positive on the right, with the sun straddling the split so the same feature
reads dark on one side and bright on the other. The artwork comes from the pipeline's own
colour model — the left half is a scene put through the forward film equation with a real
C-41 base, so that orange is the mask the app actually removes, not a guess at one.

```bash
uv run python tools/make-icon.py     # rewrites assets/icon.icns
```

It writes the `.icns` container directly rather than calling `iconutil`, so it rebuilds
anywhere, not just on a Mac. A missing icon is not fatal: the bundle builds without one.
macOS caches icons aggressively — if a rebuild does not show up, `touch FilmDeveloper.app`.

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
| 2. Film base | The brightest scan areas are the *least exposed* film, i.e. the scene's deep shadows. A 99.5th percentile per channel estimates the mask — not `max`, which finds dust and hot pixels. Sampled from the central half, and anything brighter than the base is excluded from every statistic (see below). |
| 3. Invert | `-log10(linear / base)`. The result *is* the positive, in log space, and the mask is already gone because the division cancelled it. |
| 4. Normalize | Per-channel percentile normalisation, which is simultaneously auto-white-balance and auto-levels. B&W instead merges the three channels, which is a genuine ~√3 noise reduction. |
| 5. Tone curve | A gentle filmic S-curve; log-encoded data displayed raw looks flat and milky. |
| 6. Output | Clip to `uint8`. Deliberately **no** sRGB encode — stages 4–5 already produce display-referred values, and a gamma on top would double-brighten. |

### Why a bright surround has to be excluded

Film can only attenuate light from its own clear base, so anything brighter than base in
every channel is not film — it is the scanner lid, lightbox spill, or an unmasked holder.
Left in, it does two kinds of damage. It can capture the base estimate outright (a
surround only needs 0.5% of the sampled pixels to own a 99.5th percentile). Worse, even
when the base is estimated correctly, a *neutral* surround divided by an *orange* base
lands at a different density in each channel, dragging each channel's black point down by
a different amount:

| | black point per channel | spread |
|---|---|---|
| cropped to the frame | −0.164, −0.173, −0.183 | 0.019 |
| uncropped, bright surround | −0.337, −0.606, −0.943 | **0.606** |

That 32× spread *is* the cast — measured at −21, and blue, because blue is the complement
of the orange that went unremoved. `film_mask` excludes those pixels from the base, the
levels, and the colour/mono decision.

The film's own **orange rebate is the opposite of a problem**: it is clear film base, the
exact reference stage 2 is trying to estimate. Include it if your scan has it.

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
app.py                    Streamlit UI: upload, sliders, before/after, ZIP export
negative.py               The pipeline. Pure numpy + decoding — no UI, no network
vision.py                 One Ollama call and its schemas. Fails soft
tests/                    Round-trip tests; no sample scans required
.streamlit/config.toml    Theme
FilmDeveloper.command     Double-click launcher
tools/make-mac-app.sh     Builds FilmDeveloper.app
tools/make-icon.py        Builds assets/icon.icns
assets/                   Generated icon
```

Each image card is an `st.fragment`, so moving a slider re-renders only that card rather
than every image in the batch. A built export records a signature of every card's
settings and withdraws the download once anything changes, so you cannot save an archive
that no longer matches what you are looking at.

The theme is a neutral dark grey, and that is functional rather than decorative: a bright
or colour-tinted interface biases how you perceive a photograph's colour, which is the
judgement this app exists to support. Every grey is untinted (R = G = B) and the accent
sits well off the orange/cyan axis so it does not compete with the cast being judged.

## Tests

```bash
uv run pytest
```

No fixtures on disk: the tests build a known positive, apply the *forward* film model to
turn it into a negative, then assert the pipeline recovers the original. If the base
estimation or the mask division breaks, they fail loudly.

Two cases are pinned deliberately, because both are ones a reasonable implementation gets
wrong: the chromogenic negative (a mono image on an orange base, which a detector reading
the raw scan calls colour film), and the uncropped scan with a bright surround, which used
to tint the picture blue.

## Known limits

- **B&W detection is a heuristic.** A colour frame of a genuinely desaturated scene —
  fog, a grey wall, heavy overcast — can read as mono and lose its remaining colour.
  Use the per-image override; if it misfires often, `is_monochrome`'s `threshold` in
  `negative.py` is the one constant to tune.
- **Uncropped scans with a *dark* surround.** A black film holder or an open scanner lid
  is denser than film only in places, so no brightness threshold separates it from
  genuinely dense film. It pushes each channel's white point up by a different amount,
  leaving a mild warm cast (measured at roughly 6/255). The neutral-balance and
  temperature sliders handle it. The guard that would fix it outright — confining
  statistics to the frame centre — was rejected because it silently clips photographs
  whose brightest highlight sits near an edge, which is worse than the cast.
- **Not handled:** dust and scratch removal, splitting a multi-frame strip scan into
  individual frames, B&W toning presets beyond what the temperature/tint sliders give.
