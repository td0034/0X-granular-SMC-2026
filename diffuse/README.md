# Granular Split/Play with Diffusion — README

### setup venv
```bash
cd granular
python3 -m venv .venv 
source .venv/bin/activate 
pip install numpy matplotlib librosa soundfile
pip install sounddevice soundfile numpy
```

**Script:** `granular_all_in_one_diffuse_blend.py`
**Purpose:**

* If needed, **split** an input audio file (m4a/wav/etc.) into **rising zero‑crossing grains** while preserving the entire signal (no dropped samples; short segments are **merged**, and **head/tail** are included).
* Then **play back** the grains with a **diffusion control** that morphs from **exact reconstruction** of the original sample to a **fully diffuse granular cloud**.

This document explains setup, usage, parameters (with ranges and best‑practice defaults), under‑the‑hood behavior, and troubleshooting—so Future‑You can pick this up in a month and be instantly productive.

---

## 1) Installation & Setup

### 1.1. Python & virtual environment (macOS recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy soundfile librosa sounddevice
```

> **Why venv?** Avoids macOS/Homebrew’s PEP 668 “externally managed” constraints and keeps dependencies isolated.

### 1.2. Optional: m4a decoding

If your input is **.m4a**, install **ffmpeg** so `librosa/audioread` can decode:

```bash
brew install ffmpeg
```

> If decoding ever fails, convert once on macOS:
>
> ```bash
> afconvert "input.m4a" -d LEI16@48000 -f WAVE "input.wav"
> ```

### 1.3. Audio output permissions (macOS)

If `sounddevice` can’t play audio, check **System Settings → Privacy & Security** for audio/microphone access to your terminal app.

---

## 2) Quick Start

```bash
# Exact reconstruction (diffusion = 0.0)
python granular_all_in_one_diffuse_blend.py "input.m4a" --sr 48000 --diffusion 0.0

# Moderately diffuse (still a sense of moving through the sample)
python granular_all_in_one_diffuse_blend.py "input.m4a" --sr 48000 \
  --diffusion 0.5 --base-rate 150 --voices 150 --overlay-neighborhood 20 \
  --grain-gain-db "-9,0" --gain 0.8

# Fully diffuse cloud (no backbone)
python granular_all_in_one_diffuse_blend.py "input.m4a" --sr 48000 \
  --diffusion 1.0 --diff-mode blend --base-rate 300 --voices 200 \
  --pan-spread 1.0 --grain-gain-db "-12,0" --limiter-drive 1.3 --gain 0.7
```

**What happens on first run:**

* The script looks for a grains folder (defaults to `./<input_stem>_grains`).
* If it **doesn’t exist** or has no `.wav` grains, it **splits** the input into grains using **rising zero-crossings** and writes:

  * `########_grain-######.wav`
  * `manifest.csv`
* Then it immediately **plays** the grains.

**If the folder already exists**, it **skips splitting** and goes straight to playback.

---

## 3) Splitting Behavior (Detailed)

### 3.1. Rising zero-crossings as boundaries

* We detect indices `i` where `y[i] < 0` and `y[i+1] >= 0`.
* These crossings are used as *interior* boundaries to guide segmentation.

### 3.2. Full coverage of the original signal

To ensure **diffusion=0** plays back **identically** (within practical limits):

* The splitter includes a **head** segment `[0 : first_zc]` if the file doesn’t start at a crossing.
* All **middle** segments are `[zc[i] : zc[i+1]]`.
* A **tail** segment `[last_zc : end]` is included if the file doesn’t end at a crossing.

### 3.3. Minimum grain length without dropping audio

* Set via `--min-samples` (default `32`).
* Rather than **dropping** grains shorter than this, the splitter **merges adjacent segments** until each emitted grain is ≥ `min-samples` (except possibly the very last one).
* Result: **no samples lost**, preserving timing and content.

### 3.4. Grain files and manifest

* Grains are written as mono `WAV` files named: `00001234_grain-000567.wav`.

  * The leading number is **length in samples** (zero‑padded for sorting by length when needed).
  * The `grain-######` defines the **original order index**.
* `manifest.csv` contains start/end sample indices and times for each grain.

> **Playback order:** The player **sorts by `grain-<index>`**, not by the length prefix.

---

## 4) Player Architecture & Diffusion Model

### 4.1. Backbone (sequential cursor)

* A **gapless cursor** reads grains **back‑to‑back** in original order.
* This ensures **diffusion=0** reconstructs the original (centered mono, no panning or randomization).

### 4.2. Overlays (diffuse cloud)

* Independent **overlay voices** spawn **extra grains** according to a **Poisson process** (density controlled by `--base-rate` and **diffusion**).
* Overlays are **randomly panned** (equal‑power L/R) and can have **random gain**.
* Optionally, overlays can be biased to spawn **near the current sequential grain index** (`--overlay-neighborhood`) for a smeared, tape‑head‑adjacent feel.

### 4.3. Diffusion modes

* **`--diff-mode blend` (default):**

  * Crossfades the **backbone** down as diffusion rises, making room for the overlay cloud.
  * At `diffusion=1.0` the backbone is effectively **gone**—fully diffuse.
* **`--diff-mode additive`:**

  * Keeps the backbone at full level and **adds** overlays. Even at `1.0` you’ll still hear the original.

### 4.4. Sequential jumps (subtle chaos)

* At non‑zero diffusion, the sequential cursor occasionally **jumps forward** by a random amount (bounded, exponential distribution). This helps `0.3–0.7` feel like moving through the source with disruptions.

### 4.5. Soft limiter

* A gentle `tanh` soft clip sits on the master bus. Control drive via `--limiter-drive`.

---

## 5) Command Reference & Parameters

Below are all CLI options with roles, ranges, and guidance.

### Required

* `input` (positional): path to your audio file (m4a/wav/etc.).

### Splitting (happens only if grains folder is missing/empty)

* `--out <folder>`: Where to write grains (default: `<input_stem>_grains`).
* `--target-sr <int>`: Resample for splitting. `48000` default. Use `0` to keep native.
* `--min-samples <int>`: Minimum grain length **during splitting** (default `32`).

  * **Range:** 1–2048+ (feel free). Shorter = more grains; longer = fewer.
* `--normalize`: Peak-normalize before splitting (optional).
* `--trim-silence`: Trim leading/trailing silence before splitting (optional).

> **Tip:** For perfect reconstruction, avoid `--normalize` and `--trim-silence` unless you truly want them—both modify the original signal’s level/timing at the very edges.

### Playback & Diffusion

* `--sr <int>`: Playback sample rate (must match grains). Default `48000`.
* `--diffusion <float>`: **0.0 → 1.0**.

  * `0.0` = pure original (backbone only).
  * `0.5` = partial blend (overlay density and occasional jumps).
  * `1.0` = fully diffuse (backbone removed in **blend** mode).
* `--diff-mode {blend, additive}`: Crossfade out backbone (`blend`) or keep it (`additive`). Default `blend`.
* `--base-rate <float>`: Baseline overlay density (grains/sec). Default `120.0`.

  * Internally scales with diffusion: `overlay_rate ≈ base_rate * (0.25 + 1.75 * diffusion)`.
  * **Ranges:** 0–400+ (CPU & taste dependent). Higher = denser cloud.
* `--voices <int>`: Max **simultaneous overlay** voices. Default `128`.

  * **Ranges:** 10–300 (CPU dependent). If overlays don’t feel dense, increase this.
* `--overlay-neighborhood <int>`: Bias overlays near current sequential index.

  * `0` = fully random across the corpus; `10..50` = smeared locality; large values ≈ global again.
* `--grain-gain-db "<lo>,<hi>"`: Per‑overlay **gain randomization** (in dB). Default `"-9,0"`.

  * **Ranges:** try `-18,0` for noisier textures; `-6,0` for subtler.
  * In **blend** mode this **is not scaled** by diffusion (so overlays can dominate at high diffusion).
* `--pan-spread <float>`: 0.0–1.0. Wider stereo for overlays.
* `--gain <float>`: Master gain before limiter. Typical `0.6–0.9`.
* `--limiter-drive <float>`: Drive into `tanh` soft clip. Typical `1.0–1.4`.
* `--device <name|id>`: Select output device if needed.
* `--duration <seconds>`: Stop after N seconds (omit or `0` to run until Ctrl‑C).
* `--seed <int>`: Fix randomness for repeatability.

---

## 6) Example Presets

### 6.1. Reconstruction check (null‑ish test)

```bash
python granular_all_in_one_diffuse_blend.py "input.wav" --sr 48000 --diffusion 0.0 --duration 30
```

Listen and compare to original. For true null testing, see §8.3.

### 6.2. Steady smear with locality

```bash
python granular_all_in_one_diffuse_blend.py "input.wav" --sr 48000 \
  --diffusion 0.45 --base-rate 180 --voices 180 --overlay-neighborhood 24 \
  --grain-gain-db "-9,0" --pan-spread 1.0 --gain 0.8 --limiter-drive 1.2
```

### 6.3. Full wash

```bash
python granular_all_in_one_diffuse_blend.py "input.wav" --sr 48000 \
  --diffusion 1.0 --diff-mode blend --base-rate 280 --voices 220 \
  --grain-gain-db "-12,0" --pan-spread 1.0 --gain 0.7 --limiter-drive 1.3
```

---

## 7) Under the Hood (Deep Dive)

### 7.1. Why rising zero-crossings?

Starting grains at rising zero-crossings (**negative → non‑negative**) reduces boundary clicks without envelopes. Splitting on alternating rising/falling crossings can also be musical; this tool uses rising by default and **merges** short residuals to avoid losses.

### 7.2. Maintaining identity at diffusion=0

* **Head & tail inclusion** ensures no initial/final audio is dropped.
* **Merging \<min-samples** prevents "missing" tiny segments.
* **Gapless cursor** fills each audio callback by stitching grain boundaries mid‑buffer when necessary—no block‑aligned gaps.

### 7.3. Diffusion dynamics

* **Backbone mix** decreases as diffusion rises (in **blend** mode) so overlays can fully replace it at `1.0`.
* **Overlay density** increases with diffusion using a Poisson process, which sounds natural/stochastic.
* **Sequential jumps** add macro‑structure disorder for `0.3–0.7` without immediately going to chaos.
* **Neighborhood bias** focuses overlays near the current grain, generating a “timesmear” that still references local content.

### 7.4. Stereo & gain

* **Equal‑power panning** (`cos/sin`) keeps apparent loudness consistent as pan changes.
* Per‑overlay gain is random within `--grain-gain-db`. In **blend** mode, this is **not scaled** by diffusion to allow the diffuse field to dominate.

---

## 8) Troubleshooting & Validation

### 8.1. No sound / device issues

* Try selecting a device: `--device "Built-in Output"` (see `sounddevice.query_devices()` in a Python REPL).
* Check macOS privacy settings.

### 8.2. Pitch/tempo surprises

* Confirm `--sr` matches the grains’ actual samplerate (default splitting is 48 kHz).
* Ableton/DAWs may resample or warp; disable warping for simple loop tests.

### 8.3. Null test (optional export)

To prove reconstruction:

1. Use the splitter output and **concatenate** grains in order offline (a small separate script can render a `reconstructed.wav`).
2. In your DAW, invert the polarity of `reconstructed.wav` and sum with the original. Close to silence = success (within float quantization differences).

### 8.4. Pops or harshness at high diffusion

* Increase `--voices` so overlays don’t get cut short.
* Lower `--grain-gain-db` top end (e.g., `-15, -3`).
* Adjust `--limiter-drive` and `--gain` to taste.

### 8.5. CPU constraints

* Reduce `--base-rate` and/or `--voices`.
* Increase buffer size in your system audio settings if needed.

---

## 9) Design Choices & Alternatives

* **No windowing:** We rely on zero‑cross starting points. For harsher material, short per‑grain fades could be added.
* **Rising crossings only:** Simpler and effective; future option could include `falling` or `alternate`.
* **Simple soft clip:** Fast and musical. You could swap in a more sophisticated limiter if needed.
* **Poisson spawning:** Natural density variation; a regular clock is possible but tends to sound more mechanical.

---

## 10) Reference: Full CLI

```
usage: granular_synthesis.py [-h] [--out OUT] [--target-sr TARGET_SR]
                            [--min-samples MIN_SAMPLES] [--normalize]
                            [--trim-silence] [--sr SR] [--diffusion DIFFUSION]
                            [--diff-mode {blend,additive}] [--base-rate BASE_RATE]
                            [--voices VOICES] [--grain-order {original,desc,asc}]
                            [--gain GAIN] [--limiter-drive LIMITER_DRIVE]
                            [--pan-spread PAN_SPREAD] [--grain-gain-db GRAIN_GAIN_DB]
                            [--overlay-neighborhood OVERLAY_NEIGHBORHOOD]
                            [--device DEVICE] [--duration DURATION] [--seed SEED]
                            input
```

**Key defaults:**

* `--min-samples 32`, `--target-sr 48000`, `--sr 48000`
* `--diffusion 0.0`, `--diff-mode blend`
* `--base-rate 120.0`, `--voices 128`
* `--grain-gain-db "-9,0"`, `--pan-spread 1.0`
* `--gain 0.8`, `--limiter-drive 1.0`

---

## 11) Roadmap / Optional Enhancements

* Splitter modes: **falling** or **alternating** zero‑crossings.
* Per‑grain **random pitch** (resampling) and **micro‑offset** of start.
* **Time‑stretch** density normalization (so perceived loudness stays flatter across different grain length distributions).
* Export utilities: **reconstructed.wav** and **diffuse renders**.

---

## 12) Credits & License

This tool strings together common audio Python libraries (**librosa**, **soundfile**, **sounddevice**, **numpy**) and classic granular ideas (zero‑cross slicing, Poisson triggering, equal‑power panning) with some quality‑of‑life engineering (gapless cursor, head/tail inclusion, blend‑mode diffusion). Use freely in your projects.
