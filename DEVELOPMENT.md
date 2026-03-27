# Granular Zero-Crossing Synthesis — Development Plan

## Project Vision

A novel approach to musique concrete: splitting audio at **rising zero-crossings** to create a lossless, signal-adaptive grain decomposition. Grains whose durations encode pitch, can perfectly reconstruct the original, and serve as a palette for granular resynthesis via diffusion, Tonnetz visualisation, and cellular automata.

Three fronts advancing simultaneously:
1. **Academic paper** — document the technique, get peer review, establish priority
2. **Web demo** — interactive browser-based demonstration (companion to paper)
3. **Hardware integration** — feed into the Tonnetz product line (TZ7 → desktop synth)

---

## Core Technical Ideas

### 1. Rising Zero-Crossing Decomposition
- Detect rising zero-crossings: `y[n] < 0 AND y[n+1] >= 0`
- Each grain is a full waveform cycle (rising-to-rising)
- Two-pass merge algorithm: no samples dropped, no audio lost
- `min_samples` parameter controls minimum grain length (default: 32)
- **Key property**: concatenating grains in order = original signal (SNR = infinity)

### 2. Duration-to-MIDI Mapping
- `midi = 60 + 12 * log2(d_ref / duration)` where `d_ref = 0.00382s` = middle C
- Shorter grains → higher MIDI, longer → lower
- The recording's spectral content determines its own harmonic palette
- Pitch class `pc = midi % 12` gives chromatic categorisation

### 3. Diffusion Continuum (0.0 → 1.0)
- **Backbone cursor**: sequential playback through grains in order
- **Overlay cloud**: Poisson-spawned grains from cursor neighbourhood
- **Mix**: `out = (1 - diffusion) * backbone + diffusion * overlay`
- At 0: exact reconstruction. At 1: dense granular cloud
- Soft limiting via `tanh()` prevents clipping

### 4. Tonnetz Grid Mapping
- Formula: `MIDI = 3*x + 4*y` (x = minor thirds, y = major thirds)
- Multiple cells share the same MIDI → diagonal bands across grid
- Active grain highlights all cells matching its exact MIDI number
- Pitch classes colour-coded by circle of fifths hue wheel

### 5. Cellular Automata Sequencer
- Conway's Game of Life over the Tonnetz grid
- Cell births → trigger grain playback for that MIDI
- Cell deaths → silence the voice
- Scale filtering restricts births to specified musical scales
- Three modes: single, single-loop, different-loop

---

## Prior Art & Positioning

### Trevor Wishart — Waveset Transformations (1990s, CDP)
- Segments between ALL zero-crossings (rising AND falling) → half-cycle wavesets
- Transformations: reversal, shuffling, averaging, substitution
- Implemented in CDP, SuperCollider (`Wavesets` class), Max/MSP
- **Our differences**:
  1. Rising crossings only → full-cycle grains, more musically coherent
  2. Merge short segments → lossless, perfect reconstruction
  3. Duration → MIDI mapping → harmonic palette from the recording itself
  4. Real-time diffusion continuum (Wishart = offline batch)
  5. Tonnetz + cellular automata as generative sequencer

### Dario Sanfilippo (2019-2020)
- Blog posts on zero-crossing granular processing in Faust
- Derivative analysis and Lagrange polynomials for smoother boundaries
- Open-source but no formal paper, no systematic evaluation

### Curtis Roads — "Microsound" (2001)
- Foundational granular synthesis text
- Fixed-window paradigm (10-100ms windows with envelopes)
- Our method is signal-adaptive, no windowing needed

### Gap / Novelty Claim
No published work combining:
- Lossless zero-crossing decomposition
- Real-time diffusion control
- Harmonic Tonnetz mapping
- Emergent cellular automata sequencing

---

## Open Research Questions & Ideas

### Diffusion Duration Problem
**Observation**: increasing diffusion drastically reduces how long the sample lasts before it loops, because the backbone cursor only jumps FORWARD, racing through the corpus.

**Proposed solutions** (in priority order):

1. **Bidirectional jumps** — randomly jump forward OR backward. Cursor meanders instead of racing ahead. Simplest fix, preserves diffusion character.

2. **Proportional grain weighting** — when selecting overlays or jump targets, weight longer grains more heavily. Counteracts the natural bias toward high-frequency (short) grains in mixed-spectrum audio. Better musical balance.

3. **Brownian/pendulum cursor** — random walk instead of forward jumps. Steps can be positive or negative. Cursor wanders around a neighbourhood rather than advancing to the end.

4. **Decouple cursor speed from diffusion** — backbone always advances at natural rate. Only overlays get randomised. At diffusion=1 you'd still hear the backbone crawling sequentially underneath the cloud.

5. **Proportional slowdown** — as diffusion increases, cursor sometimes repeats a grain instead of advancing. Probability of repeat proportional to diffusion.

**Recommendation**: Combine bidirectional jumps (fixes the racing) with proportional grain weighting (fixes the frequency bias).

### Future Synthesis Ideas

6. **Multi-source cross-synthesis** — load multiple recordings, interleave their grains. A voice recording through a texture of ocean waves.

7. **Spectral morphing at boundaries** — instead of hard grain cuts, crossfade between adjacent grains using spectral interpolation. Smooth transitions even at high diffusion.

8. **Pitch-shifted grain clouds** — the Tonnetz mapping suggests pitch relationships. Could transpose grains to create harmonic intervals: play a C grain and simultaneously pitch-shift another grain to form a major third (E cell).

9. **Grain density as spatial parameter** — map overlay density to spatial position. Dense regions in the Tonnetz could pan to specific stereo/ambisonics positions.

10. **Recording-adaptive scales** — analyse which pitch classes dominate the grain corpus and automatically derive a scale for the cellular automata filter. The recording determines its own harmonic rules.

### Evaluation Extensions (for DAFx26)
- MUSHRA listening tests for perceptual quality across diffusion continuum
- Formal comparison with SuperCollider Wavesets implementation
- Latency measurements for real-time performance
- Perceptual evaluation of grain boundary quality (ABX tests)

---

## Front 1: Research Paper

### Target: SMC 2026 (Zagreb, Nov 5-7) — Deadline: March 27, 2026
- Max 8 pages, LaTeX template (IEEE bibliography style)
- Single-blind review, EasyChair submission
- URL: https://smc26.mbz.hr/en/

### Paper Structure
1. Introduction — musique concrete context, fixed-window limitations, ZC alternative
2. Method — ZC detection, merging, MIDI mapping, diffusion, Tonnetz, cellular automata
3. Evaluation — null test, boundary comparison, CPU benchmarks
4. Implementation — Python toolkit, web demo
5. Artistic Applications — examples with different source material
6. Conclusions & Future Work

### Status
- [x] Downloaded SMC 2026 LaTeX template
- [x] Full paper draft (paper/smc2026template.tex)
- [x] Bibliography with 12 references (paper/smc2026bib.bib)
- [x] Null test evaluation script (paper/evaluation/null_test.py)
- [x] Boundary comparison script (paper/evaluation/boundary_compare.py)
- [x] Ran evaluations on 5 real audio files
- [x] Filled in all evaluation tables with real data
- [x] Compiles cleanly with tectonic
- [ ] Record audio examples (3-4 sources x 5 diffusion levels)
- [ ] Get informal feedback from 2-3 musician colleagues
- [ ] Fill in author details, GitHub URL, acknowledgements
- [ ] Final revision pass
- [ ] Submit by March 27

### Evaluation Results Summary

**Null test** (all 5 files, min_samples=32, 48kHz):
| Source | Duration | Grains | Mean grain | Split time | Reconstruction |
|--------|----------|--------|-----------|------------|---------------|
| ethnoGeneve | 98.6s | 71,856 | 1.37ms | 58ms | Perfect (SNR=inf) |
| HestonAvenue | 43.7s | 44,127 | 0.99ms | 42ms | Perfect |
| StMargaretsTer | 90.6s | 32,081 | 2.82ms | 40ms | Perfect |
| Whistle | 7.6s | 8,009 | 0.95ms | 24ms | Perfect |
| Reverbertable | 17.8s | 11,947 | 1.49ms | 29ms | Perfect |

Throughput: ~81M samples/sec (~1600x real-time at 48kHz)

**Boundary comparison** (ZC vs fixed-window 1024):
| Source | Boundary Amplitude FW/ZC | Energy Discontinuity FW/ZC |
|--------|--------------------------|---------------------------|
| ethnoGeneve | 4.8x | 1.0x |
| HestonAvenue | 2.8x | 1.2x |
| StMargaretsTer | 11.7x | 1.5x |
| Whistle | 3.4x | 1.3x |
| Reverbertable | 3.2x | 1.1x |

ZC boundaries have 3-12x lower absolute amplitude at cut points.

### Follow-up Submissions
- **DAFx26** (MIT, Sept 2026) — expand with MUSHRA listening tests
- **ICMC 2026** (Hamburg) — if deadline permits

---

## Front 2: Web Demo

### Phase A: Standalone Demo (companion to paper)
Location: `granular/web/`

### Architecture
```
web/
├── index.html           # Single page app
├── style.css            # Dark monospace theme
├── main.js              # UI controller, waveform canvas, animation loop
├── audio-engine.js      # AudioWorklet host + AnalyserNode
├── grain-worklet.js     # AudioWorkletProcessor (backbone + overlays)
├── splitter.js          # Zero-crossing detection (Web Worker)
├── tonnetz.js           # Tonnetz hex grid renderer
├── vite.config.js       # Vite bundler config
└── public/
    ├── grain-worklet.js # Static copy for worklet loading
    └── splitter.js      # Static copy for worker loading
```

### Status
- [x] Scaffold project with Vite
- [x] Port zero-crossing detection to JS (Web Worker)
- [x] Waveform display with pitch-class-coloured grain boundaries
- [x] AudioWorklet grain playback with diffusion slider
- [x] Tonnetz grid (MIDI = 3*x + 4*y, y-flipped, MIDI numbers visible)
- [x] Grain statistics panel + MIDI histogram
- [x] Live output waveform (AnalyserNode)
- [x] Playback cursor on static waveform
- [x] Diffusion / gain / rate / voices controls
- [ ] Fix diffusion duration problem (see Open Research Questions)
- [ ] Deploy to GitHub Pages
- [ ] Link from paper

### Phase B: Ecosystem Integration (post-SMC)
- Add "Granular" mode to existing TZ web panel
- Reuse existing hex grid renderer (91-cell layout)
- Grain playback drives LED visualisation via MIDI CC protocol
- New CCs for: diffusion level, grain selection mode, source selection

---

## Front 3: Hardware Integration

### Phase A: ESP32-S3 Grain Engine (for TZ7)
- `granular_splitter_packed.py` already exports packed PCM + binary manifest
- Implement C grain playback engine on ESP32-S3
- I2S audio output, LED grid shows active pitch class
- Controlled via MIDI CC protocol

**Constraints**:
- PSRAM: 2-8MB (limits corpus size)
- CPU: dual-core 240MHz (sufficient for sequential + modest overlays)
- Flash: 8MB (~40s of 16-bit 48kHz mono)

### Phase B: Desktop Synth (FPGA/PIO)
- RP2350 PIO or FPGA (iCE40) for 91+ voice polyphony
- Each Tonnetz cell = potential grain voice
- Full diffusion engine with per-cell grain clouds
- Longer-term R&D, informed by ESP32 learnings

---

## Timeline

### Week 1 (Feb 21-28) — DONE
- [x] SMC template + paper draft
- [x] Evaluation scripts (null test, boundary compare)
- [x] Web demo scaffold + all core features
- [x] Tonnetz grid with MIDI numbers
- [x] Live output visualiser

### Week 2 (Mar 1-7) — IN PROGRESS
- [ ] Fix diffusion duration (bidirectional jumps + grain weighting)
- [ ] Record audio examples for paper
- [ ] Get colleague feedback
- [ ] Polish web demo

### Week 3 (Mar 8-13) — UPCOMING
- [ ] Deploy web demo to GitHub Pages
- [ ] Final paper revision
- [ ] Submit to SMC 2026

### Post-SMC
- [ ] ESP32 grain engine prototype
- [ ] Ecosystem panel integration
- [ ] DAFx26 expansion (MUSHRA tests)

---

## Key Files & Resources

### This Project
- `diffuse/01_granular_synthesis.py` — core splitter + diffusion player
- `diffuse/granular_splitter_packed.py` — ESP32 packed exporter
- `tonnetz/02_play_grains_tonnetz_seamless.py` — Tonnetz visualisation
- `cellular/tonnetz_granulatoma.py` — cellular automata player
- `paper/smc2026template.tex` — SMC 2026 paper draft
- `paper/evaluation/` — evaluation scripts
- `web/` — interactive browser demo

### Tonnetz Ecosystem (`/Users/tom/projects/tonnetz/Ecosystem/`)
- `firmware/components/tonnetz_core/` — grid mapping, cellular automata
- `web/app/` — existing web config panel
- `firmware/docs/MIDI_CC_PROTOCOL.md` — CC assignments

### References
- Wishart, T. — "Audible Design" (1994), "Sounds Fun" (1993)
- Sanfilippo, D. — Zero-crossing granular processing in Faust (2019)
- Roads, C. — "Microsound" (2001)
- Xenakis, I. — "Formalized Music" (1971)
- Gabor, D. — "Acoustical Quanta and the Theory of Hearing" (1947)
- Euler, L. — Tonnetz (1739)
- Cohn, R. — "Neo-Riemannian Operations" (1997)
- Gardner, M. — Game of Life (1970)

### Conferences
- SMC 2026: https://smc26.mbz.hr/en/ — deadline March 27
- DAFx26: https://dafx26.mit.edu/ — deadline TBD (~March-April)
- ICMC 2026: Hamburg — deadline TBD
