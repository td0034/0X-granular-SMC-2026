/**
 * grain-worklet.js — AudioWorkletProcessor for granular playback
 *
 * Audio architecture (two parallel layers mixed by a single `diffusion` knob):
 *
 *   **Backbone** — A sequential cursor walks through grains in order,
 *   reconstructing the original signal. At each grain boundary, the cursor
 *   may randomly jump to a nearby grain (probability = diffusion).
 *
 *   **Overlay cloud** — A Poisson process spawns short grains from the
 *   neighborhood of the backbone cursor, with random equal-power stereo
 *   panning. Spawn rate scales with diffusion.
 *
 *   **Mix** — output = (1 − diffusion) * backbone + diffusion * overlays.
 *   At diffusion=0 the output is the unmodified original signal;
 *   at diffusion=1 it is entirely the stochastic overlay cloud.
 *
 *   **Soft limiter** — tanh() applied to final output to prevent clipping
 *   when overlays stack up.
 *
 * Two source modes:
 *   - 'classic': single audio file split into grains (structure = corpus)
 *   - 'harmonic': separate structure (grain ordering) and corpus (grain pool),
 *     enabling timbral transplant between sources
 *
 * Runs in the AudioWorklet thread — no access to DOM or main-thread globals.
 * Uses a xorshift PRNG for fast, deterministic randomness without importing
 * Math.random() (which may not be available in all worklet implementations).
 */

class GrainProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    /** @type {Float32Array[]} Grain sample buffers (classic mode) */
    this.grains = [];
    this.grainCount = 0;

    // Backbone cursor — current position within the grain sequence
    this.cursorIndex = 0;  // which grain in the sequence
    this.cursorPos = 0;    // sample offset within that grain

    /** @type {Array<{buf: Float32Array, pos: number, l: number, r: number, g: number}>} */
    this.overlays = [];

    // Parameters (set via messages from the main thread)
    this.diffusion = 0;    // 0 = faithful playback, 1 = fully stochastic
    this.gain = 0.8;
    this.baseRate = 120;   // overlay spawn rate in grains/sec (before diffusion scaling)
    this.maxVoices = 128;  // polyphony cap for overlays
    this.playing = false;
    this.activeGrainIndex = 0; // reported to main thread for UI highlight

    // Harmonic mode: structure defines playback order, corpus provides the grain pool
    this.mode = 'classic';
    /** @type {Float32Array[]} Corpus grain buffers (harmonic mode) */
    this.corpus = [];
    /** @type {number[]} Indices into this.corpus, defining playback order */
    this.structureSeq = [];
    this.structureLen = 0;

    /** @type {Array<{buf: Float32Array, pos: number}>} Click-triggered grains (play even when stopped) */
    this.oneShots = [];

    // Throttle activeGrain messages to ~15 Hz (every 25th 128-sample block)
    this.msgCounter = 0;
    this.msgInterval = 25;

    // xorshift32 PRNG state — seeded with an arbitrary nonzero value
    this.rngState = 12345;

    this.port.onmessage = (e) => this.handleMessage(e.data);
  }

  /** Handle control messages from the main thread via MessagePort. */
  handleMessage(msg) {
    switch (msg.type) {
      case 'loadGrains':
        this.grains = msg.grains;
        this.grainCount = this.grains.length;
        this.mode = 'classic';
        this.cursorIndex = 0;
        this.cursorPos = 0;
        this.overlays = [];
        break;
      case 'setDiffusion':
        this.diffusion = msg.value;
        break;
      case 'setGain':
        this.gain = msg.value;
        break;
      case 'setBaseRate':
        this.baseRate = msg.value;
        break;
      case 'setMaxVoices':
        this.maxVoices = msg.value;
        break;
      case 'play':
        this.playing = true;
        this.cursorIndex = 0;
        this.cursorPos = 0;
        this.overlays = [];
        break;
      case 'stop':
        this.playing = false;
        this.overlays = [];
        break;
      case 'loadHarmonicMix':
        this.corpus = msg.corpus;
        this.structureSeq = msg.structureSequence;
        this.structureLen = this.structureSeq.length;
        this.mode = 'harmonic';
        this.cursorIndex = 0;
        this.cursorPos = 0;
        this.overlays = [];
        break;
      case 'triggerGrain': {
        const grain = this.grains[msg.index];
        if (grain && grain.length > 0) {
          this.oneShots.push({ buf: grain, pos: 0 });
        }
        break;
      }
    }
  }

  /**
   * xorshift32 PRNG — returns a uniform float in [0, 1).
   * Fast and deterministic; avoids reliance on Math.random()
   * which is not guaranteed in all AudioWorklet implementations.
   * The >>> 0 coerces to unsigned 32-bit before dividing by 2^32.
   */
  random() {
    this.rngState ^= this.rngState << 13;
    this.rngState ^= this.rngState >> 17;
    this.rngState ^= this.rngState << 5;
    return (this.rngState >>> 0) / 4294967296;
  }

  /**
   * Exponential random variate via inverse-transform sampling.
   * Returns a value with mean = scale (memoryless distribution).
   * Used for backbone jump distances — larger scale = wider jumps.
   * @param {number} scale - Mean of the exponential distribution
   */
  randomExp(scale) {
    return -scale * Math.log(1 - this.random());
  }

  /**
   * Poisson random variate via Knuth's algorithm.
   * Returns the number of events in an interval where the expected count = lambda.
   * Used to decide how many overlay grains to spawn per audio block.
   *
   * Note: O(lambda) runtime — fine for the small lambda values used here
   * (typically < 5), but would need a different algorithm for large lambda.
   *
   * @param {number} lambda - Expected number of events
   * @returns {number} Non-negative integer sample from Poisson(lambda)
   */
  randomPoisson(lambda) {
    const L = Math.exp(-lambda);
    let k = 0;
    let p = 1;
    do {
      k++;
      p *= this.random();
    } while (p > L);
    return k - 1;
  }

  /**
   * Stochastic backbone jump — called at each grain boundary.
   *
   * With probability = diffusion, the cursor jumps to a nearby grain
   * instead of advancing sequentially. Jump mechanics:
   *
   *   1. Jump probability = diffusion (0 = never jump, 1 = always jump)
   *   2. Jump distance drawn from 1 + Exp(1 + 10*diffusion):
   *      - At low diffusion: mean step ≈ 2 (small local shuffles)
   *      - At high diffusion: mean step ≈ 12 (wide leaps)
   *   3. Distance capped at 10% of sequence length to avoid
   *      completely uncorrelated jumps
   *   4. Direction is 50/50 forward or backward (bidirectional)
   *   5. Index wraps around (modular arithmetic) — the sequence is circular
   */
  maybeJump() {
    const seqLen = this.mode === 'harmonic' ? this.structureLen : this.grainCount;
    if (this.diffusion <= 0 || seqLen === 0) return;
    if (this.random() < this.diffusion) {
      const maxJump = Math.max(1, Math.floor(0.1 * seqLen));
      let step = 1 + Math.floor(this.randomExp(1 + this.diffusion * 10));
      step = Math.min(step, maxJump);
      if (this.random() < 0.5) step = -step;
      // Positive modulo for safe wraparound (JS % can return negative)
      this.cursorIndex = ((this.cursorIndex + step) % seqLen + seqLen) % seqLen;
      this.cursorPos = 0;
    }
  }

  /**
   * Render the backbone (sequential grain cursor) into a mono buffer.
   * Fills exactly `frames` samples, advancing through grains and
   * potentially jumping at grain boundaries via maybeJump().
   *
   * @param {Float32Array} out - Output buffer to fill (mono)
   * @param {number} frames - Number of samples to render (typically 128)
   */
  renderBackbone(out, frames) {
    if (this.mode === 'harmonic') {
      this._renderBackboneHarmonic(out, frames);
    } else {
      this._renderBackboneClassic(out, frames);
    }
  }

  /** Backbone render for classic mode — grains are played in array order. */
  _renderBackboneClassic(out, frames) {
    if (this.grainCount === 0) return;
    let w = 0; // write position in output buffer
    while (w < frames) {
      const g = this.grains[this.cursorIndex];
      if (!g || g.length === 0) {
        this.cursorIndex = (this.cursorIndex + 1) % this.grainCount;
        this.cursorPos = 0;
        continue;
      }
      const remain = g.length - this.cursorPos;
      const need = frames - w;
      const take = Math.min(remain, need);
      for (let i = 0; i < take; i++) {
        out[w + i] = g[this.cursorPos + i];
      }
      w += take;
      this.cursorPos += take;
      if (this.cursorPos >= g.length) {
        // Grain finished — advance and consider a stochastic jump
        this.cursorIndex = (this.cursorIndex + 1) % this.grainCount;
        this.cursorPos = 0;
        this.maybeJump();
      }
    }
    this.activeGrainIndex = this.cursorIndex;
  }

  /**
   * Backbone render for harmonic mode — structureSeq defines the grain
   * ordering, with each entry being an index into the corpus pool.
   * This allows the playback order of one recording to drive the timbral
   * content of another.
   */
  _renderBackboneHarmonic(out, frames) {
    if (this.structureLen === 0 || this.corpus.length === 0) return;
    let w = 0;
    while (w < frames) {
      const bufIdx = this.structureSeq[this.cursorIndex];
      const g = this.corpus[bufIdx];
      if (!g || g.length === 0) {
        this.cursorIndex = (this.cursorIndex + 1) % this.structureLen;
        this.cursorPos = 0;
        continue;
      }
      const remain = g.length - this.cursorPos;
      const need = frames - w;
      const take = Math.min(remain, need);
      for (let i = 0; i < take; i++) {
        out[w + i] = g[this.cursorPos + i];
      }
      w += take;
      this.cursorPos += take;
      if (this.cursorPos >= g.length) {
        this.cursorIndex = (this.cursorIndex + 1) % this.structureLen;
        this.cursorPos = 0;
        this.maybeJump();
      }
    }
    this.activeGrainIndex = this.cursorIndex;
  }

  /**
   * Return the grain buffer pool for the current mode.
   * In classic mode the pool is this.grains; in harmonic mode it's this.corpus.
   * @returns {{ pool: Float32Array[], count: number }}
   */
  _getGrainPool() {
    if (this.mode === 'harmonic' && this.corpus.length > 0) {
      return { pool: this.corpus, count: this.corpus.length };
    }
    return { pool: this.grains, count: this.grainCount };
  }

  /**
   * Spawn overlay grains for this audio block via a Poisson process.
   *
   * Spawn rate formula:
   *   effectiveRate = baseRate * (0.25 + 1.75 * diffusion)
   *   - At diffusion=0: rate = baseRate * 0.25 (sparse, but overlays are
   *     mixed at 0 amplitude so inaudible — see process() mix formula)
   *   - At diffusion=1: rate = baseRate * 2.0 (dense cloud)
   *
   * Expected spawns per block:
   *   lambda = effectiveRate * (frames / sampleRate)
   *   Actual count drawn from Poisson(lambda), capped by maxVoices.
   *
   * Grain selection: each overlay picks the longest grain from up to 4
   * random candidates within ±5% of the sequence around the backbone
   * cursor. Preferring longer grains avoids excessively short clicks
   * and produces a smoother texture.
   *
   * Panning: equal-power stereo via cos/sin of a random angle in [0, π/2].
   * Gain is randomized in [0.3, 1.0] for natural variation.
   *
   * @param {number} frames - Block size in samples
   */
  spawnOverlays(frames) {
    const { pool, count } = this._getGrainPool();
    if (count === 0) return;
    const seqLen = this.mode === 'harmonic' ? this.structureLen : count;

    // Poisson rate scales with diffusion: more diffusion = denser cloud
    const rate = this.baseRate * (0.25 + 1.75 * this.diffusion);
    const expected = rate * frames / sampleRate;
    const k = Math.min(this.randomPoisson(expected), Math.max(0, this.maxVoices - this.overlays.length));

    for (let i = 0; i < k; i++) {
      // Search neighborhood: ±5% of sequence length around cursor
      const neighborhood = Math.max(1, Math.floor(seqLen * 0.05));

      // Pick the longest grain from a few random candidates (avoids tiny clicks)
      let bestIdx = -1;
      let bestLen = 0;
      const tries = Math.min(4, neighborhood);
      for (let t = 0; t < tries; t++) {
        const delta = Math.floor(this.random() * neighborhood * 2) - neighborhood;
        const seqIdx = ((this.cursorIndex + delta) % seqLen + seqLen) % seqLen;
        const candidate = this.mode === 'harmonic' ? this.structureSeq[seqIdx] : seqIdx;
        const g = pool[candidate];
        if (g && g.length > bestLen) {
          bestLen = g.length;
          bestIdx = candidate;
        }
      }
      if (bestIdx < 0) continue;
      const grain = pool[bestIdx];
      if (!grain || grain.length === 0) continue;

      // Equal-power stereo panning: L=cos(θ), R=sin(θ), θ ∈ [0, π/2]
      const pan = this.random();
      const angle = pan * Math.PI / 2;
      const gainVar = 0.3 + this.random() * 0.7;

      this.overlays.push({
        buf: grain,
        pos: 0,
        l: Math.cos(angle),
        r: Math.sin(angle),
        g: gainVar,
      });
    }
  }

  /**
   * Render all active overlay grains additively into stereo buffers.
   * Each overlay has pre-computed per-channel gains (l, r, g) from
   * equal-power panning. Finished overlays are removed in-place.
   *
   * @param {Float32Array} L - Left channel accumulator (additive)
   * @param {Float32Array} R - Right channel accumulator (additive)
   * @param {number} frames - Block size in samples
   */
  renderOverlays(L, R, frames) {
    let i = 0;
    while (i < this.overlays.length) {
      const o = this.overlays[i];
      const n = Math.min(frames, o.buf.length - o.pos);
      if (n <= 0) {
        this.overlays.splice(i, 1);
        continue;
      }
      const gl = o.l * o.g; // combined left gain (pan * random amplitude)
      const gr = o.r * o.g; // combined right gain
      for (let j = 0; j < n; j++) {
        const s = o.buf[o.pos + j];
        L[j] += s * gl;
        R[j] += s * gr;
      }
      o.pos += n;
      if (o.pos >= o.buf.length) {
        this.overlays.splice(i, 1);
      } else {
        i++;
      }
    }
  }

  /**
   * Render one-shot grains (triggered by UI clicks) into the output.
   * These are additive and center-panned, and play regardless of
   * whether the main transport is running.
   *
   * @param {Float32Array} outL - Left output channel (additive)
   * @param {Float32Array} outR - Right output channel (additive)
   * @param {number} frames - Block size in samples
   */
  renderOneShots(outL, outR, frames) {
    let i = 0;
    while (i < this.oneShots.length) {
      const o = this.oneShots[i];
      const n = Math.min(frames, o.buf.length - o.pos);
      if (n <= 0) {
        this.oneShots.splice(i, 1);
        continue;
      }
      for (let j = 0; j < n; j++) {
        const s = o.buf[o.pos + j] * this.gain;
        outL[j] += s;
        outR[j] += s;
      }
      o.pos += n;
      if (o.pos >= o.buf.length) {
        this.oneShots.splice(i, 1);
      } else {
        i++;
      }
    }
  }

  /**
   * AudioWorkletProcessor callback — called once per 128-sample block.
   *
   * Signal flow:
   *   1. Backbone → mono buffer (sequential grains, with stochastic jumps)
   *   2. Overlay cloud → stereo L/R buffers (Poisson-spawned grains)
   *   3. Crossfade mix:  out = (1-diffusion)*backbone + diffusion*overlays
   *      - diffusion=0: pure backbone (original signal reconstructed)
   *      - diffusion=1: pure overlay cloud (fully stochastic texture)
   *   4. One-shot grains added on top (UI click-to-play, always audible)
   *   5. tanh() soft limiter on final output (prevents hard clipping
   *      when many overlays stack up; transparent at normal levels
   *      since tanh(x) ≈ x for |x| << 1)
   *
   * @returns {boolean} Always true (keeps processor alive)
   */
  process(inputs, outputs, parameters) {
    const output = outputs[0];
    const outL = output[0];
    const outR = output[1] || outL; // mono fallback if no right channel
    const frames = outL.length;     // typically 128

    const hasOneShots = this.oneShots.length > 0;
    const hasAudio = this.mode === 'harmonic'
      ? (this.structureLen > 0 && this.corpus.length > 0)
      : this.grainCount > 0;
    const isPlaying = this.playing && hasAudio;

    if (!isPlaying && !hasOneShots) {
      return true; // silence — output buffers are already zeroed
    }

    if (isPlaying) {
      // 1. Render backbone into a mono buffer
      const mono = new Float32Array(frames);
      this.renderBackbone(mono, frames);

      // 2. Spawn and render overlay cloud into stereo buffers
      const L = new Float32Array(frames);
      const R = new Float32Array(frames);

      if (this.diffusion > 0) {
        this.spawnOverlays(frames);
        this.renderOverlays(L, R, frames);
      }

      // 3. Crossfade: backbone (mono, center-panned) vs overlays (stereo)
      const bmix = 1 - this.diffusion; // backbone weight
      const omix = this.diffusion;     // overlay weight

      for (let i = 0; i < frames; i++) {
        outL[i] = (L[i] * omix + mono[i] * bmix) * this.gain;
        outR[i] = (R[i] * omix + mono[i] * bmix) * this.gain;
      }

      // Report active grain to main thread for UI highlight (throttled to ~15 Hz)
      this.msgCounter++;
      if (this.msgCounter >= this.msgInterval) {
        this.msgCounter = 0;
        this.port.postMessage({ type: 'activeGrain', index: this.activeGrainIndex });
      }
    }

    // 4. Add one-shot grains (works whether transport is playing or not)
    if (hasOneShots) {
      this.renderOneShots(outL, outR, frames);
    }

    // 5. Soft-limit with tanh to prevent clipping from overlay accumulation
    for (let i = 0; i < frames; i++) {
      outL[i] = Math.tanh(outL[i]);
      outR[i] = Math.tanh(outR[i]);
    }

    return true;
  }
}

registerProcessor('grain-processor', GrainProcessor);
