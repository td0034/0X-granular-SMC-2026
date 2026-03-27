/**
 * grain-worklet.js — AudioWorkletProcessor for granular playback
 *
 * Implements:
 *   - Sequential backbone cursor with optional random jumps
 *   - Overlay cloud with Poisson spawning and equal-power panning
 *   - Diffusion parameter blending backbone vs overlays
 */

class GrainProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.grains = [];      // Array of Float32Array grain buffers
    this.grainCount = 0;

    // Backbone cursor
    this.cursorIndex = 0;
    this.cursorPos = 0;

    // Overlays
    this.overlays = [];

    // Parameters
    this.diffusion = 0;
    this.gain = 0.8;
    this.baseRate = 120;
    this.maxVoices = 128;
    this.playing = false;
    this.activeGrainIndex = 0;

    // Harmonic mixing
    this.mode = 'classic';    // 'classic' or 'harmonic'
    this.corpus = [];         // Array of Float32Array (corpus grain buffers)
    this.structureSeq = [];   // Array of int (corpus buffer indices)
    this.structureLen = 0;

    // One-shot grains (triggered by click, play even when stopped)
    this.oneShots = [];

    // Message throttle (send ~15 updates/sec instead of every 128-sample block)
    this.msgCounter = 0;
    this.msgInterval = 25; // send every 25th process() call ≈ 15Hz at 128 samples/block

    // PRNG state (simple xorshift for determinism in worklet)
    this.rngState = 12345;

    this.port.onmessage = (e) => this.handleMessage(e.data);
  }

  handleMessage(msg) {
    switch (msg.type) {
      case 'loadGrains':
        this.grains = msg.grains; // Array of Float32Array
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

  // Simple fast random [0, 1)
  random() {
    this.rngState ^= this.rngState << 13;
    this.rngState ^= this.rngState >> 17;
    this.rngState ^= this.rngState << 5;
    return (this.rngState >>> 0) / 4294967296;
  }

  // Exponential random variate
  randomExp(scale) {
    return -scale * Math.log(1 - this.random());
  }

  // Poisson random variate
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

  maybeJump() {
    const seqLen = this.mode === 'harmonic' ? this.structureLen : this.grainCount;
    if (this.diffusion <= 0 || seqLen === 0) return;
    if (this.random() < this.diffusion) {
      const maxJump = Math.max(1, Math.floor(0.1 * seqLen));
      let step = 1 + Math.floor(this.randomExp(1 + this.diffusion * 10));
      step = Math.min(step, maxJump);
      // Bidirectional: 50/50 chance of jumping forward or backward
      if (this.random() < 0.5) step = -step;
      this.cursorIndex = ((this.cursorIndex + step) % seqLen + seqLen) % seqLen;
      this.cursorPos = 0;
    }
  }

  renderBackbone(out, frames) {
    if (this.mode === 'harmonic') {
      this._renderBackboneHarmonic(out, frames);
    } else {
      this._renderBackboneClassic(out, frames);
    }
  }

  _renderBackboneClassic(out, frames) {
    if (this.grainCount === 0) return;
    let w = 0;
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
        this.cursorIndex = (this.cursorIndex + 1) % this.grainCount;
        this.cursorPos = 0;
        this.maybeJump();
      }
    }
    this.activeGrainIndex = this.cursorIndex;
  }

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

  _getGrainPool() {
    if (this.mode === 'harmonic' && this.corpus.length > 0) {
      return { pool: this.corpus, count: this.corpus.length };
    }
    return { pool: this.grains, count: this.grainCount };
  }

  spawnOverlays(frames) {
    const { pool, count } = this._getGrainPool();
    if (count === 0) return;
    const seqLen = this.mode === 'harmonic' ? this.structureLen : count;
    const rate = this.baseRate * (0.25 + 1.75 * this.diffusion);
    const expected = rate * frames / sampleRate;
    const k = Math.min(this.randomPoisson(expected), Math.max(0, this.maxVoices - this.overlays.length));

    for (let i = 0; i < k; i++) {
      const neighborhood = Math.max(1, Math.floor(seqLen * 0.05));
      let bestIdx = -1;
      let bestLen = 0;
      const tries = Math.min(4, neighborhood);
      for (let t = 0; t < tries; t++) {
        const delta = Math.floor(this.random() * neighborhood * 2) - neighborhood;
        const seqIdx = ((this.cursorIndex + delta) % seqLen + seqLen) % seqLen;
        // In harmonic mode, look up via structureSeq; in classic, seqIdx is the grain index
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

  renderOverlays(L, R, frames) {
    let i = 0;
    while (i < this.overlays.length) {
      const o = this.overlays[i];
      const n = Math.min(frames, o.buf.length - o.pos);
      if (n <= 0) {
        this.overlays.splice(i, 1);
        continue;
      }
      const gl = o.l * o.g;
      const gr = o.r * o.g;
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

  process(inputs, outputs, parameters) {
    const output = outputs[0];
    const outL = output[0];
    const outR = output[1] || outL;
    const frames = outL.length;

    const hasOneShots = this.oneShots.length > 0;
    const hasAudio = this.mode === 'harmonic'
      ? (this.structureLen > 0 && this.corpus.length > 0)
      : this.grainCount > 0;
    const isPlaying = this.playing && hasAudio;

    if (!isPlaying && !hasOneShots) {
      return true;
    }

    if (isPlaying) {
      // Render backbone mono
      const mono = new Float32Array(frames);
      this.renderBackbone(mono, frames);

      // Spawn and render overlays
      const L = new Float32Array(frames);
      const R = new Float32Array(frames);

      if (this.diffusion > 0) {
        this.spawnOverlays(frames);
        this.renderOverlays(L, R, frames);
      }

      // Mix: blend backbone vs overlay based on diffusion
      const bmix = 1 - this.diffusion;
      const omix = this.diffusion;

      for (let i = 0; i < frames; i++) {
        outL[i] = (L[i] * omix + mono[i] * bmix) * this.gain;
        outR[i] = (R[i] * omix + mono[i] * bmix) * this.gain;
      }

      // Report active grain index to main thread (throttled)
      this.msgCounter++;
      if (this.msgCounter >= this.msgInterval) {
        this.msgCounter = 0;
        this.port.postMessage({ type: 'activeGrain', index: this.activeGrainIndex });
      }
    }

    // Mix in one-shots (additive, works whether playing or not)
    if (hasOneShots) {
      this.renderOneShots(outL, outR, frames);
    }

    // Soft limit everything with tanh
    for (let i = 0; i < frames; i++) {
      outL[i] = Math.tanh(outL[i]);
      outR[i] = Math.tanh(outR[i]);
    }

    return true;
  }
}

registerProcessor('grain-processor', GrainProcessor);
