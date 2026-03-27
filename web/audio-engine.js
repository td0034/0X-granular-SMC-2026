/**
 * audio-engine.js — AudioWorklet host for granular playback
 *
 * Sets up the Web Audio graph (worklet → filter → reverb dry/wet → analyser → destination),
 * provides transport controls, mic capture, audio decoding, and master export.
 * All grain-level DSP runs in grain-worklet.js; this module handles the host side.
 *
 * @module audio-engine
 */

export class AudioEngine {
  constructor() {
    /** @type {AudioContext|null} */
    this.ctx = null;
    /** @type {AudioWorkletNode|null} Grain playback processor */
    this.workletNode = null;
    /** @type {BiquadFilterNode|null} Lowpass filter post-worklet */
    this.filter = null;
    /** @type {ConvolverNode|null} Synthetic reverb via noise impulse response */
    this.convolver = null;
    /** @type {GainNode|null} Dry path gain (equal-power crossfade) */
    this.dryGain = null;
    /** @type {GainNode|null} Wet path gain (equal-power crossfade) */
    this.wetGain = null;
    /** @type {AnalyserNode|null} For real-time waveform visualisation */
    this.analyser = null;
    /** @type {Float32Array|null} Reusable buffer for analyser reads */
    this.analyserData = null;
    /** @type {MediaStreamAudioDestinationNode|null} For master audio export */
    this.mediaStreamDest = null;
    /** @type {MediaRecorder|null} */
    this.mediaRecorder = null;
    /** @type {Blob[]} Accumulated chunks during export recording */
    this.exportChunks = [];
    /** @type {function(Blob):void|null} Called with finished export blob */
    this.onExportReady = null;
    this.ready = false;
    this.playing = false;
    /** @type {function(number):void|null} Called with grain index on each grain trigger */
    this.onActiveGrain = null;
  }

  /**
   * Initialise the AudioContext, load the grain worklet, and wire up the audio graph.
   * Safe to call multiple times — subsequent calls are no-ops.
   *
   * Audio graph topology:
   * ```
   * worklet → filter → dryGain ──────────────┐
   *                  → convolver → wetGain ───┴→ analyser → destination
   *                                                      → mediaStreamDest (export)
   * ```
   */
  async init() {
    if (this.ctx) return;
    // 48 kHz chosen for consistency with typical recording sample rates
    this.ctx = new AudioContext({ sampleRate: 48000 });
    await this.ctx.audioWorklet.addModule('grain-worklet.js');
    this.workletNode = new AudioWorkletNode(this.ctx, 'grain-processor', {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });

    // Lowpass filter — starts wide open at 20 kHz (Butterworth Q)
    this.filter = this.ctx.createBiquadFilter();
    this.filter.type = 'lowpass';
    this.filter.frequency.value = 20000;
    this.filter.Q.value = 0.707;

    // Reverb: synthetic noise impulse response (no external IR file needed)
    this.convolver = this.ctx.createConvolver();
    this.convolver.buffer = this._createImpulseResponse(2, 2);
    this.dryGain = this.ctx.createGain();
    this.dryGain.gain.value = 1;
    this.wetGain = this.ctx.createGain();
    this.wetGain.gain.value = 0;

    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 2048;
    this.analyserData = new Float32Array(this.analyser.fftSize);

    // Wire the graph
    this.workletNode.connect(this.filter);
    this.filter.connect(this.dryGain);
    this.filter.connect(this.convolver);
    this.convolver.connect(this.wetGain);
    this.dryGain.connect(this.analyser);
    this.wetGain.connect(this.analyser);
    this.analyser.connect(this.ctx.destination);

    // MediaStream destination taps the final mix for MediaRecorder export
    this.mediaStreamDest = this.ctx.createMediaStreamDestination();
    this.analyser.connect(this.mediaStreamDest);

    // Receive grain-trigger notifications from the worklet for UI sync
    this.workletNode.port.onmessage = (e) => {
      if (e.data.type === 'activeGrain' && this.onActiveGrain) {
        this.onActiveGrain(e.data.index);
      }
    };

    this.ready = true;
  }

  /**
   * Get current time-domain waveform data from the output.
   * @returns {Float32Array|null}
   */
  getOutputWaveform() {
    if (!this.analyser) return null;
    this.analyser.getFloatTimeDomainData(this.analyserData);
    return this.analyserData;
  }

  /**
   * Load grains into the worklet for single-source mode.
   * Slices grain regions from the contiguous audio buffer and transfers
   * ownership of the underlying ArrayBuffers to the worklet thread.
   * @param {Float32Array} audioData - Full decoded mono audio
   * @param {Array<{start: number, end: number}>} grainMeta - Grain boundaries from splitter
   */
  loadGrains(audioData, grainMeta) {
    if (!this.ready) return;

    const grains = grainMeta.map(g => {
      const buf = new Float32Array(g.end - g.start);
      buf.set(audioData.subarray(g.start, g.end));
      return buf;
    });

    // Second arg is the transfer list — moves ArrayBuffer ownership to worklet
    this.workletNode.port.postMessage(
      { type: 'loadGrains', grains },
      grains.map(g => g.buffer)
    );
  }

  /** Start sequential grain playback. Resumes a suspended context (autoplay policy). */
  play() {
    if (!this.ready) return;
    if (this.ctx.state === 'suspended') {
      this.ctx.resume();
    }
    this.workletNode.port.postMessage({ type: 'play' });
    this.playing = true;
  }

  /** Stop grain playback (voices may ring out). */
  stop() {
    if (!this.ready) return;
    this.workletNode.port.postMessage({ type: 'stop' });
    this.playing = false;
  }

  /** @param {number} value - Diffusion amount (0 = sequential, higher = more random jumping) */
  setDiffusion(value) {
    if (!this.ready) return;
    this.workletNode.port.postMessage({ type: 'setDiffusion', value });
  }

  /** @param {number} value - Output gain (linear) */
  setGain(value) {
    if (!this.ready) return;
    this.workletNode.port.postMessage({ type: 'setGain', value });
  }

  /** @param {number} value - Playback rate multiplier (1.0 = normal speed) */
  setBaseRate(value) {
    if (!this.ready) return;
    this.workletNode.port.postMessage({ type: 'setBaseRate', value });
  }

  /** @param {number} value - Maximum concurrent grain voices in the worklet */
  setMaxVoices(value) {
    if (!this.ready) return;
    this.workletNode.port.postMessage({ type: 'setMaxVoices', value });
  }

  /**
   * Set lowpass filter cutoff with smoothing (20ms time constant).
   * @param {number} hz - Cutoff frequency in Hz
   */
  setFilterFrequency(hz) {
    if (!this.filter) return;
    this.filter.frequency.setTargetAtTime(hz, this.ctx.currentTime, 0.02);
  }

  /**
   * Set lowpass filter resonance with smoothing.
   * @param {number} q - Q factor (0.707 = Butterworth, higher = resonant peak)
   */
  setFilterQ(q) {
    if (!this.filter) return;
    this.filter.Q.setTargetAtTime(q, this.ctx.currentTime, 0.02);
  }

  /**
   * Equal-power crossfade between dry and wet (reverb) paths.
   * Uses cos/sin so that total power remains constant across the range.
   * @param {number} value - Mix amount: 0 = fully dry, 1 = fully wet
   */
  setReverbMix(value) {
    if (!this.dryGain || !this.wetGain) return;
    const now = this.ctx.currentTime;
    this.dryGain.gain.setTargetAtTime(Math.cos(value * Math.PI / 2), now, 0.02);
    this.wetGain.gain.setTargetAtTime(Math.sin(value * Math.PI / 2), now, 0.02);
  }

  /**
   * Begin recording the master output via MediaRecorder.
   * The finished blob is delivered to the onExportReady callback.
   */
  startExport() {
    if (!this.mediaStreamDest) return;
    this.exportChunks = [];
    this.mediaRecorder = new MediaRecorder(this.mediaStreamDest.stream);
    this.mediaRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) this.exportChunks.push(e.data);
    };
    this.mediaRecorder.onstop = () => {
      // Use the codec type reported by MediaRecorder (typically audio/webm;codecs=opus)
      const blob = new Blob(this.exportChunks, { type: this.exportChunks[0]?.type || 'audio/webm' });
      if (this.onExportReady) this.onExportReady(blob);
      this.exportChunks = [];
    };
    this.mediaRecorder.start();
  }

  /** Stop the master export recording. Triggers onExportReady asynchronously. */
  stopExport() {
    if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
      this.mediaRecorder.stop();
    }
  }

  /** @returns {boolean} Whether a master export recording is in progress */
  get isExporting() {
    return this.mediaRecorder && this.mediaRecorder.state === 'recording';
  }

  /**
   * Generate a synthetic stereo impulse response from white noise with
   * exponential decay. Each channel gets independent noise so the reverb
   * has stereo decorrelation.
   * @param {number} [duration=2] - IR length in seconds
   * @param {number} [decay=2] - Exponent for the decay envelope (higher = faster decay)
   * @returns {AudioBuffer} Stereo impulse response
   * @private
   */
  _createImpulseResponse(duration = 2, decay = 2) {
    const length = this.ctx.sampleRate * duration;
    const buffer = this.ctx.createBuffer(2, length, this.ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buffer.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        // White noise * polynomial decay envelope: (1 - t)^decay
        data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / length, decay);
      }
    }
    return buffer;
  }

  /**
   * Load a dual-source harmonic mix into the worklet.
   * Corpus buffers are the grain pool; structureSequence maps each playback
   * position to a corpus buffer index (produced by CorpusManager.buildSequence).
   * Buffers are cloned before transfer to preserve the caller's references.
   * @param {Float32Array[]} corpusBuffers - All grain buffers from the corpus
   * @param {number[]} structureSequence - Per-position index into corpusBuffers
   */
  loadHarmonicMix(corpusBuffers, structureSequence) {
    if (!this.ready) return;
    const copies = corpusBuffers.map(b => new Float32Array(b));
    this.workletNode.port.postMessage(
      { type: 'loadHarmonicMix', corpus: copies, structureSequence },
      copies.map(c => c.buffer)
    );
  }

  /**
   * Trigger a single grain for one-shot playback (e.g. from piano/tonnetz click).
   * @param {number} index - Grain index
   */
  triggerGrain(index) {
    if (!this.ready) return;
    if (this.ctx.state === 'suspended') this.ctx.resume();
    this.workletNode.port.postMessage({ type: 'triggerGrain', index });
  }

  /** @returns {number} Context sample rate (48000 if not yet initialised) */
  getSampleRate() {
    return this.ctx ? this.ctx.sampleRate : 48000;
  }

  /**
   * Start capturing mic input via a dedicated AudioWorklet processor.
   * Raw sample chunks are forwarded to the onMicSamples callback for
   * live grain splitting (StreamingSplitter).
   *
   * Audio processing constraints are disabled to preserve the raw signal
   * for accurate zero-crossing analysis.
   */
  async startMicCapture() {
    await this.init();
    await this.ctx.audioWorklet.addModule('mic-capture-worklet.js');
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        sampleRate: { ideal: 48000 },
        // Disable browser audio processing — we need raw samples for zero-crossing detection
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    this.micSource = this.ctx.createMediaStreamSource(this.micStream);
    this.captureNode = new AudioWorkletNode(this.ctx, 'mic-capture-processor', {
      numberOfInputs: 1,
      numberOfOutputs: 0,  // sink only — no audio output from capture
      channelCount: 1,
    });
    this.micSource.connect(this.captureNode);
    this.captureNode.port.postMessage({ type: 'startRecording' });
    this.captureNode.port.onmessage = (e) => {
      if (e.data.type === 'samples' && this.onMicSamples) {
        this.onMicSamples(e.data.data);
      }
    };
  }

  /** Stop mic capture, disconnect nodes, and release the media stream. */
  stopMicCapture() {
    if (this.captureNode) {
      this.captureNode.port.postMessage({ type: 'stopRecording' });
      this.captureNode.disconnect();
    }
    if (this.micSource) this.micSource.disconnect();
    // Stop all tracks to release the mic (removes browser recording indicator)
    if (this.micStream) this.micStream.getTracks().forEach(t => t.stop());
    this.captureNode = null;
    this.micSource = null;
    this.micStream = null;
  }

  /**
   * Decode an audio file (any format the browser supports) into a mono Float32Array.
   * Multi-channel files are mixed down by averaging all channels.
   * The returned sampleRate is the context rate (48 kHz) since decodeAudioData
   * resamples to match the AudioContext.
   * @param {ArrayBuffer} arrayBuffer - Raw file bytes
   * @returns {Promise<{audioData: Float32Array, sampleRate: number, duration: number}>}
   */
  async decodeAudio(arrayBuffer) {
    if (!this.ctx) await this.init();
    const audioBuffer = await this.ctx.decodeAudioData(arrayBuffer);

    const numChannels = audioBuffer.numberOfChannels;
    const length = audioBuffer.length;
    const mono = new Float32Array(length);

    if (numChannels === 1) {
      mono.set(audioBuffer.getChannelData(0));
    } else {
      // Average all channels for mono mixdown
      const channels = [];
      for (let c = 0; c < numChannels; c++) {
        channels.push(audioBuffer.getChannelData(c));
      }
      for (let i = 0; i < length; i++) {
        let sum = 0;
        for (let c = 0; c < numChannels; c++) {
          sum += channels[c][i];
        }
        mono[i] = sum / numChannels;
      }
    }

    return {
      audioData: mono,
      sampleRate: audioBuffer.sampleRate,
      duration: audioBuffer.duration,
    };
  }
}
