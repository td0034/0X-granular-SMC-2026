/**
 * splitter.js — Zero-crossing grain detection (Web Worker)
 *
 * Ported from Python: diffuse/01_granular_synthesis.py
 *
 * Messages:
 *   IN:  { type: 'split', audioData: Float32Array, sampleRate: number, minSamples: number }
 *   OUT: { type: 'result', grains: Array<{start, end, numSamples, midi, pitchClass}>, stats: {...} }
 *   OUT: { type: 'progress', percent: number }
 */

/**
 * Duration (in seconds) of a grain that maps to MIDI 60 (middle C).
 * Derived empirically: this is the period of ~261.6 Hz (C4).
 * Used as the anchor for duration-to-pitch conversion:
 *   midi = 60 + 12 * log2(REFERENCE_DURATION / duration)
 * Shorter grains → higher pitch (inverse relationship, same as frequency).
 */
const REFERENCE_DURATION = 0.00382225643;
const REFERENCE_MIDI = 60;

/**
 * Find all rising zero-crossing indices in a signal.
 *
 * A rising zero-crossing at index i means: y[i] < 0 AND y[i+1] >= 0.
 * These are natural grain boundaries because the waveform starts each grain
 * at (or near) zero amplitude, minimizing click artifacts when grains are
 * rearranged or concatenated.
 *
 * @param {Float32Array} y - Mono audio samples
 * @returns {Uint32Array} Indices where rising zero-crossings occur
 */
function risingZeroCrossings(y) {
  const crossings = [];
  for (let i = 0; i < y.length - 1; i++) {
    if (y[i] < 0 && y[i + 1] >= 0) {
      crossings.push(i);
    }
  }
  return new Uint32Array(crossings);
}

/**
 * Convert zero-crossing indices into contiguous [start, end) segments
 * that cover every sample in the signal (no gaps, no overlaps).
 *
 * Edge handling: if the first ZC is not at index 0, a leading segment
 * [0, zc[0]) is prepended. If the last ZC is before end-of-signal,
 * a trailing segment [zc[last], n) is appended.
 *
 * Invariant: concatenating all segments in order reconstructs the
 * original signal losslessly.
 *
 * @param {number} n - Total number of samples in the signal
 * @param {Uint32Array} zc - Rising zero-crossing indices (sorted ascending)
 * @returns {Array<[number, number]>} Contiguous [start, end) sample ranges
 */
function sliceSegmentsCoveringAll(n, zc) {
  const segs = [];
  if (zc.length === 0) {
    return [[0, n]];
  }
  if (zc[0] > 0) {
    segs.push([0, zc[0]]);
  }
  for (let i = 0; i < zc.length - 1; i++) {
    segs.push([zc[i], zc[i + 1]]);
  }
  if (zc[zc.length - 1] < n) {
    segs.push([zc[zc.length - 1], n]);
  }
  return segs;
}

/**
 * Merge short segments so every grain is at least minLen samples long.
 *
 * Uses a two-pass greedy algorithm (matching the reference Python implementation):
 *
 * **Pass 1 (forward accumulate):** Walk left-to-right. If the current
 * accumulator is already >= minLen, emit it and start a new one.
 * Otherwise, extend the accumulator by absorbing the next segment.
 * This handles the common case (many tiny ZC segments merged together).
 *
 * **Pass 2 (backward absorb):** Walk left-to-right again, but this time
 * check *after* accumulating. Any segment still below minLen after Pass 1
 * (typically the last one, which had nothing further to absorb) gets
 * merged into its successor.
 *
 * Both passes preserve contiguity — segment boundaries are never reordered
 * and the total sample count is unchanged.
 *
 * @param {Array<[number, number]>} segs - Contiguous [start, end) pairs
 * @param {number} minLen - Minimum acceptable grain length in samples
 * @returns {Array<[number, number]>} Merged segments, each >= minLen samples
 *   (except possibly the final segment if the entire signal is shorter)
 */
function mergeShortSegments(segs, minLen) {
  if (minLen <= 1 || segs.length === 0) return segs.slice();

  // Pass 1: forward accumulate — absorb subsequent segments until >= minLen
  const merged = [];
  let [curS, curE] = segs[0];
  for (let i = 1; i < segs.length; i++) {
    const [s, e] = segs[i];
    if (curE - curS >= minLen) {
      merged.push([curS, curE]);
      curS = s;
      curE = e;
    } else {
      // Current segment too short: extend it by absorbing this segment
      curE = e;
    }
  }
  if (curE > curS) {
    merged.push([curS, curE]);
  }

  // Pass 2: absorb any remaining short segments (typically only the tail)
  const out = [];
  let [accS, accE] = merged[0];
  for (let i = 1; i < merged.length; i++) {
    const [s, e] = merged[i];
    if (accE - accS < minLen) {
      accE = e;
    } else {
      out.push([accS, accE]);
      accS = s;
      accE = e;
    }
  }
  out.push([accS, accE]);
  return out;
}

/**
 * Map grain duration to a MIDI note number.
 *
 * Uses the musical relationship between frequency and pitch:
 *   midi = 60 + 12 * log2(REFERENCE_DURATION / duration)
 *
 * Since duration is inversely proportional to frequency, shorter grains
 * yield higher MIDI values (higher pitch). Each halving of duration
 * raises the pitch by one octave (+12 semitones).
 *
 * @param {number} duration - Grain duration in seconds
 * @returns {number} Rounded MIDI note number (60 = middle C)
 */
function durationToMidi(duration) {
  if (duration <= 0) return REFERENCE_MIDI;
  return Math.round(REFERENCE_MIDI + 12 * Math.log2(REFERENCE_DURATION / duration));
}

/**
 * Main entry point: split a mono audio signal into grains at rising
 * zero-crossings, merge short segments, and compute per-grain metadata.
 *
 * Pipeline:
 *   1. Find rising zero-crossings in the signal
 *   2. Convert crossings to contiguous [start, end) segments covering all samples
 *   3. Two-pass merge so every grain meets the minimum length requirement
 *   4. Assign MIDI note and pitch class to each grain based on its duration
 *
 * The grains array stores only metadata (start/end indices into the original
 * audioData buffer). The actual sample data is not copied — the caller slices
 * from the shared audioData when needed.
 *
 * @param {Float32Array} audioData - Mono audio samples
 * @param {number} sampleRate - Sample rate in Hz
 * @param {number} minSamples - Minimum grain length in samples (segments
 *   shorter than this are merged with their neighbors)
 * @returns {{ grains: Array<{index, start, end, numSamples, duration, midi, pitchClass}>,
 *             stats: Object }} Grain metadata and summary statistics
 */
function splitAudio(audioData, sampleRate, minSamples) {
  const zc = risingZeroCrossings(audioData);
  const segs = sliceSegmentsCoveringAll(audioData.length, zc);
  const merged = mergeShortSegments(segs, minSamples);

  const grains = [];
  const midiCounts = {};
  const pcCounts = new Array(12).fill(0);
  let totalSamples = 0;

  for (let i = 0; i < merged.length; i++) {
    const [start, end] = merged[i];
    const numSamples = end - start;
    if (numSamples <= 0) continue;

    const duration = numSamples / sampleRate;
    const midi = durationToMidi(duration);
    // Positive modulo: JS % can return negative for negative midi values
    const pitchClass = ((midi % 12) + 12) % 12;

    grains.push({
      index: i,
      start,
      end,
      numSamples,
      duration,
      midi,
      pitchClass,
    });

    midiCounts[midi] = (midiCounts[midi] || 0) + 1;
    pcCounts[pitchClass]++;
    totalSamples += numSamples;
  }

  const durations = grains.map(g => g.duration * 1000);
  durations.sort((a, b) => a - b);
  const midis = grains.map(g => g.midi);
  midis.sort((a, b) => a - b);

  const stats = {
    numGrains: grains.length,
    totalSamples,
    // Sanity check: must equal audioData.length if segmentation is lossless
    coverageCheck: totalSamples === audioData.length,
    durationMinMs: durations[0] || 0,
    durationMaxMs: durations[durations.length - 1] || 0,
    durationMeanMs: durations.reduce((a, b) => a + b, 0) / (durations.length || 1),
    durationMedianMs: durations[Math.floor(durations.length / 2)] || 0,
    midiMin: midis[0] || 0,
    midiMax: midis[midis.length - 1] || 0,
    pitchClassCounts: pcCounts,
    midiCounts,
    zeroCrossingsFound: zc.length,
    segmentsBeforeMerge: segs.length,
  };

  return { grains, stats };
}

/**
 * Web Worker entry point.
 *
 * Expects messages of the form:
 *   { type: 'split', audioData: Float32Array, sampleRate: number, minSamples?: number }
 *
 * Posts back:
 *   { type: 'progress', percent: number }  — progress updates
 *   { type: 'result', grains: Array, stats: Object } — final result
 */
self.onmessage = function (e) {
  const { type, audioData, sampleRate, minSamples } = e.data;

  if (type === 'split') {
    self.postMessage({ type: 'progress', percent: 10 });

    const { grains, stats } = splitAudio(audioData, sampleRate, minSamples || 32);

    self.postMessage({ type: 'progress', percent: 100 });
    self.postMessage({ type: 'result', grains, stats });
  }
};
