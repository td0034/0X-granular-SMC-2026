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

const REFERENCE_DURATION = 0.00382225643; // seconds — corresponds to MIDI 60
const REFERENCE_MIDI = 60;

/**
 * Detect rising zero-crossings: indices where signal goes from negative to non-negative.
 * @param {Float32Array} y - Audio samples
 * @returns {Uint32Array} - Indices of rising zero-crossings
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
 * Slice signal into segments covering all samples.
 * @param {number} n - Signal length
 * @param {Uint32Array} zc - Zero-crossing indices
 * @returns {Array<[number, number]>} - Segment [start, end] pairs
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
 * Merge short segments so each is at least minLen samples.
 * Two-pass algorithm matching the Python implementation.
 * @param {Array<[number, number]>} segs
 * @param {number} minLen
 * @returns {Array<[number, number]>}
 */
function mergeShortSegments(segs, minLen) {
  if (minLen <= 1 || segs.length === 0) return segs.slice();

  // First pass
  const merged = [];
  let [curS, curE] = segs[0];
  for (let i = 1; i < segs.length; i++) {
    const [s, e] = segs[i];
    if (curE - curS >= minLen) {
      merged.push([curS, curE]);
      curS = s;
      curE = e;
    } else {
      curE = e;
    }
  }
  if (curE > curS) {
    merged.push([curS, curE]);
  }

  // Second pass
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
 * Convert grain duration to MIDI note number.
 * @param {number} duration - Duration in seconds
 * @returns {number} - MIDI note number (rounded)
 */
function durationToMidi(duration) {
  if (duration <= 0) return REFERENCE_MIDI;
  return Math.round(REFERENCE_MIDI + 12 * Math.log2(REFERENCE_DURATION / duration));
}

/**
 * Split audio into grains at rising zero-crossings.
 * @param {Float32Array} audioData
 * @param {number} sampleRate
 * @param {number} minSamples
 * @returns {{ grains: Array, stats: Object }}
 */
function splitAudio(audioData, sampleRate, minSamples) {
  // Detect zero-crossings
  const zc = risingZeroCrossings(audioData);

  // Slice and merge
  const segs = sliceSegmentsCoveringAll(audioData.length, zc);
  const merged = mergeShortSegments(segs, minSamples);

  // Build grain metadata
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

  const durations = grains.map(g => g.duration * 1000); // ms
  durations.sort((a, b) => a - b);
  const midis = grains.map(g => g.midi);
  midis.sort((a, b) => a - b);

  const stats = {
    numGrains: grains.length,
    totalSamples,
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

// Web Worker message handler
self.onmessage = function (e) {
  const { type, audioData, sampleRate, minSamples } = e.data;

  if (type === 'split') {
    self.postMessage({ type: 'progress', percent: 10 });

    const { grains, stats } = splitAudio(audioData, sampleRate, minSamples || 32);

    self.postMessage({ type: 'progress', percent: 100 });
    self.postMessage({ type: 'result', grains, stats });
  }
};
