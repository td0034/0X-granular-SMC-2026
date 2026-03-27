/**
 * streaming-splitter.js — Incremental zero-crossing grain detector
 *
 * Live-recording counterpart to splitter.js (batch Web Worker).
 * Processes audio one worklet block at a time (typically 128 samples)
 * and emits grain metadata via an onGrain callback as segments complete.
 *
 * Algorithm:
 *   - Scans for rising zero-crossings (negative → non-negative).
 *   - At each crossing, if the accumulated segment meets minSamples,
 *     it is emitted as a grain; otherwise the crossing is absorbed
 *     into the current segment (forward merge).
 *   - On recording stop, flush() emits whatever remains as a final grain.
 *
 * Compared to the batch splitter:
 *   - Forward merge only (no second pass) since future samples are unknown.
 *   - No progress reporting needed (real-time).
 */

import { REFERENCE_DURATION, REFERENCE_MIDI } from './constants.js';

/**
 * Map grain duration to MIDI note number.
 * Shorter grains → higher pitch (inverse of frequency relationship).
 *
 * @param {number} duration - Grain duration in seconds.
 * @returns {number} Rounded MIDI note number.
 */
function durationToMidi(duration) {
  if (duration <= 0) return REFERENCE_MIDI;
  return Math.round(REFERENCE_MIDI + 12 * Math.log2(REFERENCE_DURATION / duration));
}

/**
 * Incremental zero-crossing splitter for live audio streams.
 *
 * @example
 *   const splitter = new StreamingSplitter(sampleRate, 64);
 *   splitter.onGrain = (grain) => console.log(grain.midi);
 *   // In the AudioWorklet's process callback:
 *   splitter.push(inputChunk);
 *   // When recording stops:
 *   splitter.flush();
 */
export class StreamingSplitter {
  /**
   * @param {number} sampleRate  - Audio sample rate (e.g. 44100).
   * @param {number} [minSamples=32] - Minimum grain length in samples;
   *   crossings closer than this are absorbed (forward merge).
   */
  constructor(sampleRate, minSamples = 32) {
    this.sampleRate = sampleRate;
    this.minSamples = minSamples;
    this.lastSample = 0;       // previous sample value (for crossing detection)
    this.pendingStart = 0;     // global sample index where current segment began
    this.globalOffset = 0;     // total samples seen across all push() calls
    this.grainIndex = 0;       // monotonically increasing grain counter
    /** @type {((grain: Object) => void)|null} */
    this.onGrain = null;
  }

  /**
   * Feed a chunk of audio samples (typically one worklet block of 128 samples).
   *
   * Each sample is checked for a rising zero-crossing against the previous
   * sample. When a crossing is found and the accumulated segment is long
   * enough (>= minSamples), the segment is emitted and a new one begins.
   * Short segments are silently absorbed into the current segment
   * (forward merge — the only merge strategy available without lookahead).
   *
   * @param {Float32Array} chunk - Audio samples from the worklet.
   */
  push(chunk) {
    for (let i = 0; i < chunk.length; i++) {
      const sample = chunk[i];
      const globalPos = this.globalOffset + i;

      // Rising zero-crossing: signal transitions from negative to non-negative
      if (this.lastSample < 0 && sample >= 0) {
        const segmentLength = globalPos - this.pendingStart;

        if (segmentLength >= this.minSamples) {
          this._emitGrain(this.pendingStart, globalPos);
          this.pendingStart = globalPos;
        }
        // Otherwise absorb: crossing is too close to the previous one,
        // so this segment continues until a later crossing (forward merge).
      }

      this.lastSample = sample;
    }

    this.globalOffset += chunk.length;
  }

  /**
   * Emit whatever remains as a final grain. Call once when recording stops.
   * The last segment will typically not end on a zero-crossing.
   */
  flush() {
    const segmentLength = this.globalOffset - this.pendingStart;
    if (segmentLength > 0) {
      this._emitGrain(this.pendingStart, this.globalOffset);
    }
  }

  /**
   * Build grain metadata and fire the onGrain callback.
   * @param {number} start - Global sample index of segment start.
   * @param {number} end   - Global sample index of segment end (exclusive).
   * @private
   */
  _emitGrain(start, end) {
    const numSamples = end - start;
    const duration = numSamples / this.sampleRate;
    const midi = durationToMidi(duration);
    // Positive-modulo pitch class (0 = C … 11 = B)
    const pitchClass = ((midi % 12) + 12) % 12;

    const grain = {
      index: this.grainIndex++,
      start,          // global sample offset (into RecordingBuffer)
      end,            // exclusive end offset
      numSamples,
      duration,       // seconds
      midi,           // rounded MIDI note number
      pitchClass,     // 0–11
    };

    if (this.onGrain) this.onGrain(grain);
  }
}
