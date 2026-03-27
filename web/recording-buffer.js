/**
 * recording-buffer.js — Chunk accumulator for mic recording
 *
 * Collects Float32Array chunks emitted by the mic-capture AudioWorklet
 * during a recording session, then concatenates them into a single
 * contiguous buffer on stop.
 */

export class RecordingBuffer {
  constructor() {
    /** @type {Float32Array[]} */
    this.chunks = [];
    /** @type {number} Running total of accumulated samples. */
    this.totalLength = 0;
  }

  /**
   * Append a chunk of audio samples.
   * Each chunk is defensively copied because the AudioWorklet may
   * transfer or reuse the underlying buffer on the next render quantum.
   * @param {Float32Array} chunk - Raw samples from the worklet
   */
  append(chunk) {
    const copy = new Float32Array(chunk);
    this.chunks.push(copy);
    this.totalLength += copy.length;
  }

  /**
   * Concatenate all stored chunks into a single contiguous Float32Array.
   * @returns {Float32Array} Complete recorded audio
   */
  toFloat32Array() {
    const result = new Float32Array(this.totalLength);
    let offset = 0;
    for (const chunk of this.chunks) {
      result.set(chunk, offset);
      offset += chunk.length;
    }
    return result;
  }

  /** Discard all stored audio and reset the sample counter. */
  clear() {
    this.chunks = [];
    this.totalLength = 0;
  }
}
