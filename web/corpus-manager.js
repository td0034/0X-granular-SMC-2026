/**
 * corpus-manager.js — Multi-source grain corpus for dual-source mode
 *
 * Manages an accumulative pool of grains from multiple audio files.
 * Grains are indexed by MIDI pitch (derived from zero-crossing duration)
 * and retrieved via tiered pitch-matching with round-robin selection
 * to avoid repetitive playback.
 *
 * @module corpus-manager
 */

export class CorpusManager {
  constructor() {
    /** @type {Array<{name: string, audioData: Float32Array, sampleRate: number, grainMeta: Array, grainBuffers: Float32Array[], originalAudioData: Float32Array, pitchShift: number}>} */
    this.files = [];
    /** @type {Map<number, {grains: Array<{fileIndex: number, localGrainIndex: number, bufferIndex: number, duration: number}>, nextRR: number}>} */
    this.corpusByMidi = new Map();
    /** Flat array of every grain buffer across all files; index matches bufferIndex in corpusByMidi entries */
    this.allBuffers = [];
  }

  /**
   * Add a file's grains to the corpus (incremental -- no rebuild needed).
   * @param {string} name - Display name (typically filename)
   * @param {Float32Array} audioData - Decoded mono audio samples (possibly pitch-shifted)
   * @param {number} sampleRate - Sample rate of the audio
   * @param {Array<{start: number, end: number, midi: number, duration: number}>} grainMeta - Grain boundaries from splitter
   * @param {Float32Array|null} [originalAudioData=null] - Unshifted audio, kept for later re-pitching
   */
  addFile(name, audioData, sampleRate, grainMeta, originalAudioData = null) {
    const fileIndex = this.files.length;

    // Slice each grain out of the contiguous audio buffer into its own Float32Array
    const grainBuffers = grainMeta.map(g => {
      const buf = new Float32Array(g.end - g.start);
      buf.set(audioData.subarray(g.start, g.end));
      return buf;
    });

    this.files.push({ name, audioData, sampleRate, grainMeta, grainBuffers, originalAudioData: originalAudioData || new Float32Array(audioData), pitchShift: 0 });

    // Index each grain by its MIDI pitch for later lookup
    grainMeta.forEach((g, localIndex) => {
      if (!this.corpusByMidi.has(g.midi)) {
        this.corpusByMidi.set(g.midi, { grains: [], nextRR: 0 });
      }
      // bufferIndex is the grain's position in the flat allBuffers array
      const bufferIndex = this.allBuffers.length;
      this.allBuffers.push(grainBuffers[localIndex]);
      this.corpusByMidi.get(g.midi).grains.push({
        fileIndex,
        localGrainIndex: localIndex,
        bufferIndex,
        duration: g.duration,
      });
    });
  }

  /**
   * Replace a file's audio data and grain metadata in-place (e.g. after re-pitching).
   * Triggers a full rebuild since buffer indices change.
   * @param {number} index - File index to update
   * @param {Float32Array} audioData - New audio data
   * @param {Array<{start: number, end: number, midi: number, duration: number}>} grainMeta - New grain metadata
   */
  updateFile(index, audioData, grainMeta) {
    if (index < 0 || index >= this.files.length) return;
    const file = this.files[index];
    file.audioData = audioData;
    file.grainMeta = grainMeta;
    file.grainBuffers = grainMeta.map(g => {
      const buf = new Float32Array(g.end - g.start);
      buf.set(audioData.subarray(g.start, g.end));
      return buf;
    });
    this._rebuild();
  }

  /**
   * Remove a file from the corpus and rebuild indices.
   * @param {number} index - File index to remove
   */
  removeFile(index) {
    if (index < 0 || index >= this.files.length) return;
    this.files.splice(index, 1);
    this._rebuild();
  }

  /**
   * Rebuild corpusByMidi and allBuffers from scratch.
   * Called after any mutation that invalidates buffer indices (update/remove).
   * Resets all round-robin counters.
   * @private
   */
  _rebuild() {
    this.corpusByMidi.clear();
    this.allBuffers = [];

    this.files.forEach((file, fileIndex) => {
      file.grainMeta.forEach((g, localIndex) => {
        if (!this.corpusByMidi.has(g.midi)) {
          this.corpusByMidi.set(g.midi, { grains: [], nextRR: 0 });
        }
        const bufferIndex = this.allBuffers.length;
        this.allBuffers.push(file.grainBuffers[localIndex]);
        this.corpusByMidi.get(g.midi).grains.push({
          fileIndex,
          localGrainIndex: localIndex,
          bufferIndex,
          duration: g.duration,
        });
      });
    });
  }

  /**
   * Build a playback sequence by matching structure grain MIDIs to corpus grains.
   * Uses tiered matching with round-robin:
   *   1. Exact MIDI match
   *   2. Nearest MIDI (+/- 1..6 semitones)
   *   3. Same pitch class, any octave
   *   4. Closest available MIDI in entire corpus
   *
   * @param {Array} structureGrainMeta - Grain metadata from the structure file
   * @returns {number[]} - Array of corpus buffer indices
   */
  buildSequence(structureGrainMeta) {
    if (this.allBuffers.length === 0) return [];

    const availableMidis = [...this.corpusByMidi.keys()].sort((a, b) => a - b);
    if (availableMidis.length === 0) return [];

    return structureGrainMeta.map(g => {
      const targetMidi = g.midi;

      // Tier 1: Exact MIDI match
      let entry = this.corpusByMidi.get(targetMidi);
      if (entry && entry.grains.length > 0) {
        return this._roundRobin(entry);
      }

      // Tier 2: Nearest MIDI within +/- 6 semitones (half an octave)
      // Checks ascending deltas, preferring upward transposition at each step
      for (let delta = 1; delta <= 6; delta++) {
        for (const offset of [delta, -delta]) {
          entry = this.corpusByMidi.get(targetMidi + offset);
          if (entry && entry.grains.length > 0) {
            return this._roundRobin(entry);
          }
        }
      }

      // Tier 3: Same pitch class, any octave
      // Double-mod handles negative MIDI values safely: ((n % 12) + 12) % 12
      const targetPC = ((targetMidi % 12) + 12) % 12;
      for (const midi of availableMidis) {
        if (((midi % 12) + 12) % 12 === targetPC) {
          entry = this.corpusByMidi.get(midi);
          if (entry && entry.grains.length > 0) {
            return this._roundRobin(entry);
          }
        }
      }

      // Tier 4: Closest available MIDI
      let bestMidi = availableMidis[0];
      let bestDist = Math.abs(targetMidi - bestMidi);
      for (const midi of availableMidis) {
        const dist = Math.abs(targetMidi - midi);
        if (dist < bestDist) {
          bestDist = dist;
          bestMidi = midi;
        }
      }
      entry = this.corpusByMidi.get(bestMidi);
      return this._roundRobin(entry);
    });
  }

  /**
   * Round-robin selection: cycles through an entry's grains to avoid
   * repeating the same grain on consecutive matches.
   * @param {{grains: Array, nextRR: number}} entry - corpusByMidi entry
   * @returns {number} Buffer index into allBuffers
   * @private
   */
  _roundRobin(entry) {
    const grain = entry.grains[entry.nextRR % entry.grains.length];
    entry.nextRR++;
    return grain.bufferIndex;
  }

  /**
   * Clone all corpus buffers for postMessage transfer to the AudioWorklet.
   * Cloning is necessary because transferring ownership detaches the original
   * ArrayBuffers, which would invalidate our local references.
   * @returns {Float32Array[]}
   */
  getTransferableCorpus() {
    return this.allBuffers.map(b => new Float32Array(b));
  }

  /**
   * Get the set of all MIDI pitch values present in the corpus.
   * Used by UI (e.g. Tonnetz display) to show which pitches are available.
   * @returns {Set<number>}
   */
  getMidiSet() {
    return new Set(this.corpusByMidi.keys());
  }

  /** @returns {number} Total grain count across all files */
  get totalGrains() {
    return this.allBuffers.length;
  }

  /** Remove all files and grains, resetting to empty state. */
  clear() {
    this.files = [];
    this.corpusByMidi.clear();
    this.allBuffers = [];
  }
}
