/**
 * piano.js — 88-key piano renderer (MIDI 21-108, A0-C8)
 *
 * Draws a standard piano keyboard on an HTML canvas with pitch-class
 * colouring from {@link PITCH_HUES_255}. Supports:
 *   - DPR-aware retina rendering (backing store scaled, draw in CSS px)
 *   - Hit testing for click-to-play (black keys checked first since
 *     they visually overlap white keys)
 *   - Active key highlighting and "available MIDI" dimming
 */

import { PITCH_HUES_255, hueToRgb } from './constants.js';

/** Pitch classes that correspond to black keys on a piano. */
const BLACK_PC = new Set([1, 3, 6, 8, 10]); // C#, D#, F#, G#, A#

/**
 * Renders an 88-key piano and provides coordinate-based hit testing.
 * All coordinates are in CSS pixels (not backing-store pixels).
 */
export class PianoRenderer {
  /**
   * @param {HTMLCanvasElement} canvas - Canvas element to draw into
   */
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');

    this.midiMin = 21;  // A0
    this.midiMax = 108; // C8

    /** @type {Set<number>} MIDI notes currently sounding (highlighted). */
    this.activeKeys = new Set();
    /** @type {Set<number>} MIDI notes that have grains available in the corpus. */
    this.availableMidis = new Set();

    // Partition the 88 keys into white and black lists at construction
    // time so we never re-classify during render or hit-test.
    this.whiteKeys = [];
    this.blackKeys = [];
    for (let midi = this.midiMin; midi <= this.midiMax; midi++) {
      const pc = midi % 12;
      if (BLACK_PC.has(pc)) {
        this.blackKeys.push(midi);
      } else {
        this.whiteKeys.push(midi);
      }
    }

    /** 52 white keys span A0 to C8. */
    this.numWhite = this.whiteKeys.length;
  }

  /**
   * Compute key geometry derived from the canvas CSS dimensions.
   * @returns {{ dpr: number, displayW: number, displayH: number,
   *             whiteW: number, whiteH: number, blackW: number, blackH: number }}
   * @private
   */
  _layout() {
    const dpr = window.devicePixelRatio || 1;
    const displayW = this.canvas.clientWidth;
    const displayH = this.canvas.clientHeight;

    const whiteW = displayW / this.numWhite;
    const whiteH = displayH;
    const blackW = whiteW * 0.6;
    const blackH = whiteH * 0.6;

    return { dpr, displayW, displayH, whiteW, whiteH, blackW, blackH };
  }

  /**
   * Return the 0-based positional index of a white key by MIDI number.
   * @param {number} midi
   * @returns {number} Index into this.whiteKeys, or -1 if not a white key
   * @private
   */
  _whiteIndex(midi) {
    return this.whiteKeys.indexOf(midi);
  }

  /**
   * Compute the x-coordinate (CSS px) for a black key.
   * A black key is centred on the boundary between the white key
   * immediately below it and the next white key above.
   * @param {number} midi
   * @param {number} whiteW - White key width in CSS px
   * @param {number} blackW - Black key width in CSS px
   * @returns {number} Left edge x, or -1 if the adjacent white key is missing
   * @private
   */
  _blackKeyX(midi, whiteW, blackW) {
    const lowerWhiteMidi = midi - 1;
    const wi = this._whiteIndex(lowerWhiteMidi);
    if (wi < 0) return -1;
    // Centre the black key on the right edge of the lower white key
    return (wi + 1) * whiteW - blackW / 2;
  }

  /** Mark a MIDI note as actively sounding (will be highlighted on next render). */
  setActive(midi) {
    this.activeKeys.add(midi);
  }

  /** Clear all active key highlights. */
  clearActive() {
    this.activeKeys.clear();
  }

  /**
   * Update the set of MIDI notes that have grains in the corpus.
   * Keys with available grains are drawn brighter than those without.
   * @param {Set<number>} midiSet
   */
  setAvailableMidis(midiSet) {
    this.availableMidis = midiSet;
  }

  /**
   * Determine which MIDI note a click/touch coordinate falls on.
   * Black keys are tested first because they visually overlap the
   * upper portion of adjacent white keys.
   * @param {number} canvasX - X position in CSS pixels
   * @param {number} canvasY - Y position in CSS pixels
   * @returns {number} MIDI note number, or -1 if no key was hit
   */
  hitTest(canvasX, canvasY) {
    const { displayW, displayH, whiteW, whiteH, blackW, blackH } = this._layout();

    // Black keys first -- they sit on top of white keys visually
    for (const midi of this.blackKeys) {
      const x = this._blackKeyX(midi, whiteW, blackW);
      if (x < 0) continue;
      if (canvasX >= x && canvasX <= x + blackW && canvasY <= blackH) {
        return midi;
      }
    }

    // White keys fill the full height
    for (let i = 0; i < this.numWhite; i++) {
      const x = i * whiteW;
      if (canvasX >= x && canvasX <= x + whiteW && canvasY <= whiteH) {
        return this.whiteKeys[i];
      }
    }

    return -1;
  }

  /** Redraw the entire keyboard. Call on every animation frame or state change. */
  render() {
    const ctx = this.ctx;
    const { dpr, displayW, displayH, whiteW, whiteH, blackW, blackH } = this._layout();

    // DPR-aware backing store: canvas pixel dimensions are scaled up,
    // then ctx.setTransform lets us draw in CSS pixel coordinates.
    const backingW = Math.round(displayW * dpr);
    const backingH = Math.round(displayH * dpr);
    if (this.canvas.width !== backingW || this.canvas.height !== backingH) {
      this.canvas.width = backingW;
      this.canvas.height = backingH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = '#0a0a0f';
    ctx.fillRect(0, 0, displayW, displayH);

    // --- White keys ---
    for (let i = 0; i < this.numWhite; i++) {
      const midi = this.whiteKeys[i];
      const x = i * whiteW;
      const isActive = this.activeKeys.has(midi);
      const hasGrains = this.availableMidis.has(midi);

      if (isActive) {
        const pc = midi % 12;
        const hue = PITCH_HUES_255[pc];
        ctx.fillStyle = hueToRgb(hue, 0.9);
      } else if (hasGrains) {
        ctx.fillStyle = '#e8e8e8';
      } else {
        ctx.fillStyle = '#999'; // dimmed -- no grains available
      }

      // Inset by 0.5px on each side for visible gaps between keys
      ctx.fillRect(x + 0.5, 0, whiteW - 1, whiteH - 1);

      ctx.strokeStyle = '#333';
      ctx.lineWidth = 0.5;
      ctx.strokeRect(x + 0.5, 0, whiteW - 1, whiteH - 1);
    }

    // --- Black keys (drawn on top) ---
    for (const midi of this.blackKeys) {
      const x = this._blackKeyX(midi, whiteW, blackW);
      if (x < 0) continue;
      const isActive = this.activeKeys.has(midi);
      const hasGrains = this.availableMidis.has(midi);

      if (isActive) {
        const pc = midi % 12;
        const hue = PITCH_HUES_255[pc];
        ctx.fillStyle = hueToRgb(hue, 0.85);
      } else if (hasGrains) {
        ctx.fillStyle = '#222';
      } else {
        ctx.fillStyle = '#444'; // dimmed -- no grains available
      }

      ctx.fillRect(x, 0, blackW, blackH);

      ctx.strokeStyle = '#111';
      ctx.lineWidth = 0.5;
      ctx.strokeRect(x, 0, blackW, blackH);
    }
  }
}
