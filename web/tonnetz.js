/**
 * tonnetz.js — Tonnetz grid canvas renderer (axial hex coordinates)
 *
 * Renders a neo-Riemannian Tonnetz as a hexagonal grid on a canvas element.
 * Each hexagon represents a MIDI note number derived from axial coordinates:
 *
 *   midi = 4*q + 7*r
 *
 * The three hex-neighbor axes correspond to musical intervals:
 *   Right   (+q)       = major third  (+4 semitones)
 *   Up-right (+r)      = perfect fifth (+7 semitones)
 *   Up-left  (-q, +r)  = minor third  (+3 semitones)
 *
 * Note: the companion paper uses the equivalent formula m(x,y) = 3x + 4y
 * over a different coordinate basis; both produce the same lattice.
 *
 * Pointy-top hexagons, DPR-aware (retina-sharp) rendering.
 * Hex size auto-fits to the canvas display dimensions via {@link _fitHexSize}.
 */

import { PITCH_HUES_255, NOTE_NAMES, hueToHsl } from './constants.js';

/**
 * Renders and manages interaction for the Tonnetz hex grid.
 *
 * @example
 *   const tn = new TonnetzRenderer(canvasEl);
 *   tn.setAvailableGrains(new Set([60, 64, 67]));
 *   tn.render();
 */
export class TonnetzRenderer {
  /**
   * @param {HTMLCanvasElement} canvas - Target canvas element.
   * @param {Object} [options] - Reserved for future configuration.
   */
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');

    // Axial grid bounds (q = major-third axis, r = perfect-fifth axis)
    this.qMin = 0;
    this.qMax = 12;
    this.rMin = 0;
    this.rMax = 11;
    this.padding = 20; // CSS pixels around the grid

    // Build cells: each (q, r) maps to one MIDI note via 4*q + 7*r.
    // Multiple (q, r) pairs can map to the same MIDI note.
    this.cells = [];
    this.midiToCells = {}; // midi → [cell, ...] (reverse lookup)

    for (let r = this.rMin; r <= this.rMax; r++) {
      for (let q = this.qMin; q <= this.qMax; q++) {
        const midi = 4 * q + 7 * r;
        if (midi < 0 || midi > 127) continue;
        // Positive-modulo pitch class (0 = C, 1 = C#, …, 11 = B)
        const pc = ((midi % 12) + 12) % 12;
        const cell = { q, r, midi, pc };
        this.cells.push(cell);
        if (!this.midiToCells[midi]) this.midiToCells[midi] = [];
        this.midiToCells[midi].push(cell);
      }
    }

    this.activeMidi = -1;          // currently playing MIDI note, or -1
    this.grainMidis = new Set();   // MIDI notes with available grains
    this.hexSize = 26;             // CSS pixels; recalculated each render

    // Default bounds for reset when no grains are loaded
    this._defaultQ = [0, 12];
    this._defaultR = [0, 11];
  }

  /**
   * Update the set of MIDI notes that have grains in the corpus.
   * Cells with grains are rendered brighter than empty cells.
   * @param {Set<number>} midiSet
   */
  setAvailableGrains(midiSet) {
    this.grainMidis = midiSet;
  }

  /** No-op — kept for interface parity with alternative renderers. */
  setAvailablePitchClasses(_pcSet) {}

  /** Rebuild cells array from current q/r bounds. */
  _rebuildCells() {
    this.cells = [];
    this.midiToCells = {};
    for (let r = this.rMin; r <= this.rMax; r++) {
      for (let q = this.qMin; q <= this.qMax; q++) {
        const midi = 4 * q + 7 * r;
        if (midi < 0 || midi > 127) continue;
        const pc = ((midi % 12) + 12) % 12;
        const cell = { q, r, midi, pc };
        this.cells.push(cell);
        if (!this.midiToCells[midi]) this.midiToCells[midi] = [];
        this.midiToCells[midi].push(cell);
      }
    }
  }

  /**
   * Auto-narrow q/r range to fit the MIDI values present in the corpus.
   * Computes conservative axis bounds from midiMin/midiMax by inverting
   * the q and r contributions (midi = 4q + 7r), with a 1-cell margin.
   * @param {Set<number>|null} midiSet - Currently loaded MIDI notes.
   */
  updateBounds(midiSet) {
    if (!midiSet || midiSet.size === 0) {
      // Reset to defaults
      this.qMin = this._defaultQ[0];
      this.qMax = this._defaultQ[1];
      this.rMin = this._defaultR[0];
      this.rMax = this._defaultR[1];
    } else {
      let midiMin = 127, midiMax = 0;
      for (const m of midiSet) {
        if (m < midiMin) midiMin = m;
        if (m > midiMax) midiMax = m;
      }
      // Estimate axis ranges from MIDI extremes.
      // These are loose bounds — not every (q,r) cell will be populated,
      // but the grid will cover all notes with some headroom.
      this.rMin = Math.max(0, Math.floor(midiMin / 7) - 1);
      this.rMax = Math.min(18, Math.ceil(midiMax / 7) + 1);
      this.qMin = Math.max(0, Math.floor(midiMin / 4) - 1);
      this.qMax = Math.min(32, Math.ceil(midiMax / 4) + 1);
      // Prevent the grid from exceeding useful MIDI range
      if (4 * this.qMax + 7 * this.rMax > 140) {
        this.qMax = Math.min(this.qMax, Math.floor((140 - 7 * this.rMin) / 4));
      }
    }
    this._rebuildCells();
  }

  /**
   * Highlight the cell(s) for a MIDI note (e.g. during grain playback).
   * @param {number} midi - MIDI note number to highlight.
   * @param {number} _pc  - Pitch class (unused; kept for interface parity).
   */
  setActive(midi, _pc) {
    this.activeMidi = midi;
  }

  /** Clear the active-note highlight. */
  clearActive() {
    this.activeMidi = -1;
  }

  /**
   * Compute the largest hex size (CSS px) that fits the grid inside the canvas.
   *
   * Pointy-top hex geometry:
   *   Column spacing = sqrt(3) * size
   *   Row spacing    = 1.5 * size
   *   Each +r row is offset right by half a column width (axial stagger).
   *
   * @param {number} displayW - Canvas CSS width in pixels.
   * @param {number} displayH - Canvas CSS height in pixels.
   * @returns {number} Hex size in CSS pixels (floored to integer).
   */
  _fitHexSize(displayW, displayH) {
    const sq3 = Math.sqrt(3);
    const qRange = this.qMax - this.qMin;
    const rRange = this.rMax - this.rMin;
    const pad2 = this.padding * 2;
    // Horizontal: q columns + half-column stagger from r rows + 1 for edge padding
    const sW = (displayW - pad2) / (sq3 * (qRange + rRange / 2 + 1));
    // Vertical: r rows at 1.5*size spacing + 2*size for top/bottom hex extent
    const sH = (displayH - pad2) / (1.5 * rRange + 2);
    return Math.floor(Math.min(sW, sH));
  }

  /**
   * Convert axial (q, r) to CSS pixel centre of the hexagon.
   *
   * Pointy-top layout:
   *   x = sqrt(3) * (q + r/2)   — each +r row offsets right by half a column
   *   y = 1.5 * r               — rows are spaced 1.5 * size apart
   *
   * The r-axis is flipped (rMax - r) so that higher pitches appear at the top.
   *
   * @param {number} q - Axial q coordinate (major-third axis).
   * @param {number} r - Axial r coordinate (perfect-fifth axis).
   * @returns {{ px: number, py: number }} Centre in CSS pixel space.
   */
  _axialToPixel(q, r) {
    const size = this.hexSize;
    const sq3 = Math.sqrt(3);
    return {
      px: this.padding + size * sq3 * ((q - this.qMin) + (r - this.rMin) / 2) + size,
      py: this.padding + size * 1.5 * (this.rMax - r) + size,
    };
  }

  /**
   * Draw a single pointy-top hexagon with a two-line label.
   *
   * @param {number} cx         - Centre x (CSS px).
   * @param {number} cy         - Centre y (CSS px).
   * @param {number} size       - Hex radius (CSS px).
   * @param {string} fillColor  - CSS fill colour.
   * @param {string} strokeColor - CSS stroke colour.
   * @param {string} label      - Upper label text (note name).
   * @param {string} labelColor - CSS colour for label text.
   * @param {number} midiNum    - Lower label text (MIDI number).
   */
  _drawHex(cx, cy, size, fillColor, strokeColor, label, labelColor, midiNum) {
    const ctx = this.ctx;
    ctx.beginPath();
    for (let i = 0; i < 6; i++) {
      // Pointy-top: first vertex at -30 deg (rotated by -PI/6 from flat-top)
      const angle = (Math.PI / 3) * i - Math.PI / 6;
      const x = cx + size * Math.cos(angle);
      const y = cy + size * Math.sin(angle);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = fillColor;
    ctx.fill();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1;
    ctx.stroke();

    if (label) {
      ctx.fillStyle = labelColor || '#fff';
      ctx.font = `bold ${Math.max(7, size * 0.45)}px monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, cx, cy - size * 0.18);   // note name above centre
      ctx.font = `${Math.max(6, size * 0.35)}px monospace`;
      ctx.fillText(String(midiNum), cx, cy + size * 0.25); // MIDI number below
    }
  }

  /**
   * Find which MIDI note the user clicked/tapped.
   *
   * Uses a nearest-centre distance check (circle approximation of hex).
   * Coordinates must be in CSS pixel space (not canvas backing pixels),
   * because _axialToPixel returns CSS coordinates and DPR scaling is
   * handled by ctx.setTransform in render().
   *
   * @param {number} cssX - Click x in CSS pixels (e.g. from getBoundingClientRect).
   * @param {number} cssY - Click y in CSS pixels.
   * @returns {number} MIDI note number, or -1 if no hex was hit.
   */
  hitTest(cssX, cssY) {
    let bestMidi = -1;
    let bestDist = Infinity;
    const maxDist = this.hexSize;

    for (const cell of this.cells) {
      const { px, py } = this._axialToPixel(cell.q, cell.r);
      const dx = cssX - px;
      const dy = cssY - py;
      const dist = Math.sqrt(dx * dx + dy * dy);
      if (dist < maxDist && dist < bestDist) {
        bestDist = dist;
        bestMidi = cell.midi;
      }
    }
    return bestMidi;
  }

  /**
   * Redraw the entire Tonnetz grid.
   *
   * DPR-aware: the canvas backing store is sized to displaySize * devicePixelRatio,
   * then ctx.setTransform scales all drawing so coordinates remain in CSS pixels.
   * This produces crisp rendering on retina/HiDPI displays.
   *
   * Cell colouring uses circle-of-fifths hue mapping (from constants.js)
   * with three visual states:
   *   - Active (currently sounding): full saturation, white stroke
   *   - Has grains: medium saturation, visible label
   *   - Empty: dim, dark label
   */
  render() {
    const ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const displayW = this.canvas.clientWidth;
    const displayH = this.canvas.clientHeight;

    // Resize backing buffer only when dimensions change (avoids re-allocation)
    const backingW = Math.round(displayW * dpr);
    const backingH = Math.round(displayH * dpr);
    if (this.canvas.width !== backingW || this.canvas.height !== backingH) {
      this.canvas.width = backingW;
      this.canvas.height = backingH;
    }
    // All subsequent drawing uses CSS pixel units thanks to this transform
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    this.hexSize = this._fitHexSize(displayW, displayH);

    ctx.clearRect(0, 0, displayW, displayH);
    ctx.fillStyle = '#0a0a0f';
    ctx.fillRect(0, 0, displayW, displayH);

    for (const cell of this.cells) {
      const { px, py } = this._axialToPixel(cell.q, cell.r);
      const hue = PITCH_HUES_255[cell.pc];
      const isActive = cell.midi === this.activeMidi;
      const hasGrains = this.grainMidis.has(cell.midi);

      let fillColor, strokeColor, labelColor;
      const label = NOTE_NAMES[cell.pc];

      if (isActive) {
        fillColor = hueToHsl(hue, 100, 55);
        strokeColor = '#fff';
        labelColor = '#fff';
      } else if (hasGrains) {
        fillColor = hueToHsl(hue, 50, 12);
        strokeColor = hueToHsl(hue, 40, 20);
        labelColor = '#888';
      } else {
        fillColor = hueToHsl(hue, 20, 5);
        strokeColor = hueToHsl(hue, 15, 10);
        labelColor = '#333';
      }

      this._drawHex(px, py, this.hexSize, fillColor, strokeColor, label, labelColor, cell.midi);
    }

    // Axis legend — indicates musical-interval directions at canvas edges
    ctx.font = '10px monospace';
    ctx.fillStyle = '#555';

    ctx.textAlign = 'right';
    ctx.fillText('M3 \u2192', displayW - 8, displayH - 8);  // major thirds → right

    ctx.textAlign = 'right';
    ctx.fillText('P5 \u2197', displayW - 8, 16);             // perfect fifths → up-right

    ctx.textAlign = 'left';
    ctx.fillText('m3 \u2196', 8, 16);                        // minor thirds → up-left
  }
}
