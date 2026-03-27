/**
 * constants.js — Shared constants and colour helpers
 *
 * Single source of truth for pitch-class hue mapping, reference tuning,
 * note names, and colour conversion functions used across the UI.
 */

/**
 * Grain duration corresponding to MIDI 60 (middle C, ~262 Hz).
 * Used as the anchor for the duration-to-MIDI mapping:
 *   midi = round(60 + 12 * log2(REFERENCE_DURATION / duration))
 * @type {number}
 */
export const REFERENCE_DURATION = 0.00382225643; // seconds

/** @type {number} MIDI note number for the reference duration. */
export const REFERENCE_MIDI = 60;

/** Chromatic note names starting at pitch class 0 (C). */
export const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

/**
 * Maps pitch class (0-11) to a hue on a 0-255 scale.
 * Entries are ordered by the circle of fifths so that harmonically
 * related keys receive adjacent colours (smooth rainbow around the cycle).
 * @type {Record<number, number>}
 */
export const PITCH_HUES_255 = {
  0: 0,      // C  — Red
  7: 21,     // G  — Orange
  2: 42,     // D  — Yellow
  9: 64,     // A  — Light green
  4: 85,     // E  — Green
  11: 107,   // B  — Cyan
  6: 128,    // F# — Blue
  1: 150,    // C# — Purple
  8: 171,    // G# — Magenta
  3: 193,    // D# — Pink
  10: 214,   // A# — Light pink
  5: 235,    // F  — Light purple
};

/**
 * Convert a 0-255 hue to a CSS `rgb()` string using the HSV model
 * with full saturation.
 * @param {number} hue255     - Hue on a 0-255 scale (wraps via mod 6)
 * @param {number} [brightness=1] - HSV value/brightness component (0-1)
 * @returns {string} CSS rgb() colour string
 */
export function hueToRgb(hue255, brightness = 1) {
  // Standard HSV-to-RGB sector decomposition (6 sectors of 60 degrees)
  const h = hue255 / 255;
  const s = 1, v = brightness;
  const i = Math.floor(h * 6);
  const f = h * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  let r, g, b;
  switch (i % 6) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    case 5: r = v; g = p; b = q; break;
  }
  return `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
}

/**
 * Convert a 0-255 hue to a CSS `hsl()` string.
 * Used for Tonnetz hex cell colouring where saturation and lightness vary.
 * @param {number} hue255    - Hue on a 0-255 scale
 * @param {number} saturation - Saturation percentage (0-100)
 * @param {number} lightness  - Lightness percentage (0-100)
 * @returns {string} CSS hsl() colour string
 */
export function hueToHsl(hue255, saturation, lightness) {
  const h = (hue255 / 255) * 360;
  return `hsl(${h}, ${saturation}%, ${lightness}%)`;
}
