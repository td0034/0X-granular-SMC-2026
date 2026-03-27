#!/usr/bin/env python3
"""Figure 2: Grain pitch-class distribution with Tonnetz grid.

Generates a two-panel figure:
  (a) Histogram of grain counts by MIDI note number
  (b) Tonnetz hex grid coloured by grain density per pitch class

Usage:
    python fig2_pitch_distribution.py path/to/audio.wav

Output:
    paper/figures/fig2_pitch_distribution.pdf
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import RegularPolygon
from matplotlib.collections import PatchCollection

# Import the splitter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "diffuse"))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "01_granular_synthesis",
    Path(__file__).resolve().parent.parent.parent / "diffuse" / "01_granular_synthesis.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

rising_zero_crossings = _mod.rising_zero_crossings
slice_segments_covering_all = _mod.slice_segments_covering_all
merge_short_segments = _mod.merge_short_segments

REFERENCE_DURATION = 0.00382225643
REFERENCE_MIDI = 60

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Circle-of-fifths hue mapping (matching the web demo)
PC_HUES = {
    0: 0/255, 7: 21/255, 2: 42/255, 9: 64/255, 4: 85/255, 11: 107/255,
    6: 128/255, 1: 150/255, 8: 171/255, 3: 193/255, 10: 214/255, 5: 235/255,
}


def duration_to_midi(duration: float) -> int:
    if duration <= 0:
        return REFERENCE_MIDI
    return round(REFERENCE_MIDI + 12 * np.log2(REFERENCE_DURATION / duration))


def pc_color(pc: int, saturation: float = 0.85, value: float = 0.9, alpha: float = 1.0):
    from matplotlib.colors import hsv_to_rgb
    h = PC_HUES.get(pc % 12, 0)
    rgb = hsv_to_rgb([h, saturation, value])
    return (*rgb, alpha)


def hex_to_pixel(q, r, size):
    """Axial hex coords to pixel (flat-top hex)."""
    x = size * (3/2 * q)
    y = size * (np.sqrt(3)/2 * q + np.sqrt(3) * r)
    return x, y


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 2: pitch distribution + Tonnetz")
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument("--target-sr", type=int, default=48000)
    args = parser.parse_args()

    import librosa
    y, sr = librosa.load(args.audio_file, sr=args.target_sr, mono=True)

    # Split into grains
    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    merged = merge_short_segments(segs, 32)

    midi_notes = []
    for s, e in merged:
        if e <= s:
            continue
        dur = (e - s) / sr
        midi = duration_to_midi(dur)
        midi_notes.append(midi)

    midi_notes = np.array(midi_notes)
    pitch_classes = midi_notes % 12

    # Count per pitch class
    pc_counts = np.zeros(12, dtype=int)
    for pc in pitch_classes:
        pc_counts[pc] += 1

    print(f"Total grains: {len(midi_notes)}")
    print(f"MIDI range: {midi_notes.min()} - {midi_notes.max()}")
    for i in range(12):
        print(f"  {NOTE_NAMES[i]:>2}: {pc_counts[i]:>6} grains")

    # --- Figure: histogram only ---
    fig, ax_hist = plt.subplots(1, 1, figsize=(3.4, 2.2))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.18, top=0.88)

    midi_min, midi_max = midi_notes.min(), midi_notes.max()
    bins = np.arange(midi_min - 0.5, midi_max + 1.5, 1)
    counts, edges, bars = ax_hist.hist(midi_notes, bins=bins, edgecolor='white', linewidth=0.3)

    # Colour bars by pitch class
    for bar, edge in zip(bars, edges[:-1]):
        midi_val = int(edge + 0.5)
        pc = midi_val % 12
        bar.set_facecolor(pc_color(pc, saturation=0.7, value=0.85))

    ax_hist.set_xlabel("MIDI Note Number", fontsize=8)
    ax_hist.set_ylabel("Grain Count", fontsize=8)
    ax_hist.tick_params(labelsize=7)

    # Save
    out_path = Path(__file__).parent / "fig2_pitch_distribution.pdf"
    fig.savefig(out_path, dpi=300)
    print(f"Saved: {out_path}")
    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, dpi=150)
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
