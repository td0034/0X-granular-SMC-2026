#!/usr/bin/env python3
"""Figure 1: Zero-crossing grain decomposition — detailed view.

Three-row figure showing 4-10 consecutive grains:
  (top)    Waveform with individual samples visible, rising ZC boundaries marked
  (mid)    Sample count per grain
  (bot)    MIDI note ± cents per grain

Usage:
    python fig1_grain_boundaries.py path/to/audio.wav [--n-grains 8]

Output:
    paper/figures/fig1_grain_boundaries.pdf
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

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

PC_HUES = {
    0: 0/255, 7: 21/255, 2: 42/255, 9: 64/255, 4: 85/255, 11: 107/255,
    6: 128/255, 1: 150/255, 8: 171/255, 3: 193/255, 10: 214/255, 5: 235/255,
}


def duration_to_midi_fractional(duration_s):
    """Return fractional MIDI (no rounding) for cents calculation."""
    if duration_s <= 0:
        return float(REFERENCE_MIDI)
    return REFERENCE_MIDI + 12 * np.log2(REFERENCE_DURATION / duration_s)


def pc_color(pc, saturation=0.8, value=0.85, alpha=1.0):
    h = PC_HUES.get(pc % 12, 0)
    rgb = hsv_to_rgb([h, saturation, value])
    return (*rgb, alpha)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_file")
    parser.add_argument("--n-grains", type=int, default=7, help="Number of grains to show")
    parser.add_argument("--min-samples", type=int, default=32)
    parser.add_argument("--target-sr", type=int, default=48000)
    args = parser.parse_args()

    import librosa
    y, sr = librosa.load(args.audio_file, sr=args.target_sr, mono=True)

    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    merged = merge_short_segments(segs, args.min_samples)

    # Build grain list
    grains = []
    for s, e in merged:
        if e <= s:
            continue
        n_samples = e - s
        dur_s = n_samples / sr
        midi_frac = duration_to_midi_fractional(dur_s)
        midi_int = round(midi_frac)
        cents = (midi_frac - midi_int) * 100
        pc = midi_int % 12
        grains.append({
            'start': s, 'end': e, 'n_samples': n_samples,
            'midi': midi_int, 'midi_frac': midi_frac, 'cents': cents, 'pc': pc,
        })

    N = args.n_grains

    # Pre-compute the set of rising ZC indices for quick lookup
    zc_set = set(zc.tolist())

    def count_internal_zcs(grain):
        """Count rising zero-crossings strictly inside the grain (not at start)."""
        count = 0
        for idx in range(grain['start'] + 1, grain['end'] - 1):
            if idx in zc_set:
                count += 1
        return count

    # Find a run of N grains where EACH grain has zero internal rising ZCs
    # (i.e., each grain is a single waveform cycle with no merging)
    best_idx, best_score = 0, -1
    for i in range(len(grains) - N):
        run = grains[i:i + N]
        total_samples = sum(g['n_samples'] for g in run)
        if total_samples > 1500:  # too wide for individual dots
            continue
        # CRITICAL: reject runs where any grain has internal zero-crossings
        internal_zcs = [count_internal_zcs(g) for g in run]
        if any(z > 0 for z in internal_zcs):
            continue
        # Compute per-grain peaks
        peaks = [np.max(np.abs(y[g['start']:g['end']])) for g in run]
        min_peak = min(peaks)
        max_peak = max(peaks)
        if min_peak < 0.03:  # every grain must be audible
            continue
        # Prefer consistent amplitude (ratio close to 1) + loud + diverse
        consistency = min_peak / max_peak if max_peak > 0 else 0
        pcs = len(set(g['pc'] for g in run))
        score = consistency * 5 + min_peak * 20 + pcs * 2
        if score > best_score:
            best_score = score
            best_idx = i

    if best_score < 0:
        print("WARNING: No run found with zero internal ZCs. Relaxing constraint...")
        # Fallback: allow up to 0 internal ZCs on average
        for i in range(len(grains) - N):
            run = grains[i:i + N]
            total_samples = sum(g['n_samples'] for g in run)
            if total_samples > 1500:
                continue
            peaks = [np.max(np.abs(y[g['start']:g['end']])) for g in run]
            min_peak = min(peaks)
            if min_peak < 0.03:
                continue
            max_peak = max(peaks)
            consistency = min_peak / max_peak if max_peak > 0 else 0
            pcs = len(set(g['pc'] for g in run))
            score = consistency * 5 + min_peak * 20 + pcs * 2
            if score > best_score:
                best_score = score
                best_idx = i

    sel = grains[best_idx:best_idx + N]
    total_samples = sum(g['n_samples'] for g in sel)
    global_start = sel[0]['start']
    global_end = sel[-1]['end']

    print(f"Selected {N} grains at idx {best_idx}, samples {global_start}-{global_end} "
          f"({total_samples} samples, {total_samples/sr*1000:.1f} ms)")
    for i, g in enumerate(sel):
        note = NOTE_NAMES[g['pc']]
        oct_num = (g['midi'] // 12) - 1
        print(f"  Grain {i}: {g['n_samples']} samples, "
              f"MIDI {g['midi']} ({note}{oct_num}) {g['cents']:+.0f}c")

    # --- Figure ---
    fig = plt.figure(figsize=(7, 3.8))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 0.25, 0.25],
                          hspace=0.08, left=0.08, right=0.97, top=0.93, bottom=0.05)
    ax_wave = fig.add_subplot(gs[0])
    ax_samples = fig.add_subplot(gs[1], sharex=ax_wave)
    ax_midi = fig.add_subplot(gs[2], sharex=ax_wave)

    # Sample indices as x-axis (relative to first grain start)
    x_offset = global_start

    # --- Top: Waveform with individual samples ---
    for i, g in enumerate(sel):
        s, e = g['start'], g['end']
        x = np.arange(s, e) - x_offset
        samples = y[s:e]
        color = pc_color(g['pc'], saturation=0.65, value=0.5)
        fill = pc_color(g['pc'], saturation=0.15, value=0.97, alpha=0.4)

        # Shaded region for this grain
        ax_wave.axvspan(x[0], x[-1] + 1, color=fill, zorder=0)

        # Plot waveform as line + dots
        ax_wave.plot(x, samples, color=color, linewidth=0.8, zorder=2)
        ax_wave.plot(x, samples, 'o', color=color, markersize=1.5, zorder=3)

        # Rising zero-crossing marker at grain start
        if i > 0:
            ax_wave.axvline(x[0], color='#333', linewidth=1.0, linestyle='-', zorder=4, alpha=0.7)
            # Small triangle marker at the zero line
            ax_wave.plot(x[0], 0, marker='^', color='#333', markersize=5, zorder=5)

    # Zero line
    ax_wave.axhline(0, color='#aaa', linewidth=0.5, zorder=1)

    # Mark the first boundary too
    ax_wave.axvline(0, color='#333', linewidth=1.0, linestyle='-', zorder=4, alpha=0.7)
    ax_wave.plot(0, 0, marker='^', color='#333', markersize=5, zorder=5)

    peak = max(np.max(np.abs(y[g['start']:g['end']])) for g in sel) * 1.25
    ax_wave.set_ylim(-peak, peak)
    ax_wave.set_ylabel("Amplitude", fontsize=7.5)
    # No title — described in caption
    ax_wave.tick_params(labelsize=6.5)
    plt.setp(ax_wave.get_xticklabels(), visible=False)

    # --- Middle: Sample count per grain ---
    ax_samples.set_ylim(0, 1)
    ax_samples.axis('off')
    for i, g in enumerate(sel):
        x_center = (g['start'] + g['end']) / 2 - x_offset
        fill = pc_color(g['pc'], saturation=0.15, value=0.97, alpha=0.4)
        ax_samples.axvspan(g['start'] - x_offset, g['end'] - x_offset,
                          color=fill, zorder=0)
        if i > 0:
            ax_samples.axvline(g['start'] - x_offset, color='#ccc', linewidth=0.4)

        ax_samples.text(x_center, 0.5, f"{g['n_samples']}\nsamples",
                       ha='center', va='center', fontsize=6.5, fontweight='bold',
                       color=pc_color(g['pc'], saturation=0.8, value=0.35))

    # --- Bottom: MIDI note ± cents ---
    ax_midi.set_ylim(0, 1)
    ax_midi.axis('off')
    for i, g in enumerate(sel):
        x_center = (g['start'] + g['end']) / 2 - x_offset
        fill = pc_color(g['pc'], saturation=0.15, value=0.97, alpha=0.4)
        ax_midi.axvspan(g['start'] - x_offset, g['end'] - x_offset,
                       color=fill, zorder=0)
        if i > 0:
            ax_midi.axvline(g['start'] - x_offset, color='#ccc', linewidth=0.4)

        note = NOTE_NAMES[g['pc']]
        oct_num = (g['midi'] // 12) - 1
        cents_str = f"{g['cents']:+.0f}c" if abs(g['cents']) >= 0.5 else "±0c"
        ax_midi.text(x_center, 0.55, f"{note}{oct_num}",
                    ha='center', va='center', fontsize=7.5, fontweight='bold',
                    color=pc_color(g['pc'], saturation=0.9, value=0.3))
        ax_midi.text(x_center, 0.15, cents_str,
                    ha='center', va='center', fontsize=5.5,
                    color='#666', style='italic')

    # Row labels on the left
    ax_samples.text(-0.02, 0.5, 'Length', transform=ax_samples.transAxes,
                   ha='right', va='center', fontsize=6.5, color='#555', style='italic')
    ax_midi.text(-0.02, 0.5, 'Pitch', transform=ax_midi.transAxes,
                ha='right', va='center', fontsize=6.5, color='#555', style='italic')

    # Save
    out_path = Path(__file__).parent / "fig1_grain_boundaries.pdf"
    fig.savefig(out_path, dpi=300)
    print(f"Saved: {out_path}")
    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, dpi=150)
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
