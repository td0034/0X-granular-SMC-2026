#!/usr/bin/env python3
"""Figure 4: Cross-synthesis — sample-level detail.

Two panels (same style as fig 1), no arrows:
  (top)    Structure waveform + info row (sample count, pitch, cents)
  (bot)    Corpus grains matched by MIDI pitch + info row

Usage:
    python fig_cross_synthesis.py structure.wav corpus.wav [--n-grains 6]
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


def midi_frac(n_samples, sr):
    if n_samples <= 0:
        return float(REFERENCE_MIDI)
    d = n_samples / sr
    return REFERENCE_MIDI + 12 * np.log2(REFERENCE_DURATION / d)


def pc_color(pc, saturation=0.8, value=0.85, alpha=1.0):
    h = PC_HUES.get(pc % 12, 0)
    rgb = hsv_to_rgb([h, saturation, value])
    return (*rgb, alpha)


def split_audio(y, sr, min_samples=32):
    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    merged = merge_short_segments(segs, min_samples)
    grains = []
    for s, e in merged:
        if e <= s:
            continue
        mf = midi_frac(e - s, sr)
        mi = round(mf)
        grains.append({
            'start': s, 'end': e, 'n': e - s,
            'midi': mi, 'pc': mi % 12,
            'cents': (mf - mi) * 100,
            'samples': y[s:e].copy(),
        })
    return grains


def match_grain(target_midi, corpus_by_midi, rng):
    if target_midi in corpus_by_midi and corpus_by_midi[target_midi]:
        return rng.choice(corpus_by_midi[target_midi])
    for delta in range(1, 7):
        for m in [target_midi + delta, target_midi - delta]:
            if m in corpus_by_midi and corpus_by_midi[m]:
                return rng.choice(corpus_by_midi[m])
    target_pc = target_midi % 12
    for m, gs in corpus_by_midi.items():
        if m % 12 == target_pc and gs:
            return rng.choice(gs)
    closest = min(corpus_by_midi.keys(), key=lambda m: abs(m - target_midi))
    return rng.choice(corpus_by_midi[closest])


def draw_panel(ax, ax_info, grains, pc_override, x_offset, title, show_xlabel=False):
    """Draw waveform panel + info row, matching fig 1 style."""
    peak = max(np.max(np.abs(g['samples'])) for g in grains) * 1.25
    x_max = grains[-1]['end'] - x_offset

    for i, g in enumerate(grains):
        x = np.arange(g['start'], g['end']) - x_offset
        pc = pc_override[i] if pc_override else g['pc']
        color = pc_color(pc, saturation=0.65, value=0.5)
        fill = pc_color(pc, saturation=0.15, value=0.97, alpha=0.4)

        ax.axvspan(x[0], x[-1] + 1, color=fill, zorder=0)
        ax.plot(x, g['samples'], color=color, linewidth=0.8, zorder=2)
        ax.plot(x, g['samples'], 'o', color=color, markersize=1.5, zorder=3)

        # ZC boundary
        ax.axvline(x[0], color='#333', linewidth=1.0, alpha=0.7, zorder=4)
        ax.plot(x[0], 0, marker='^', color='#333', markersize=5, zorder=5)

    ax.axhline(0, color='#aaa', linewidth=0.5, zorder=1)
    ax.set_ylim(-peak, peak)
    ax.set_xlim(0, x_max)
    ax.set_ylabel("Amp", fontsize=7)
    # No title — described in caption
    ax.tick_params(labelsize=6)
    if show_xlabel:
        ax.set_xlabel("Sample offset", fontsize=7)
    else:
        plt.setp(ax.get_xticklabels(), visible=False)

    # Info row
    ax_info.set_xlim(0, x_max)
    ax_info.set_ylim(0, 1)
    ax_info.axis('off')
    for i, g in enumerate(grains):
        x0 = g['start'] - x_offset
        x1 = g['end'] - x_offset
        cx = (x0 + x1) / 2
        pc = pc_override[i] if pc_override else g['pc']
        fill = pc_color(pc, saturation=0.15, value=0.97, alpha=0.4)
        ax_info.axvspan(x0, x1, color=fill, zorder=0)
        if i > 0:
            ax_info.axvline(x0, color='#ccc', linewidth=0.4)
        note = NOTE_NAMES[g['pc']]
        oct_n = (g['midi'] // 12) - 1
        cents = f"{g['cents']:+.0f}c" if abs(g['cents']) >= 0.5 else "±0c"
        ax_info.text(cx, 0.55, f"{g['n']} smp \u2192 {note}{oct_n}",
                    ha='center', va='center', fontsize=5.5, fontweight='bold',
                    color=pc_color(pc, saturation=0.85, value=0.35))
        ax_info.text(cx, 0.15, cents, ha='center', va='center',
                    fontsize=5, color='#666', style='italic')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("structure_file")
    parser.add_argument("corpus_file")
    parser.add_argument("--n-grains", type=int, default=6)
    parser.add_argument("--target-sr", type=int, default=48000)
    args = parser.parse_args()

    import librosa
    y_struct, sr = librosa.load(args.structure_file, sr=args.target_sr, mono=True)
    y_corpus, _ = librosa.load(args.corpus_file, sr=args.target_sr, mono=True)

    struct_grains = split_audio(y_struct, sr)
    corpus_grains = split_audio(y_corpus, sr)
    print(f"Structure: {len(struct_grains)} grains, Corpus: {len(corpus_grains)} grains")

    corpus_by_midi = {}
    for g in corpus_grains:
        corpus_by_midi.setdefault(g['midi'], []).append(g)

    N = args.n_grains

    # Find good structure run (same logic as fig 1)
    zc = rising_zero_crossings(y_struct)
    zc_set = set(zc.tolist())

    best_idx, best_score = 0, -1
    for i in range(len(struct_grains) - N):
        run = struct_grains[i:i + N]
        total = sum(g['n'] for g in run)
        if total > 1200:
            continue
        # Check no internal zero-crossings
        has_internal = False
        for g in run:
            for idx in range(g['start'] + 1, g['end'] - 1):
                if idx in zc_set:
                    has_internal = True
                    break
            if has_internal:
                break
        if has_internal:
            continue
        peaks = [np.max(np.abs(g['samples'])) for g in run]
        min_p = min(peaks)
        if min_p < 0.03:
            continue
        consistency = min_p / max(peaks)
        pcs = len(set(g['pc'] for g in run))
        score = consistency * 5 + min_p * 20 + pcs * 3
        if score > best_score:
            best_score = score
            best_idx = i

    sel_struct = struct_grains[best_idx:best_idx + N]

    # Match each structure grain to corpus
    rng = np.random.default_rng(42)
    sel_corpus = [match_grain(g['midi'], corpus_by_midi, rng) for g in sel_struct]

    print(f"Selected {N} structure grains at idx {best_idx}:")
    for i, (sg, cg) in enumerate(zip(sel_struct, sel_corpus)):
        print(f"  {i}: struct {NOTE_NAMES[sg['pc']]} (m{sg['midi']}, {sg['n']}smp) → "
              f"corpus {NOTE_NAMES[cg['pc']]} (m{cg['midi']}, {cg['n']}smp)")

    # Lay corpus grains end-to-end with fake contiguous positions
    fake_corpus = []
    pos = 0
    for i, cg in enumerate(sel_corpus):
        g = dict(cg)
        g['start'] = pos
        g['end'] = pos + cg['n']
        g['samples'] = cg['samples'].copy()
        fake_corpus.append(g)
        pos += cg['n']

    # Pitch class colors come from structure (to show matching)
    struct_pcs = [g['pc'] for g in sel_struct]

    # --- Figure ---
    fig = plt.figure(figsize=(7, 5.2))
    gs_fig = fig.add_gridspec(5, 1, height_ratios=[1, 0.22, 0.15, 1, 0.22],
                              hspace=0.08, left=0.08, right=0.97, top=0.95, bottom=0.06)

    ax_struct = fig.add_subplot(gs_fig[0])
    ax_struct_info = fig.add_subplot(gs_fig[1])
    ax_spacer = fig.add_subplot(gs_fig[2])
    ax_spacer.axis('off')
    ax_corpus = fig.add_subplot(gs_fig[3])
    ax_corpus_info = fig.add_subplot(gs_fig[4])

    x_off_s = sel_struct[0]['start']
    draw_panel(ax_struct, ax_struct_info, sel_struct, None, x_off_s, "")
    ax_struct.text(0.01, 0.95, '(a)', transform=ax_struct.transAxes,
                  fontsize=8, fontweight='bold', va='top')

    draw_panel(ax_corpus, ax_corpus_info, fake_corpus, struct_pcs, 0, "",
               show_xlabel=True)
    ax_corpus.text(0.01, 0.95, '(b)', transform=ax_corpus.transAxes,
                  fontsize=8, fontweight='bold', va='top')

    # Save
    out_path = Path(__file__).parent / "fig_cross_synthesis.pdf"
    fig.savefig(out_path, dpi=300)
    print(f"Saved: {out_path}")
    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, dpi=150)
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
