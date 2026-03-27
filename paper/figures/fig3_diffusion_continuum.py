#!/usr/bin/env python3
"""Figure 3 (optional): Diffusion continuum comparison.

Generates a 4-panel stacked waveform figure showing the same source
at diffusion levels 0, 0.3, 0.7, and 1.0.

Usage:
    python fig3_diffusion_continuum.py path/to/audio.wav [--duration-sec 2]

Output:
    paper/figures/fig3_diffusion_continuum.pdf

Requires the diffuse/01_granular_synthesis.py module.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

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


def split_to_grain_buffers(y, min_samples=32):
    """Split signal and return list of grain arrays."""
    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    merged = merge_short_segments(segs, min_samples)
    return [y[s:e].copy() for s, e in merged if e > s]


def simulate_diffusion(grains, sr, duration_sec, diffusion):
    """Simulate diffusion playback (simplified backbone + overlay).

    Returns mono output as Float32Array-like numpy array.
    """
    rng = np.random.default_rng(42)
    n_out = int(duration_sec * sr)
    out = np.zeros(n_out)
    n_grains = len(grains)
    if n_grains == 0:
        return out

    # Backbone: sequential with random jumps
    backbone = np.zeros(n_out)
    cursor_idx = 0
    pos = 0
    while pos < n_out:
        g = grains[cursor_idx % n_grains]
        take = min(len(g), n_out - pos)
        backbone[pos:pos + take] = g[:take]
        pos += take
        cursor_idx += 1
        # Random jump
        if diffusion > 0 and rng.random() < diffusion:
            max_jump = max(1, int(0.1 * n_grains))
            step = 1 + int(rng.exponential(1 + 10 * diffusion))
            step = min(step, max_jump)
            if rng.random() < 0.5:
                step = -step
            cursor_idx = (cursor_idx + step) % n_grains

    # Overlay cloud (Poisson)
    if diffusion > 0:
        overlay = np.zeros(n_out)
        base_rate = 120
        rate = base_rate * (0.25 + 1.75 * diffusion)
        block_size = 128
        for block_start in range(0, n_out, block_size):
            expected = rate * block_size / sr
            k = rng.poisson(expected)
            for _ in range(min(k, 8)):
                neighborhood = max(1, int(n_grains * 0.05))
                delta = rng.integers(-neighborhood, neighborhood + 1)
                idx = (cursor_idx + delta) % n_grains
                g = grains[idx]
                gain_var = 0.3 + rng.random() * 0.7
                start = block_start + rng.integers(0, block_size)
                end = min(start + len(g), n_out)
                take = end - start
                if take > 0:
                    overlay[start:end] += g[:take] * gain_var

        # Mix
        out = (1 - diffusion) * backbone + diffusion * overlay
    else:
        out = backbone

    # Soft limit
    out = np.tanh(out)
    return out


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 3: diffusion continuum")
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument("--duration-sec", type=float, default=2.0, help="Output duration (default: 2.0)")
    parser.add_argument("--target-sr", type=int, default=48000, help="Target sample rate (default: 48000)")
    args = parser.parse_args()

    import librosa
    y, sr = librosa.load(args.audio_file, sr=args.target_sr, mono=True)
    grains = split_to_grain_buffers(y, min_samples=32)
    print(f"Loaded {len(y)} samples, {len(grains)} grains")

    diffusion_levels = [0.0, 0.3, 0.7, 1.0]
    outputs = []
    for d in diffusion_levels:
        print(f"  Simulating diffusion={d:.1f}...")
        out = simulate_diffusion(grains, sr, args.duration_sec, d)
        outputs.append(out)

    # Normalize all outputs so the loudest panel fills the view
    global_peak = max(np.max(np.abs(o)) for o in outputs)
    if global_peak > 0:
        outputs = [o / global_peak for o in outputs]

    # Plot
    fig, axes = plt.subplots(4, 1, figsize=(7, 5), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.4, left=0.08, right=0.98, top=0.95, bottom=0.08)

    t = np.arange(len(outputs[0])) / sr * 1000  # time in ms

    for ax, out, d in zip(axes, outputs, diffusion_levels):
        ax.plot(t, out, color='#555', linewidth=0.3)
        ax.axhline(0, color='#999', linewidth=0.3)
        ax.set_ylabel("Amp", fontsize=7)
        ax.set_ylim(-1.15, 1.15)
        ax.tick_params(labelsize=7)

        label = f"$\\delta$ = {d:.1f}"
        if d == 0:
            label += " (original)"
        elif d == 1:
            label += " (granular cloud)"
        ax.set_title(label, fontsize=9, fontweight='bold', loc='left')

    axes[-1].set_xlabel("Time (ms)", fontsize=8)

    out_path = Path(__file__).parent / "fig3_diffusion_continuum.pdf"
    fig.savefig(out_path, dpi=300)
    print(f"Saved: {out_path}")

    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, dpi=150)
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
