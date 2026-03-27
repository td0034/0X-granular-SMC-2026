#!/usr/bin/env python3
"""Three-way boundary comparison: ZC vs FW-Rect vs FW-Hann.

Compares zero-crossing grains (no windowing) against fixed-window grains
with rectangular and Hann envelopes. Measures boundary amplitude, energy
discontinuity, and reconstruction SNR.

Usage:
    python boundary_compare_hann.py path/to/audio1.m4a [path/to/audio2.m4a ...]
"""

import sys
from pathlib import Path

import numpy as np

# Import splitting functions
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "diffuse"))
import importlib.util
_mod_path = Path(__file__).resolve().parent.parent.parent / "diffuse" / "01_granular_synthesis.py"
_spec = importlib.util.spec_from_file_location("granular_synthesis", _mod_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

rising_zero_crossings = _mod.rising_zero_crossings
slice_segments_covering_all = _mod.slice_segments_covering_all
merge_short_segments = _mod.merge_short_segments


def get_zc_boundaries(y, min_samples=32):
    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    segs = merge_short_segments(segs, min_samples)
    return [s for s, e in segs[1:]]


def get_fw_boundaries(y, window_size=1024):
    return list(range(window_size, len(y), window_size))


def apply_hann_per_grain(y, window_size=1024):
    """Apply Hann window to each fixed-window grain, concatenate (no overlap)."""
    out = np.zeros_like(y)
    pos = 0
    while pos + window_size <= len(y):
        win = np.hanning(window_size)
        out[pos:pos + window_size] = y[pos:pos + window_size] * win
        pos += window_size
    # Remainder
    if pos < len(y):
        remainder = len(y) - pos
        win = np.hanning(remainder)
        out[pos:] = y[pos:] * win
    return out


def boundary_amplitude(y, boundaries):
    """Mean absolute signal value at boundary points."""
    amps = []
    for b in boundaries:
        if 0 < b < len(y):
            amps.append((abs(float(y[b])) + abs(float(y[b - 1]))) / 2)
    return float(np.mean(amps)) if amps else 0.0


def energy_discontinuity(y, boundaries, half_win=32):
    """Mean RMS energy ratio across boundaries."""
    ratios = []
    for b in boundaries:
        if b - half_win < 0 or b + half_win >= len(y):
            continue
        rms_pre = np.sqrt(np.mean(y[b - half_win:b] ** 2))
        rms_post = np.sqrt(np.mean(y[b:b + half_win] ** 2))
        if rms_pre > 0:
            ratios.append(abs(rms_post - rms_pre) / rms_pre)
        else:
            ratios.append(float(rms_post > 0))
    return float(np.mean(ratios)) if ratios else 0.0


def compute_snr(original, reconstructed):
    """Signal-to-noise ratio in dB."""
    noise = original - reconstructed
    sig_pow = np.mean(original ** 2)
    noise_pow = np.mean(noise ** 2)
    if noise_pow == 0:
        return float('inf')
    return 10 * np.log10(sig_pow / noise_pow)


def run_three_way(audio_path, sr=48000, min_samples=32, window_size=1024):
    import librosa
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    name = Path(audio_path).stem

    # ZC boundaries and signal (unmodified)
    zc_bounds = get_zc_boundaries(y, min_samples)

    # FW boundaries
    fw_bounds = get_fw_boundaries(y, window_size)

    # FW-Hann: windowed signal
    y_hann = apply_hann_per_grain(y, window_size)

    # Metrics
    zc_bamp = boundary_amplitude(y, zc_bounds)
    fw_bamp = boundary_amplitude(y, fw_bounds)
    fh_bamp = boundary_amplitude(y_hann, fw_bounds)

    zc_edisc = energy_discontinuity(y, zc_bounds)
    fw_edisc = energy_discontinuity(y, fw_bounds)
    fh_edisc = energy_discontinuity(y_hann, fw_bounds)

    # Reconstruction SNR
    # ZC: concatenation = original (perfect)
    zc_snr = float('inf')
    # FW-Rect: concatenation = original (no modification)
    fw_snr = float('inf')
    # FW-Hann: windowed signal differs from original
    fh_snr = compute_snr(y, y_hann)

    return {
        'name': name,
        'zc_bamp': zc_bamp, 'fw_bamp': fw_bamp, 'fh_bamp': fh_bamp,
        'zc_edisc': zc_edisc, 'fw_edisc': fw_edisc, 'fh_edisc': fh_edisc,
        'zc_snr': zc_snr, 'fw_snr': fw_snr, 'fh_snr': fh_snr,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: boundary_compare_hann.py audio1.m4a [audio2.m4a ...]")
        sys.exit(1)

    files = sys.argv[1:]
    results = []
    for f in files:
        print(f"Processing {f}...")
        r = run_three_way(f)
        results.append(r)

    # Print formatted table
    print("\n" + "=" * 90)
    print("THREE-WAY BOUNDARY COMPARISON: ZC vs FW-Rect vs FW-Hann")
    print("=" * 90)

    print(f"\n{'':16} {'--- Bound. Ampl. ---':>30}  {'--- Energy Disc. ---':>30}  {'Recon SNR':>10}")
    print(f"{'Source':16} {'ZC':>8} {'FW_R':>8} {'FW_H':>8}  {'ZC':>8} {'FW_R':>8} {'FW_H':>8}  {'FW_H (dB)':>10}")
    print("-" * 90)
    for r in results:
        fh_snr_str = f"{r['fh_snr']:.1f}" if r['fh_snr'] != float('inf') else "inf"
        print(f"{r['name']:16} {r['zc_bamp']:>8.3f} {r['fw_bamp']:>8.3f} {r['fh_bamp']:>8.3f}"
              f"  {r['zc_edisc']:>8.2f} {r['fw_edisc']:>8.2f} {r['fh_edisc']:>8.2f}"
              f"  {fh_snr_str:>10}")

    # LaTeX table
    print("\n\nLaTeX table rows:")
    print("-" * 70)
    for r in results:
        fh_snr_str = f"{r['fh_snr']:.1f}" if r['fh_snr'] != float('inf') else r"$\infty$"
        print(f"            {r['name']:16} & .{int(r['zc_bamp']*1000):03d} & .{int(r['fw_bamp']*1000):03d} & .{int(r['fh_bamp']*1000):03d}"
              f" & .{int(r['zc_edisc']*100):02d} & .{int(r['fw_edisc']*100):02d} & .{int(r['fh_edisc']*100):02d}"
              f" & {fh_snr_str} \\\\")


if __name__ == "__main__":
    main()
