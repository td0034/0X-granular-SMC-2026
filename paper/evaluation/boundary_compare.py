#!/usr/bin/env python3
"""Compare boundary artefacts: zero-crossing grains vs fixed-window grains.

For each method, extracts short analysis windows centred on grain boundaries
and measures:
  1. Sample-level energy discontinuity (amplitude jump at boundary)
  2. Spectral flux at boundaries (frame-to-frame spectral change)
  3. Click artefact energy (high-frequency energy at boundaries)

Usage:
    python boundary_compare.py path/to/audio.wav [--min-samples 32] [--window-size 1024]
"""

import argparse
import sys
import time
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


def get_zc_boundaries(y: np.ndarray, min_samples: int) -> list[int]:
    """Get grain boundary positions using zero-crossing method."""
    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    segs = merge_short_segments(segs, min_samples)
    # Boundaries are the start of each segment (except the first)
    return [s for s, e in segs[1:]]


def get_fixed_boundaries(y: np.ndarray, window_size: int) -> list[int]:
    """Get grain boundary positions using fixed-window method."""
    boundaries = []
    pos = window_size
    while pos < len(y):
        boundaries.append(pos)
        pos += window_size
    return boundaries


def measure_amplitude_discontinuity(y: np.ndarray, boundaries: list[int], half_win: int = 4) -> dict:
    """Measure amplitude discontinuity at each boundary.

    Computes the absolute difference between the last sample before
    and first sample after each boundary.
    """
    jumps = []
    for b in boundaries:
        if b <= 0 or b >= len(y):
            continue
        jump = abs(float(y[b]) - float(y[b - 1]))
        jumps.append(jump)

    jumps = np.array(jumps) if jumps else np.array([0.0])
    return {
        "mean": float(np.mean(jumps)),
        "median": float(np.median(jumps)),
        "max": float(np.max(jumps)),
        "std": float(np.std(jumps)),
        "p95": float(np.percentile(jumps, 95)),
        "p99": float(np.percentile(jumps, 99)),
    }


def measure_energy_discontinuity(y: np.ndarray, boundaries: list[int], half_win: int = 32) -> dict:
    """Measure RMS energy discontinuity across boundaries.

    Computes the RMS energy in a short window before and after each
    boundary, then reports the ratio.
    """
    ratios = []
    for b in boundaries:
        if b - half_win < 0 or b + half_win >= len(y):
            continue
        pre = y[b - half_win:b]
        post = y[b:b + half_win]
        rms_pre = np.sqrt(np.mean(pre ** 2))
        rms_post = np.sqrt(np.mean(post ** 2))
        if rms_pre > 0:
            ratio = abs(rms_post - rms_pre) / rms_pre
        else:
            ratio = float(rms_post > 0)
        ratios.append(ratio)

    ratios = np.array(ratios) if ratios else np.array([0.0])
    return {
        "mean": float(np.mean(ratios)),
        "median": float(np.median(ratios)),
        "max": float(np.max(ratios)),
        "std": float(np.std(ratios)),
    }


def measure_spectral_flux(y: np.ndarray, boundaries: list[int], fft_size: int = 256) -> dict:
    """Measure spectral flux at boundaries.

    Computes the magnitude spectrum in windows before and after each
    boundary, then measures the L2 norm of the spectral difference.
    """
    half = fft_size // 2
    fluxes = []

    for b in boundaries:
        if b - half < 0 or b + half >= len(y):
            continue
        pre = y[b - half:b]
        post = y[b:b + half]
        # Apply Hann window
        win = np.hanning(half)
        spec_pre = np.abs(np.fft.rfft(pre * win))
        spec_post = np.abs(np.fft.rfft(post * win))
        # Normalise
        norm_pre = np.linalg.norm(spec_pre)
        norm_post = np.linalg.norm(spec_post)
        if norm_pre > 0:
            spec_pre = spec_pre / norm_pre
        if norm_post > 0:
            spec_post = spec_post / norm_post
        flux = np.linalg.norm(spec_post - spec_pre)
        fluxes.append(flux)

    fluxes = np.array(fluxes) if fluxes else np.array([0.0])
    return {
        "mean": float(np.mean(fluxes)),
        "median": float(np.median(fluxes)),
        "max": float(np.max(fluxes)),
        "std": float(np.std(fluxes)),
    }


def measure_boundary_amplitude(y: np.ndarray, boundaries: list[int]) -> dict:
    """Measure absolute signal amplitude at each boundary.

    For zero-crossing boundaries, the amplitude should be near zero.
    For fixed-window boundaries, it can be anywhere.
    """
    amps = []
    for b in boundaries:
        if b <= 0 or b >= len(y):
            continue
        # Amplitude at the cut point (average of both sides)
        amp = (abs(float(y[b])) + abs(float(y[b - 1]))) / 2
        amps.append(amp)

    amps = np.array(amps) if amps else np.array([0.0])
    return {
        "mean": float(np.mean(amps)),
        "median": float(np.median(amps)),
        "max": float(np.max(amps)),
        "std": float(np.std(amps)),
        "p95": float(np.percentile(amps, 95)),
    }


def measure_hf_energy_at_boundary(y: np.ndarray, boundaries: list[int], sr: int,
                                   win_size: int = 128, cutoff_hz: float = 8000.0) -> dict:
    """Measure high-frequency energy in a short window centred on each boundary.

    High-frequency energy at boundaries indicates click artefacts.
    """
    half = win_size // 2
    hf_energies = []
    cutoff_bin = int(cutoff_hz / sr * win_size)

    for b in boundaries:
        if b - half < 0 or b + half >= len(y):
            continue
        segment = y[b - half:b + half]
        win = np.hanning(win_size)
        spec = np.abs(np.fft.rfft(segment * win))
        total_energy = np.sum(spec ** 2)
        hf_energy = np.sum(spec[cutoff_bin:] ** 2)
        if total_energy > 0:
            hf_ratio = hf_energy / total_energy
        else:
            hf_ratio = 0.0
        hf_energies.append(hf_ratio)

    hf_energies = np.array(hf_energies) if hf_energies else np.array([0.0])
    return {
        "mean": float(np.mean(hf_energies)),
        "median": float(np.median(hf_energies)),
        "max": float(np.max(hf_energies)),
        "std": float(np.std(hf_energies)),
    }


def run_comparison(audio_path: str, min_samples: int = 32,
                   window_size: int = 1024, target_sr: int = 0) -> dict:
    """Run the full boundary comparison."""
    import librosa

    # librosa handles m4a/mp3 via ffmpeg/audioread
    if target_sr > 0:
        y, sr = librosa.load(audio_path, sr=target_sr, mono=True)
    else:
        y, sr = librosa.load(audio_path, sr=None, mono=True)

    duration_sec = len(y) / sr

    # Get boundaries for both methods
    t0 = time.perf_counter()
    zc_bounds = get_zc_boundaries(y, min_samples)
    t_zc = time.perf_counter() - t0

    t0 = time.perf_counter()
    fw_bounds = get_fixed_boundaries(y, window_size)
    t_fw = time.perf_counter() - t0

    results = {
        "file": str(audio_path),
        "sample_rate": sr,
        "duration_sec": round(duration_sec, 3),
        "num_samples": len(y),
        "zc_min_samples": min_samples,
        "fw_window_size": window_size,
        "zc_num_boundaries": len(zc_bounds),
        "fw_num_boundaries": len(fw_bounds),
        "zc_split_time_ms": round(t_zc * 1000, 2),
        "fw_split_time_ms": round(t_fw * 1000, 2),
    }

    # Run all measurements
    for label, bounds in [("zc", zc_bounds), ("fw", fw_bounds)]:
        bamp = measure_boundary_amplitude(y, bounds)
        amp = measure_amplitude_discontinuity(y, bounds)
        energy = measure_energy_discontinuity(y, bounds)
        flux = measure_spectral_flux(y, bounds)
        hf = measure_hf_energy_at_boundary(y, bounds, sr)

        results[f"{label}_boundary_amp"] = bamp
        results[f"{label}_amp_disc"] = amp
        results[f"{label}_energy_disc"] = energy
        results[f"{label}_spectral_flux"] = flux
        results[f"{label}_hf_energy"] = hf

    return results


def print_comparison(results: dict) -> None:
    """Pretty-print comparison results."""
    print("\n" + "=" * 72)
    print("BOUNDARY ARTEFACT COMPARISON")
    print("=" * 72)
    print(f"  File:              {results['file']}")
    print(f"  Sample rate:       {results['sample_rate']} Hz")
    print(f"  Duration:          {results['duration_sec']} s")
    print(f"  ZC min-samples:    {results['zc_min_samples']}")
    print(f"  FW window size:    {results['fw_window_size']}")
    print(f"  ZC boundaries:     {results['zc_num_boundaries']}")
    print(f"  FW boundaries:     {results['fw_num_boundaries']}")
    print(f"  ZC split time:     {results['zc_split_time_ms']} ms")
    print(f"  FW split time:     {results['fw_split_time_ms']} ms")

    metrics = [
        ("Boundary Amplitude", "boundary_amp", "Absolute signal amplitude at cut point"),
        ("Amplitude Discontinuity", "amp_disc", "Sample-level jump at boundary"),
        ("Energy Discontinuity", "energy_disc", "RMS energy ratio across boundary"),
        ("Spectral Flux", "spectral_flux", "Normalised spectral difference"),
        ("HF Energy Ratio", "hf_energy", "High-freq energy proportion at boundary"),
    ]

    for title, key, desc in metrics:
        print(f"\n  {title} ({desc}):")
        zc = results[f"zc_{key}"]
        fw = results[f"fw_{key}"]
        print(f"    {'':20} {'Zero-Crossing':>14} {'Fixed-Window':>14} {'Ratio (FW/ZC)':>14}")
        print(f"    {'-'*62}")
        for stat in ["mean", "median", "max"]:
            zv = zc[stat]
            fv = fw[stat]
            ratio = fv / zv if zv > 0 else float("inf")
            print(f"    {stat:20} {zv:>14.6f} {fv:>14.6f} {ratio:>14.1f}x")

    print("\n" + "=" * 72)
    # Summary
    zc_amp_mean = results["zc_amp_disc"]["mean"]
    fw_amp_mean = results["fw_amp_disc"]["mean"]
    if zc_amp_mean > 0:
        ratio = fw_amp_mean / zc_amp_mean
        print(f"\n  SUMMARY: Fixed-window boundaries have {ratio:.1f}x higher")
        print(f"  mean amplitude discontinuity than zero-crossing boundaries.")
    print()


def main():
    parser = argparse.ArgumentParser(description="Compare grain boundary artefacts")
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument("--min-samples", type=int, default=32,
                        help="Min grain length for ZC method (default: 32)")
    parser.add_argument("--window-size", type=int, default=1024,
                        help="Window size for fixed-window method (default: 1024)")
    parser.add_argument("--target-sr", type=int, default=0,
                        help="Target sample rate (0 = native)")
    parser.add_argument("--sweep-windows", action="store_true",
                        help="Compare multiple fixed window sizes")
    args = parser.parse_args()

    if not Path(args.audio_file).exists():
        print(f"Error: File not found: {args.audio_file}")
        sys.exit(1)

    if args.sweep_windows:
        print(f"\nSweeping fixed window sizes vs ZC (min-samples={args.min_samples})")
        print(f"File: {args.audio_file}\n")
        print(f"{'Window':>8} {'FW bounds':>10} {'ZC bounds':>10} "
              f"{'FW amp mean':>12} {'ZC amp mean':>12} {'Ratio':>8}")
        print("-" * 68)
        for ws in [64, 128, 256, 512, 1024, 2048, 4096]:
            r = run_comparison(args.audio_file, min_samples=args.min_samples,
                               window_size=ws, target_sr=args.target_sr)
            fw_amp = r["fw_amp_disc"]["mean"]
            zc_amp = r["zc_amp_disc"]["mean"]
            ratio = fw_amp / zc_amp if zc_amp > 0 else float("inf")
            print(f"{ws:>8} {r['fw_num_boundaries']:>10} {r['zc_num_boundaries']:>10} "
                  f"{fw_amp:>12.6f} {zc_amp:>12.6f} {ratio:>8.1f}x")
    else:
        results = run_comparison(args.audio_file, min_samples=args.min_samples,
                                 window_size=args.window_size, target_sr=args.target_sr)
        print_comparison(results)


if __name__ == "__main__":
    main()
