#!/usr/bin/env python3
"""Null test: verify lossless reconstruction from zero-crossing grains.

Splits an audio file at rising zero-crossings, concatenates the grains
in order, and compares against the original signal. Reports SNR, RMSE,
and maximum absolute error.

Usage:
    python null_test.py path/to/audio.wav [--min-samples 32] [--target-sr 48000]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Add parent's parent to path so we can import the splitter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "diffuse"))

from importlib import import_module

# Import the core splitting functions from 01_granular_synthesis.py
_mod_name = "01_granular_synthesis"
_mod_path = Path(__file__).resolve().parent.parent.parent / "diffuse" / f"{_mod_name}.py"

# Manual import since module name starts with a digit
import importlib.util
_spec = importlib.util.spec_from_file_location(_mod_name, _mod_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

rising_zero_crossings = _mod.rising_zero_crossings
slice_segments_covering_all = _mod.slice_segments_covering_all
merge_short_segments = _mod.merge_short_segments


def split_to_grains(y: np.ndarray, min_samples: int) -> list[tuple[np.ndarray, int, int]]:
    """Split signal into grains at rising zero-crossings."""
    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    segs = merge_short_segments(segs, min_samples)
    return [(y[s:e].copy(), s, e) for (s, e) in segs if e > s]


def reconstruct(grains: list[tuple[np.ndarray, int, int]]) -> np.ndarray:
    """Concatenate grains in order to reconstruct the signal."""
    return np.concatenate([g[0] for g in grains])


def compute_snr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute signal-to-noise ratio in dB."""
    noise = original - reconstructed
    signal_power = np.mean(original ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power == 0:
        return float("inf")
    return 10 * np.log10(signal_power / noise_power)


def run_null_test(audio_path: str, min_samples: int = 32, target_sr: int = 0) -> dict:
    """Run the null test on an audio file.

    Args:
        audio_path: Path to the audio file.
        min_samples: Minimum grain length in samples.
        target_sr: Target sample rate (0 = use native).

    Returns:
        Dictionary with test results.
    """
    import librosa

    # Load audio (librosa handles m4a/mp3 via ffmpeg)
    if target_sr > 0:
        y, sr = librosa.load(audio_path, sr=target_sr, mono=True)
    else:
        y, sr = librosa.load(audio_path, sr=None, mono=True)

    duration_sec = len(y) / sr

    # Time the splitting
    t0 = time.perf_counter()
    grains = split_to_grains(y, min_samples)
    t_split = time.perf_counter() - t0

    # Reconstruct
    t0 = time.perf_counter()
    reconstructed = reconstruct(grains)
    t_reconstruct = time.perf_counter() - t0

    # Verify lengths match
    len_match = len(y) == len(reconstructed)

    if not len_match:
        print(f"ERROR: Length mismatch: original={len(y)}, reconstructed={len(reconstructed)}")
        # Pad shorter to compare
        max_len = max(len(y), len(reconstructed))
        y_padded = np.zeros(max_len, dtype=y.dtype)
        r_padded = np.zeros(max_len, dtype=y.dtype)
        y_padded[:len(y)] = y
        r_padded[:len(reconstructed)] = reconstructed
        y = y_padded
        reconstructed = r_padded

    # Compute metrics
    diff = y - reconstructed
    snr = compute_snr(y, reconstructed)
    rmse = np.sqrt(np.mean(diff ** 2))
    max_error = np.max(np.abs(diff))
    is_perfect = np.array_equal(y, reconstructed)

    # Grain statistics
    grain_lengths = [len(g[0]) for g in grains]
    durations_ms = [l / sr * 1000 for l in grain_lengths]

    results = {
        "file": str(audio_path),
        "sample_rate": sr,
        "duration_sec": round(duration_sec, 3),
        "num_samples": len(y),
        "min_samples_param": min_samples,
        "num_grains": len(grains),
        "length_match": len_match,
        "is_perfect": is_perfect,
        "snr_db": round(snr, 1) if not np.isinf(snr) else "inf",
        "rmse": f"{rmse:.2e}",
        "max_error": f"{max_error:.2e}",
        "split_time_sec": round(t_split, 4),
        "reconstruct_time_sec": round(t_reconstruct, 4),
        "grain_duration_min_ms": round(min(durations_ms), 3),
        "grain_duration_max_ms": round(max(durations_ms), 3),
        "grain_duration_mean_ms": round(np.mean(durations_ms), 3),
        "grain_duration_median_ms": round(np.median(durations_ms), 3),
    }

    return results


def print_results(results: dict) -> None:
    """Pretty-print test results."""
    print("\n" + "=" * 60)
    print("NULL TEST RESULTS")
    print("=" * 60)
    print(f"  File:           {results['file']}")
    print(f"  Sample rate:    {results['sample_rate']} Hz")
    print(f"  Duration:       {results['duration_sec']} s")
    print(f"  Samples:        {results['num_samples']}")
    print(f"  Min samples:    {results['min_samples_param']}")
    print(f"  Num grains:     {results['num_grains']}")
    print(f"  Length match:   {results['length_match']}")
    print(f"  Perfect recon:  {results['is_perfect']}")
    print(f"  SNR:            {results['snr_db']} dB")
    print(f"  RMSE:           {results['rmse']}")
    print(f"  Max error:      {results['max_error']}")
    print(f"  Split time:     {results['split_time_sec']} s")
    print(f"  Recon time:     {results['reconstruct_time_sec']} s")
    print(f"  Grain dur min:  {results['grain_duration_min_ms']} ms")
    print(f"  Grain dur max:  {results['grain_duration_max_ms']} ms")
    print(f"  Grain dur mean: {results['grain_duration_mean_ms']} ms")
    print(f"  Grain dur med:  {results['grain_duration_median_ms']} ms")
    print("=" * 60)

    if results["is_perfect"]:
        print("\n  PASS: Perfect reconstruction confirmed.")
    else:
        print(f"\n  NOTE: Reconstruction not bit-identical (SNR = {results['snr_db']} dB)")
    print()


def main():
    parser = argparse.ArgumentParser(description="Null test for zero-crossing grain reconstruction")
    parser.add_argument("audio_file", help="Path to audio file")
    parser.add_argument("--min-samples", type=int, default=32, help="Minimum grain length in samples (default: 32)")
    parser.add_argument("--target-sr", type=int, default=0, help="Target sample rate (0 = native)")
    parser.add_argument("--sweep-min-samples", action="store_true",
                        help="Run test with multiple min-samples values")
    args = parser.parse_args()

    if not Path(args.audio_file).exists():
        print(f"Error: File not found: {args.audio_file}")
        sys.exit(1)

    if args.sweep_min_samples:
        print(f"\nSweeping min-samples for: {args.audio_file}\n")
        print(f"{'min_samples':>12} {'grains':>8} {'perfect':>8} {'SNR (dB)':>10} {'split_ms':>10}")
        print("-" * 56)
        for ms in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
            r = run_null_test(args.audio_file, min_samples=ms, target_sr=args.target_sr)
            print(f"{ms:>12} {r['num_grains']:>8} {str(r['is_perfect']):>8} "
                  f"{str(r['snr_db']):>10} {r['split_time_sec']*1000:>10.1f}")
    else:
        results = run_null_test(args.audio_file, min_samples=args.min_samples, target_sr=args.target_sr)
        print_results(results)


if __name__ == "__main__":
    main()
