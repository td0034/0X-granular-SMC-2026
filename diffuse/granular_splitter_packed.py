#!/usr/bin/env python3
"""
Granular synthesis splitter for ESP playback.

This script:
  • Loads an input audio file
  • Splits it into grains based on zero crossings
  • Merges short grains
  • Packs all grains into one PCM16 file (`grains.pcm`)
  • Writes binary manifest (`manifest.idx`) for ESP32 playback
  • Writes CSV manifest (`manifest.csv`) for debugging

Usage:
    python granular_splitter_packed.py input.wav --out my_grains --min-samples 32 --normalize --trim-silence
"""

import argparse
import math
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import librosa
import csv

# ------------------ Helpers ------------------

REFERENCE_DURATION = 0.00382225643
REFERENCE_MIDI = 60

def duration_to_midi(duration: float) -> int:
    """Convert duration in seconds to MIDI number."""
    if duration <= 0:
        return REFERENCE_MIDI
    midi_float = REFERENCE_MIDI + 12.0 * math.log2(REFERENCE_DURATION / duration)
    return int(round(midi_float))

def rising_zero_crossings(y: np.ndarray) -> np.ndarray:
    y0 = y[:-1]; y1 = y[1:]
    return np.where((y0 < 0) & (y1 >= 0))[0]

def slice_segments_covering_all(y: np.ndarray, zc: np.ndarray) -> List[Tuple[int, int]]:
    segs: List[Tuple[int, int]] = []
    n = len(y)
    if len(zc) == 0:
        return [(0, n)]
    if zc[0] > 0:
        segs.append((0, int(zc[0])))
    for i in range(len(zc) - 1):
        segs.append((int(zc[i]), int(zc[i + 1])))
    if zc[-1] < n:
        segs.append((int(zc[-1]), n))
    return segs

def merge_short_segments(segs: List[Tuple[int, int]], min_len: int) -> List[Tuple[int, int]]:
    if min_len <= 1 or not segs:
        return segs[:]
    merged: List[Tuple[int, int]] = []
    cur_s, cur_e = segs[0]
    for s, e in segs[1:]:
        if (cur_e - cur_s) >= min_len:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
        else:
            cur_e = e
    if cur_e > cur_s:
        merged.append((cur_s, cur_e))
    out: List[Tuple[int, int]] = []
    acc_s, acc_e = merged[0]
    for (s, e) in merged[1:]:
        if (acc_e - acc_s) < min_len:
            acc_e = e
        else:
            out.append((acc_s, acc_e))
            acc_s, acc_e = s, e
    out.append((acc_s, acc_e))
    return out

def split_to_grains_cover_all(y: np.ndarray, sr: int, min_samples: int):
    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    segs = merge_short_segments(segs, min_samples)
    grains = [(y[s:e].copy(), s, e) for (s, e) in segs if e > s]
    return grains

# ------------------ Writer ------------------

def write_grains_packed(grains, sr: int, out_dir: Path):
    """Write all grains into a single PCM file + binary and CSV manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)

    pcm_path = out_dir / "grains.pcm"
    idx_path = out_dir / "manifest.idx"
    csv_path = out_dir / "manifest.csv"

    offset_samples = 0

    with open(pcm_path, "wb") as f_pcm, \
         open(idx_path, "wb") as f_idx, \
         open(csv_path, "w", newline="") as f_csv:

        csv_writer = csv.writer(f_csv)
        csv_writer.writerow(["grain_index", "start_sample", "num_samples",
                             "midi_num", "duration_sec"])

        for idx, (buf, s, e) in enumerate(grains):
            # Convert to int16 PCM
            buf16 = np.clip(buf * 32767.0, -32768, 32767).astype(np.int16)
            f_pcm.write(buf16.tobytes())

            length_samples = len(buf16)
            duration = length_samples / sr
            midi_num = duration_to_midi(duration)

            # binary manifest entry (12 bytes)
            entry = struct.pack("<IIHH", offset_samples, length_samples, midi_num, 0)
            f_idx.write(entry)

            # csv row
            csv_writer.writerow([idx, offset_samples, length_samples, midi_num, duration])

            offset_samples += length_samples

    print(f"Wrote {len(grains)} grains → {pcm_path}, {idx_path}, {csv_path}")

# ------------------ Main ------------------

def main():
    ap = argparse.ArgumentParser(description="Split audio into grains and pack for ESP playback.")
    ap.add_argument("input", type=str, help="Input audio file (wav, m4a, etc.)")
    ap.add_argument("--out", type=str, default=None, help="Output folder (default: <stem>_grains)")
    ap.add_argument("--target-sr", type=int, default=48000, help="Resample rate (0=keep native)")
    ap.add_argument("--min-samples", type=int, default=32, help="Minimum grain length (samples)")
    ap.add_argument("--normalize", action="store_true", help="Normalize to peak 1.0")
    ap.add_argument("--trim-silence", action="store_true", help="Trim leading/trailing silence")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    out_dir = Path(args.out) if args.out else in_path.with_name(in_path.stem + "_grains")
    target_sr = None if args.target_sr == 0 else args.target_sr

    # Load audio
    y, sr = librosa.load(in_path.as_posix(), sr=target_sr, mono=True)
    if args.trim_silence:
        y, _ = librosa.effects.trim(y, top_db=40)
    if args.normalize and np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    # Split
    grains = split_to_grains_cover_all(y, sr, min_samples=max(1, args.min_samples))

    # Write packed format
    write_grains_packed(grains, sr, out_dir)


if __name__ == "__main__":
    main()
