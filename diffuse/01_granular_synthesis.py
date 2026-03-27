"""
Granular synthesis utility.

This script takes an input audio file, splits it into "grains" based on
zero‐crossing points, writes each grain to a separate file, and can then
play back those grains in a continuous stream. An optional diffusion
parameter controls how often the player jumps ahead and overlays
additional grains at random positions for a more diffuse texture.

In the original implementation grains were always played back in the
order they were extracted from the source file. This version adds an
optional `--grain-order` command line flag that allows sorting the grains
by their sample length before playback. Use `--grain-order desc` to
play longest grains first, `--grain-order asc` to play shortest first,
or leave it unset (the default `original`) to preserve the original
order.

Example usage:

    python granular_synthesis.py input.m4a --grain-order desc --diffusion 0.5

This will split `input.m4a` into grains, then play them back from
longest to shortest while mixing in overlays according to the specified
diffusion level.
"""

import argparse
import sys
import time
import math
import random
import re
from pathlib import Path
from collections import deque

import numpy as np
import soundfile as sf
import librosa

# ------------------------- Splitter (merge short segments; include head/tail) -------------------------

def rising_zero_crossings(y: np.ndarray) -> np.ndarray:
    """Return indices of rising zero crossings in the signal ``y``.

    A rising zero crossing occurs when the signal goes from a negative
    value to a non‐negative value. These positions are used to define
    the boundaries between grains. The returned indices point to the
    sample immediately *before* the crossing.

    Args:
        y: One‐dimensional array of audio samples.

    Returns:
        A NumPy array of indices where rising zero crossings occur.
    """
    y0 = y[:-1]; y1 = y[1:]
    return np.where((y0 < 0) & (y1 >= 0))[0]


def slice_segments_covering_all(y: np.ndarray, zc: np.ndarray) -> list[tuple[int, int]]:
    """Convert zero crossing indices into segments that cover the entire signal.

    The returned segments form a partition of ``y`` from 0 to ``len(y)``.
    If the first zero crossing is not at the beginning of the signal,
    the first segment starts at 0. Similarly, if the last zero crossing
    is not at the very end, a final segment is appended.

    Args:
        y: The full audio signal.
        zc: Sorted array of rising zero crossing indices.

    Returns:
        A list of (start, end) indices for each segment.
    """
    segs: list[tuple[int, int]] = []
    n = len(y)
    if len(zc) == 0:
        return [(0, n)]
    # Head segment before the first zero crossing
    if zc[0] > 0:
        segs.append((0, int(zc[0])))
    # Segments between consecutive zero crossings
    for i in range(len(zc) - 1):
        segs.append((int(zc[i]), int(zc[i + 1])))
    # Tail segment after the last zero crossing
    if zc[-1] < n:
        segs.append((int(zc[-1]), n))
    return segs


def merge_short_segments(segs: list[tuple[int, int]], min_len: int) -> list[tuple[int, int]]:
    """Merge adjacent segments so that each output segment is at least ``min_len`` samples long.

    Args:
        segs: A list of (start, end) tuples defining contiguous segments.
        min_len: The minimum allowed length for a segment.

    Returns:
        A new list of segments where adjacent short segments have been
        merged until the length criterion is satisfied.
    """
    if min_len <= 1 or not segs:
        return segs[:]
    merged: list[tuple[int, int]] = []
    cur_s, cur_e = segs[0]
    # First pass: merge across consecutive segments that individually
    # satisfy the minimum length. If a segment is long enough, emit
    # the current accumulator and start accumulating anew.
    for s, e in segs[1:]:
        if (cur_e - cur_s) >= min_len:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
        else:
            cur_e = e
    # Flush any remaining accumulator
    if cur_e > cur_s:
        merged.append((cur_s, cur_e))
    # Second pass: ensure that segments in ``merged`` are long enough by
    # merging across boundaries.
    out: list[tuple[int, int]] = []
    acc_s, acc_e = merged[0]
    for (s, e) in merged[1:]:
        if (acc_e - acc_s) < min_len:
            acc_e = e
        else:
            out.append((acc_s, acc_e))
            acc_s, acc_e = s, e
    out.append((acc_s, acc_e))
    return out


def split_to_grains_cover_all(y: np.ndarray, sr: int, min_samples: int) -> list[tuple[np.ndarray, int, int]]:
    """Split a signal into grains that cover the entire signal.

    The signal is first partitioned at rising zero crossing points.
    Adjacent segments shorter than ``min_samples`` samples are merged.
    Each grain in the output is a tuple containing the grain's samples
    and its start and end indices in the original signal.

    Args:
        y: One‐dimensional array of audio samples.
        sr: Sample rate (unused but kept for compatibility).
        min_samples: Minimum allowed grain length. Shorter grains are
            merged with their neighbours.

    Returns:
        A list of (grain_samples, start_index, end_index) triples.
    """
    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    segs = merge_short_segments(segs, min_samples)
    grains = [(y[s:e].copy(), s, e) for (s, e) in segs if e > s]
    return grains


def write_grains(grains, sr: int, out_dir: Path):
    """Write grains to disk as WAV files and record a manifest.

    Grains are named ``<num_samples>_grain-<index>.wav`` where
    ``<num_samples>`` is zero-padded to 8 digits and ``<index>`` is
    zero-padded to 6 digits. A CSV manifest listing metadata for each
    grain is also written.

    Args:
        grains: A list of (samples, start, end) tuples.
        sr: Sample rate for writing the WAV files.
        out_dir: Directory to write files into.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for idx, (buf, s, e) in enumerate(grains):
        fname = f"{len(buf):08d}_grain-{idx:06d}.wav"
        sf.write((out_dir / fname).as_posix(), buf, sr, subtype="PCM_16")
        manifest.append({
            "grain_index": idx,
            "start_sample": s,
            "end_sample": e,
            "num_samples": len(buf),
            "start_time_sec": s / sr,
            "end_time_sec": e / sr,
            "filename": fname,
        })
    # Write manifest CSV
    import csv
    fieldnames = list(manifest[0].keys()) if manifest else [
        "grain_index",
        "start_sample",
        "end_sample",
        "num_samples",
        "start_time_sec",
        "end_time_sec",
        "filename",
    ]
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in manifest:
            w.writerow(row)


def split_if_needed(
    input_path: Path,
    grains_dir: Path | None,
    target_sr: int | None,
    min_samples: int,
    normalize: bool,
    trim_silence: bool,
) -> tuple[Path, int]:
    """Split the input file into grains if not already done.

    If ``grains_dir`` contains existing WAV files, assume the grains
    have already been split and return that directory and its sample
    rate. Otherwise, load the input file, optionally resample,
    normalize, trim silence, split into grains, and write them to
    ``grains_dir``.

    Args:
        input_path: Path to the input audio file.
        grains_dir: Directory to store grains (default: ``<stem>_grains``).
        target_sr: Resample rate; pass ``None`` to keep the native rate.
        min_samples: Minimum grain length after merging.
        normalize: If True, normalize the audio to peak unity.
        trim_silence: If True, trim leading and trailing silence above
            40 dB below the peak before splitting.

    Returns:
        A tuple ``(grains_dir, sr)`` where ``sr`` is the sample rate of
        the grains.
    """
    if grains_dir is None:
        grains_dir = input_path.with_name(input_path.stem + "_grains")
    grains_dir = Path(grains_dir)
    existing = list(sorted(grains_dir.glob("*.wav")))
    if existing:
        # Assume all grains have the same sample rate; read the first
        data, sr = sf.read(existing[0].as_posix(), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        return grains_dir, sr
    # No existing grains: load input and split
    y, sr = librosa.load(input_path.as_posix(), sr=target_sr, mono=True)
    if trim_silence:
        y, _ = librosa.effects.trim(y, top_db=40)
    if normalize and np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    grains = split_to_grains_cover_all(y, sr, min_samples=max(1, min_samples))
    write_grains(grains, sr, grains_dir)
    return grains_dir, sr


# ------------------------- Player -------------------------

IDX_PAT = re.compile(r"grain-(\d+)")


def extract_index(name: str) -> int:
    """Extract the numeric grain index from a filename.

    Filenames are expected to contain ``grain-<index>``. If the pattern
    is not found, -1 is returned.
    """
    m = IDX_PAT.search(name)
    return int(m.group(1)) if m else -1


def load_grains_original_order(folder: Path, expect_sr: int) -> list[np.ndarray]:
    """Load all WAV grains in ``folder`` sorted by their index field.

    Only grains matching ``expect_sr`` are loaded. Stereo grains are
    converted to mono by averaging channels.
    """
    files = list(folder.glob("*.wav"))
    if not files:
        raise RuntimeError("No grains found.")
    files_with_idx = []
    for p in files:
        idx = extract_index(p.name)
        files_with_idx.append((idx, p))
    files_with_idx.sort(key=lambda t: t[0])
    out: list[np.ndarray] = []
    for idx, p in files_with_idx:
        data, sr = sf.read(p.as_posix(), dtype="float32", always_2d=False)
        if sr != expect_sr:
            continue
        if data.ndim == 2:
            data = data.mean(axis=1)
        out.append(data.astype(np.float32, copy=False))
    if not out:
        raise RuntimeError("No same-samplerate grains loaded.")
    return out


class SeqCursor:
    """Iterates sequentially through grains, with optional random jumps.

    The cursor tracks a list of grains and a current position within
    that list. Each call to ``render`` fills a buffer with samples
    from the current grain and moves to the next grain as necessary.
    If diffusion is enabled, occasional random forward jumps introduce
    variety.
    """

    def __init__(self, grains: list[np.ndarray]):
        self.grains = grains
        self.i = 0
        self.pos = 0
        self.G = len(grains)

    def maybe_jump(self, diffusion: float):
        """With probability proportional to ``diffusion``, jump ahead.

        Jump distance is drawn from an exponential distribution capped
        at 10 % of the corpus length. A higher diffusion results in
        larger expected jumps.
        """
        if diffusion <= 0:
            return
        if random.random() < diffusion:
            max_jump = max(1, int(0.1 * self.G))
            step = 1 + int(np.random.exponential(scale=1 + diffusion * 10))
            step = min(step, max_jump)
            self.i = (self.i + step) % self.G
            self.pos = 0

    def render(self, out: np.ndarray, diffusion_for_jumps: float):
        """Fill ``out`` with sequential samples from the grains.

        Args:
            out: Preallocated output buffer (mono) to fill.
            diffusion_for_jumps: Diffusion parameter controlling jump
                frequency.
        """
        n = len(out)
        w = 0
        while w < n:
            g = self.grains[self.i]
            remain = len(g) - self.pos
            need = n - w
            take = remain if remain < need else need
            out[w : w + take] = g[self.pos : self.pos + take]
            w += take
            self.pos += take
            if self.pos >= len(g):
                self.i = (self.i + 1) % self.G
                self.pos = 0
                # consider a jump at grain boundaries
                self.maybe_jump(diffusion_for_jumps)


def db_to_amp(db: float) -> float:
    return 10.0 ** (db / 20.0)


def run_player(
    folder: Path,
    sr: int,
    diffusion: float = 0.0,
    base_rate: float = 80.0,
    voices: int = 64,
    master_gain: float = 0.8,
    limiter_drive: float = 1.0,
    pan_spread: float = 1.0,
    grain_gain_db: tuple[float, float] = (-6.0, 0.0),
    device: str | None = None,
    duration: float = 0.0,
    seed: int | None = None,
    diff_mode: str = "blend",
    overlay_neighborhood: int = 0,
    grain_order: str = "original",
) -> None:
    """Play back grains from ``folder`` according to the specified order.

    This function loads all grains from ``folder``, optionally sorts
    them by length, and then plays them in a loop with optional
    diffusion and overlays.

    Args:
        folder: Directory containing pre‐extracted grain WAV files.
        sr: Playback sample rate; must match the grains' sample rate.
        diffusion: Controls the rate at which random jumps and overlays
            are introduced. 0.0 reconstructs the original sequence; 1.0
            creates a fully diffuse texture.
        base_rate: Baseline overlay density; scales up with diffusion.
        voices: Maximum simultaneous overlay voices.
        master_gain: Linear gain applied after mixing.
        limiter_drive: Additional drive into a soft clipper.
        pan_spread: Maximum stereo spread for overlays (0–1).
        grain_gain_db: Tuple of (lo, hi) dB range for random overlay
            gains.
        device: Name of the sounddevice output device.
        duration: Duration in seconds; 0 for infinite play.
        seed: Random seed for reproducibility.
        diff_mode: Either "blend" or "additive"; determines how
            overlays are mixed with the sequential backbone.
        overlay_neighborhood: If >0, overlays pick grains near the
            current sequential index.
        grain_order: Order in which to play grains. One of
            "original" (default), "desc" (longest to shortest),
            or "asc" (shortest to longest).
    """
    import sounddevice as sd  # imported here to avoid dependency during splitting

    # Initialize random state
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    grains = load_grains_original_order(folder, expect_sr=sr)
    # Sort grains by length if requested
    if grain_order not in ("original", "desc", "asc"):
        raise ValueError(f"Invalid grain_order: {grain_order}")
    if grain_order == "desc":
        grains = sorted(grains, key=lambda g: len(g), reverse=True)
    elif grain_order == "asc":
        grains = sorted(grains, key=lambda g: len(g))

    cursor = SeqCursor(grains)

    gg_lo, gg_hi = grain_gain_db

    def rand_gain() -> float:
        db = random.uniform(gg_lo, gg_hi)
        return db_to_amp(db)

    def rand_pan(diff: float) -> float:
        spread = pan_spread * diff
        if spread <= 0:
            return 0.5
        center = 0.5
        width = 0.5 * spread
        return float(np.clip(random.uniform(center - width, center + width), 0.0, 1.0))

    class Overlay:
        __slots__ = ("buf", "pos", "l", "r", "g")

        def __init__(self, buf: np.ndarray, diff: float):
            self.buf = buf
            self.pos = 0
            pan = rand_pan(diff)
            angle = pan * (math.pi / 2.0)
            self.l = math.cos(angle)
            self.r = math.sin(angle)
            self.g = rand_gain()

        def render(self, L: np.ndarray, R: np.ndarray, frames: int):
            n = min(frames, len(self.buf) - self.pos)
            if n <= 0:
                return
            sl = self.buf[self.pos : self.pos + n]
            L[:n] += sl * self.l * self.g
            R[:n] += sl * self.r * self.g
            self.pos += n

        @property
        def done(self) -> bool:
            return self.pos >= len(self.buf)

    overlays: deque[Overlay] = deque()

    # Increase overlay rate aggressively with diffusion
    overlay_rate = base_rate * (0.25 + 1.75 * max(0.0, min(1.0, diffusion)))

    # Backbone vs overlay mix (blend mode)
    def backbone_mix_from_diff(d: float) -> float:
        return (1.0 - d) ** 1.0

    block = 1024

    def callback(outdata, frames, time_info, status):
        if status:
            pass
        L = np.zeros(frames, dtype=np.float32)
        R = np.zeros(frames, dtype=np.float32)

        # Backbone (sequential) with optional jump behavior
        mono = np.zeros(frames, dtype=np.float32)
        cursor.render(mono, diffusion_for_jumps=diffusion)

        # Overlays: determine number of overlays to spawn this block
        expected = overlay_rate * frames / sr
        k = np.random.poisson(expected)
        k = min(k, max(0, voices - len(overlays)))
        if k > 0:
            seq_i = cursor.i
            G = len(grains)
            for _ in range(k):
                if overlay_neighborhood > 0:
                    delta = random.randint(-overlay_neighborhood, overlay_neighborhood)
                    idx = (seq_i + delta) % G
                    g = grains[idx]
                else:
                    g = random.choice(grains)
                overlays.append(Overlay(g, diffusion))

        # Mix overlays
        i = 0
        while i < len(overlays):
            o = overlays[i]
            o.render(L, R, frames)
            if o.done:
                overlays.remove(o)
            else:
                i += 1

        # Mix backbone vs overlays depending on mode
        if diff_mode == "blend":
            bmix = backbone_mix_from_diff(diffusion)
            omix = 1.0 - bmix
            L = L * omix + mono * bmix
            R = R * omix + mono * bmix
        else:  # additive
            L = L + mono
            R = R + mono

        out = np.stack((L, R), axis=1) * master_gain
        out[:] = np.tanh(out * limiter_drive)
        outdata[:] = out

    stream = sd.OutputStream(
        samplerate=sr,
        blocksize=block,
        channels=2,
        dtype="float32",
        callback=callback,
        device=device,
    )
    start = time.time()
    try:
        with stream:
            if duration > 0:
                end = start + duration
                while time.time() < end:
                    time.sleep(0.05)
            else:
                while True:
                    time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nStopping.")


# ------------------------- CLI -------------------------


def parse_range(s: str, name: str) -> tuple[float, float]:
    """Parse a ``lo,hi`` string into a float tuple for gain ranges."""
    try:
        a, b = s.split(",")
        lo, hi = float(a), float(b)
        if hi < lo:
            lo, hi = hi, lo
        return lo, hi
    except Exception:
        raise ValueError(f"Bad range for {name}: '{s}' (expected 'lo,hi')")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="All-in-one: split & play with strong diffusion and blend mode.",
    )
    ap.add_argument("input", type=str, help="Input audio file (m4a, wav, etc.)")
    ap.add_argument(
        "--out", type=str, default=None, help="Grains folder (default: <stem>_grains)"
    )
    ap.add_argument(
        "--target-sr",
        type=int,
        default=48000,
        help="Resample for splitting (0=keep native)",
    )
    ap.add_argument(
        "--min-samples",
        type=int,
        default=32,
        help="Minimum grain length when splitting (merged, not dropped)",
    )
    ap.add_argument(
        "--normalize",
        action="store_true",
        help="Peak-normalize before splitting",
    )
    ap.add_argument(
        "--trim-silence",
        action="store_true",
        help="Trim leading/trailing silence before splitting",
    )
    # Playback options
    ap.add_argument(
        "--sr",
        type=int,
        default=48000,
        help="Playback sample rate (must match grains)",
    )
    ap.add_argument(
        "--diffusion",
        type=float,
        default=0.0,
        help="0=reconstruct, 1=fully diffuse",
    )
    ap.add_argument(
        "--diff-mode",
        type=str,
        default="blend",
        choices=["blend", "additive"],
        help="Blend crossfades backbone out as diffusion rises",
    )
    ap.add_argument(
        "--base-rate",
        type=float,
        default=120.0,
        help="Overlay density baseline (scales up with diffusion)",
    )
    ap.add_argument(
        "--voices",
        type=int,
        default=128,
        help="Max simultaneous overlays",
    )
    ap.add_argument(
        "--gain",
        type=float,
        default=0.8,
        help="Master gain",
    )
    ap.add_argument(
        "--limiter-drive",
        type=float,
        default=1.0,
        help="Drive into soft clip",
    )
    ap.add_argument(
        "--pan-spread",
        type=float,
        default=1.0,
        help="Max pan spread for overlays",
    )
    ap.add_argument(
        "--grain-gain-db",
        type=str,
        default="-9,0",
        help="Overlay per-grain gain dB range (not scaled)",
    )
    ap.add_argument(
        "--overlay-neighborhood",
        type=int,
        default=0,
        help="If >0, overlays bias near current seq index (in grains)",
    )
    ap.add_argument(
        "--device",
        type=str,
        default=None,
        help="sounddevice output device",
    )
    ap.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Play seconds (0=infinite)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )
    ap.add_argument(
        "--grain-order",
        type=str,
        default="original",
        choices=["original", "desc", "asc"],
        help=(
            "Order to play grains: 'original' (as extracted), "
            "'desc' (longest to shortest), or 'asc' (shortest to longest)"
        ),
    )

    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input not found: {in_path}", file=sys.stderr)
        sys.exit(1)
    target_sr = None if args.target_sr == 0 else args.target_sr

    grains_dir, split_sr = split_if_needed(
        input_path=in_path,
        grains_dir=Path(args.out) if args.out else None,
        target_sr=target_sr,
        min_samples=max(1, args.min_samples),
        normalize=args.normalize,
        trim_silence=args.trim_silence,
    )

    run_player(
        folder=grains_dir,
        sr=args.sr,
        diffusion=args.diffusion,
        base_rate=args.base_rate,
        voices=args.voices,
        master_gain=args.gain,
        limiter_drive=args.limiter_drive,
        pan_spread=args.pan_spread,
        grain_gain_db=parse_range(args.grain_gain_db, "--grain-gain-db"),
        device=args.device,
        duration=args.duration,
        seed=args.seed,
        diff_mode=args.diff_mode,
        overlay_neighborhood=args.overlay_neighborhood,
        grain_order=args.grain_order,
    )


if __name__ == "__main__":
    main()