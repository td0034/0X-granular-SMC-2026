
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
    y0 = y[:-1]; y1 = y[1:]
    return np.where((y0 < 0) & (y1 >= 0))[0]

def slice_segments_covering_all(y: np.ndarray, zc: np.ndarray) -> list[tuple[int,int]]:
    segs = []
    n = len(y)
    if len(zc) == 0:
        return [(0, n)]
    if zc[0] > 0:
        segs.append((0, int(zc[0])))
    for i in range(len(zc)-1):
        segs.append((int(zc[i]), int(zc[i+1])))
    if zc[-1] < n:
        segs.append((int(zc[-1]), n))
    return segs

def merge_short_segments(segs: list[tuple[int,int]], min_len: int) -> list[tuple[int,int]]:
    if min_len <= 1 or not segs:
        return segs[:]
    merged = []
    cur_s, cur_e = segs[0]
    for s,e in segs[1:]:
        if (cur_e - cur_s) >= min_len:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
        else:
            cur_e = e
    if cur_e > cur_s:
        merged.append((cur_s, cur_e))
    out = []
    acc_s, acc_e = merged[0]
    for (s,e) in merged[1:]:
        if (acc_e - acc_s) < min_len:
            acc_e = e
        else:
            out.append((acc_s, acc_e))
            acc_s, acc_e = s, e
    out.append((acc_s, acc_e))
    return out

def split_to_grains_cover_all(y: np.ndarray, sr: int, min_samples: int) -> list[tuple[np.ndarray,int,int]]:
    zc = rising_zero_crossings(y)
    segs = slice_segments_covering_all(y, zc)
    segs = merge_short_segments(segs, min_samples)
    grains = [(y[s:e].copy(), s, e) for (s,e) in segs if e > s]
    return grains

def write_grains(grains, sr: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for idx, (buf, s, e) in enumerate(grains):
        fname = f"{len(buf):08d}_grain-{idx:06d}.wav"  # index inside the name
        sf.write((out_dir / fname).as_posix(), buf, sr, subtype="PCM_16")
        manifest.append({
            "grain_index": idx, "start_sample": s, "end_sample": e,
            "num_samples": len(buf), "start_time_sec": s/sr, "end_time_sec": e/sr,
            "filename": fname
        })
    import csv
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()) if manifest else
                           ["grain_index","start_sample","end_sample","num_samples","start_time_sec","end_time_sec","filename"])
        w.writeheader()
        for row in manifest: w.writerow(row)

def split_if_needed(input_path: Path, grains_dir: Path | None,
                    target_sr: int | None, min_samples: int,
                    normalize: bool, trim_silence: bool) -> tuple[Path, int]:
    if grains_dir is None:
        grains_dir = input_path.with_name(input_path.stem + "_grains")
    grains_dir = Path(grains_dir)
    existing = list(sorted(grains_dir.glob("*.wav")))
    if existing:
        data, sr = sf.read(existing[0].as_posix(), dtype="float32", always_2d=False)
        if data.ndim == 2: data = data.mean(axis=1)
        return grains_dir, sr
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
    m = IDX_PAT.search(name)
    return int(m.group(1)) if m else -1

def load_grains_original_order(folder: Path, expect_sr: int) -> list[np.ndarray]:
    files = list(folder.glob("*.wav"))
    if not files:
        raise RuntimeError("No grains found.")
    files_with_idx = []
    for p in files:
        idx = extract_index(p.name)
        files_with_idx.append((idx, p))
    files_with_idx.sort(key=lambda t: t[0])
    out = []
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
    def __init__(self, grains: list[np.ndarray]):
        self.grains = grains
        self.i = 0
        self.pos = 0
        self.G = len(grains)
    def maybe_jump(self, diffusion: float):
        if diffusion <= 0: return
        # With probability 'diffusion', jump forward by an exponential step
        if random.random() < diffusion:
            # Expected step increases with diffusion; cap at 10% of corpus
            max_jump = max(1, int(0.1 * self.G))
            step = 1 + int(np.random.exponential(scale=1 + diffusion * 10))
            step = min(step, max_jump)
            self.i = (self.i + step) % self.G
            self.pos = 0
    def render(self, out: np.ndarray, diffusion_for_jumps: float):
        n = len(out)
        w = 0
        while w < n:
            g = self.grains[self.i]
            remain = len(g) - self.pos
            need = n - w
            take = remain if remain < need else need
            out[w:w+take] = g[self.pos:self.pos+take]
            w += take
            self.pos += take
            if self.pos >= len(g):
                self.i = (self.i + 1) % self.G
                self.pos = 0
                # consider a jump at grain boundaries
                self.maybe_jump(diffusion_for_jumps)

def db_to_amp(db): return 10.0**(db/20.0)

def run_player(folder: Path, sr: int,
               diffusion: float = 0.0,
               base_rate: float = 80.0,
               voices: int = 64,
               master_gain: float = 0.8,
               limiter_drive: float = 1.0,
               pan_spread: float = 1.0,
               grain_gain_db: tuple[float,float] = (-6.0, 0.0),
               device: str | None = None,
               duration: float = 0.0,
               seed: int | None = None,
               diff_mode: str = "blend",
               overlay_neighborhood: int = 0):
    """
    diff_mode:
      - 'blend'    : crossfade backbone vs overlays (backbone fades out as diffusion->1)
      - 'additive' : keep backbone at full level, only add overlays (old behavior)

    overlay_neighborhood: if >0, overlays pick indices within +/- neighborhood of the current sequential index.
    """
    import sounddevice as sd
    if seed is not None: random.seed(seed); np.random.seed(seed)

    grains = load_grains_original_order(folder, expect_sr=sr)
    cursor = SeqCursor(grains)

    gg_lo, gg_hi = grain_gain_db

    def rand_gain():
        # In blend mode, do NOT scale by diffusion; overlays need to be audible.
        db = random.uniform(gg_lo, gg_hi)
        return db_to_amp(db)

    def rand_pan(diff):
        spread = pan_spread * diff
        if spread <= 0: return 0.5
        center = 0.5; width = 0.5 * spread
        return float(np.clip(random.uniform(center - width, center + width), 0.0, 1.0))

    class Overlay:
        __slots__ = ("buf","pos","l","r","g")
        def __init__(self, buf: np.ndarray, diff: float):
            self.buf = buf; self.pos = 0
            pan = rand_pan(diff)
            angle = pan * (math.pi/2.0)
            self.l = math.cos(angle); self.r = math.sin(angle)
            self.g = rand_gain()
        def render(self, L: np.ndarray, R: np.ndarray, frames: int):
            n = min(frames, len(self.buf) - self.pos)
            if n <= 0: return
            sl = self.buf[self.pos:self.pos+n]
            L[:n] += sl * self.l * self.g
            R[:n] += sl * self.r * self.g
            self.pos += n
        @property
        def done(self): return self.pos >= len(self.buf)

    overlays: deque[Overlay] = deque()

    # Increase overlay rate aggressively with diffusion
    overlay_rate = base_rate * (0.25 + 1.75 * max(0.0, min(1.0, diffusion)))

    # Backbone vs overlay mix (blend mode)
    # Use a slight curve to keep "halfway" still fairly structured
    def backbone_mix_from_diff(d: float) -> float:
        return (1.0 - d)**1.0  # try exponent 1.0; increase for slower fade

    block = 1024
    def callback(outdata, frames, time_info, status):
        if status: pass
        L = np.zeros(frames, dtype=np.float32)
        R = np.zeros(frames, dtype=np.float32)

        # Backbone (sequential) with optional jump behavior
        mono = np.zeros(frames, dtype=np.float32)
        cursor.render(mono, diffusion_for_jumps=diffusion)

        # Overlays
        expected = overlay_rate * frames / sr
        k = np.random.poisson(expected)
        k = min(k, max(0, voices - len(overlays)))
        if k > 0:
            # choose base index for neighborhood
            seq_i = cursor.i
            G = len(grains)
            for _ in range(k):
                if overlay_neighborhood > 0:
                    # pick near the current index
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
            if o.done: overlays.remove(o)
            else: i += 1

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

    stream = __import__("sounddevice").OutputStream(
        samplerate=sr, blocksize=block, channels=2, dtype="float32",
        callback=callback, device=device
    )
    start = time.time()
    try:
        with stream:
            if duration > 0:
                end = start + duration
                while time.time() < end: time.sleep(0.05)
            else:
                while True: time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nStopping.")

# ------------------------- CLI -------------------------

def parse_range(s: str, name: str) -> tuple[float,float]:
    try:
        a,b = s.split(","); lo,hi = float(a), float(b)
        if hi < lo: lo,hi = hi,lo
        return lo,hi
    except Exception:
        raise ValueError(f"Bad range for {name}: '{s}' (expected 'lo,hi')")

def main():
    ap = argparse.ArgumentParser(description="All-in-one: split & play with strong diffusion and blend mode.")
    ap.add_argument("input", type=str, help="Input audio file (m4a, wav, etc.)")
    ap.add_argument("--out", type=str, default=None, help="Grains folder (default: <stem>_grains)")
    ap.add_argument("--target-sr", type=int, default=48000, help="Resample for splitting (0=keep native)")
    ap.add_argument("--min-samples", type=int, default=32, help="Minimum grain length when splitting (merged, not dropped)")
    ap.add_argument("--normalize", action="store_true", help="Peak-normalize before splitting")
    ap.add_argument("--trim-silence", action="store_true", help="Trim leading/trailing silence before splitting")

    ap.add_argument("--sr", type=int, default=48000, help="Playback sample rate (must match grains)")
    ap.add_argument("--diffusion", type=float, default=0.0, help="0=reconstruct, 1=fully diffuse")
    ap.add_argument("--diff-mode", type=str, default="blend", choices=["blend","additive"], help="Blend crossfades backbone out as diffusion rises")
    ap.add_argument("--base-rate", type=float, default=120.0, help="Overlay density baseline (scales up with diffusion)")
    ap.add_argument("--voices", type=int, default=128, help="Max simultaneous overlays")
    ap.add_argument("--gain", type=float, default=0.8, help="Master gain")
    ap.add_argument("--limiter-drive", type=float, default=1.0, help="Drive into soft clip")
    ap.add_argument("--pan-spread", type=float, default=1.0, help="Max pan spread for overlays")
    ap.add_argument("--grain-gain-db", type=str, default="-9,0", help="Overlay per-grain gain dB range (not scaled)")
    ap.add_argument("--overlay-neighborhood", type=int, default=0, help="If >0, overlays bias near current seq index (in grains)")
    ap.add_argument("--device", type=str, default=None, help="sounddevice output device")
    ap.add_argument("--duration", type=float, default=0.0, help="Play seconds (0=infinite)")
    ap.add_argument("--seed", type=int, default=None, help="Random seed")

    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Input not found: {in_path}", file=sys.stderr); sys.exit(1)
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
        folder=grains_dir, sr=args.sr,
        diffusion=args.diffusion, base_rate=args.base_rate, voices=args.voices,
        master_gain=args.gain, limiter_drive=args.limiter_drive,
        pan_spread=args.pan_spread, grain_gain_db=parse_range(args.grain_gain_db, "--grain-gain-db"),
        device=args.device, duration=args.duration, seed=args.seed,
        diff_mode=args.diff_mode, overlay_neighborhood=args.overlay_neighborhood
    )

if __name__ == "__main__":
    main()
