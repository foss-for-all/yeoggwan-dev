#!/usr/bin/env python3
"""Split a talk WAV into 1-20 s clips at pauses (ffmpeg silencedetect) and write a manifest.

Only clip boundaries are decided here; text is left empty and filled by a later transcription pass.
Input is <dataset>/<speaker>/conf.wav (16 kHz mono); clips go to <speaker>/clips/NNNN.wav,
matching the layout prepare.py produces.

usage: python3 split_silence.py data/f4a-conf-2025-dataset/장형기/conf.wav [--lang en]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
import wave

PAD = 0.15  # same margin as prepare.py
MIN_DUR = 1.0
MAX_DUR = 20.0
MERGE_UNDER = 3.0  # keep merging while a clip is shorter than this
GAP_SPLIT = 0.5  # a pause at least this long ends a clip (once it is >= MERGE_UNDER)
COARSE = (-35, 0.3)  # (noise dB, min silence s) for clip boundaries
FINE = (-30, 0.15)  # shorter, louder pauses used only to cut regions longer than MAX_DUR
REMOTE_ROOT = "/home/elicer/yeoggwan-dev"  # manifests store server paths like the other speakers

_SIL_RE = re.compile(r"silence_(start|end): (-?[\d.]+)")


def parse_silencedetect(stderr: str, total: float) -> list[tuple[float, float]]:
    silences, start = [], None
    for kind, t in _SIL_RE.findall(stderr):
        if kind == "start":
            start = max(0.0, float(t))
        elif start is not None:
            silences.append((start, min(total, float(t))))
            start = None
    if start is not None:  # silence running to the end of the file
        silences.append((start, total))
    return silences


def detect_silences(wav: Path, noise_db: int, min_silence: float, total: float) -> list[tuple[float, float]]:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(wav),
         "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    return parse_silencedetect(proc.stderr, total)


def speech_regions(silences: list[tuple[float, float]], total: float) -> list[tuple[float, float]]:
    regions, t = [], 0.0
    for s, e in silences:
        if s > t:
            regions.append((t, s))
        t = max(t, e)
    if t < total:
        regions.append((t, total))
    return regions


def split_long(region: tuple[float, float], fine: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Cut a region longer than MAX_DUR at the fine pause nearest its center, recursively."""
    s, e = region
    if e - s <= MAX_DUR:
        return [region]
    mid = (s + e) / 2
    pauses = [(a, b) for a, b in fine if a > s + MIN_DUR and b < e - MIN_DUR]
    if pauses:
        a, b = min(pauses, key=lambda p: abs((p[0] + p[1]) / 2 - mid))
    else:
        a = b = mid  # shortcut: no pause found, a hard cut may split a word; rare in talks
    return split_long((s, a), fine) + split_long((b, e), fine)


def plan_clips(
    silences: list[tuple[float, float]], fine: list[tuple[float, float]], total: float
) -> list[tuple[float, float]]:
    """Return padded (start, end) clip spans of MIN_DUR..MAX_DUR seconds of speech."""
    pieces = [p for r in speech_regions(silences, total) for p in split_long(r, fine)]
    groups: list[list[float]] = []
    for s, e in pieces:
        if groups:
            g = groups[-1]
            if e - g[0] <= MAX_DUR and (g[1] - g[0] < MERGE_UNDER or s - g[1] < GAP_SPLIT):
                g[1] = e
                continue
        groups.append([s, e])
    return [(max(0.0, s - PAD), min(total, e + PAD)) for s, e in groups if e - s >= MIN_DUR]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("conf_wav", type=Path, help="<dataset>/<speaker>/conf.wav, 16 kHz mono PCM")
    ap.add_argument("--lang", choices=("ko", "en"), default="ko")
    args = ap.parse_args(argv)

    spk_dir = args.conf_wav.resolve().parent
    speaker = unicodedata.normalize("NFC", spk_dir.name)
    manifest = spk_dir / "manifest.jsonl"
    if manifest.exists():
        print(f"error: {manifest} already exists; delete it to re-split", file=sys.stderr)
        return 1

    with wave.open(str(args.conf_wav), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            print("error: expected 16 kHz mono 16-bit WAV", file=sys.stderr)
            return 1
        rate, frames = w.getframerate(), w.readframes(w.getnframes())
    total = len(frames) / 2 / rate

    clips = plan_clips(detect_silences(args.conf_wav, *COARSE, total), detect_silences(args.conf_wav, *FINE, total), total)

    (spk_dir / "clips").mkdir(exist_ok=True)
    rel = spk_dir.relative_to(Path.cwd().resolve()) if spk_dir.is_relative_to(Path.cwd().resolve()) else None
    rows = []
    for i, (s, e) in enumerate(clips):
        name = f"{i:04d}.wav"
        with wave.open(str(spk_dir / "clips" / name), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(frames[int(s * rate) * 2:int(e * rate) * 2])
        audio = f"{REMOTE_ROOT}/{rel}/clips/{name}" if rel else str(spk_dir / "clips" / name)
        row = {"audio": audio, "text": "", "duration": round(e - s, 2), "speaker": speaker}
        if args.lang == "en":
            row["language"] = "en"
        rows.append(row)

    with manifest.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    speech = sum(r["duration"] for r in rows)
    print(f"{speaker}: {len(rows)} clips, {speech / 60:.1f} min of {total / 60:.1f} min, "
          f"max {max(r['duration'] for r in rows):.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
