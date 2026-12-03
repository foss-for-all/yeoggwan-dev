#!/usr/bin/env python3
"""Export speaker manifest.jsonl files into FunASR SenseVoice train/val datasets."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import unicodedata

DEFAULT_DATASET_DIR = Path("data/f4a-conf-2025-dataset")
DEFAULT_OUT_DIR = Path("data/sensevoice")
DEFAULT_VAL_SPEAKERS = ("남정현", "Ian_Wagner")
DEFAULT_STRIP_PREFIX = "/home/elicer/yeoggwan-dev"

LANG_TAGS = {
    "ko": "<|ko|>",
    "en": "<|en|>",
}

_TRUTHY = {"1", "y", "yes", "true", "x"}


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _is_excluded(row: dict) -> bool:
    for field in ("exclude", "excluded"):
        val = row.get(field)
        if isinstance(val, bool) and val:
            return True
        if isinstance(val, str) and val.strip().lower() in _TRUTHY:
            return True
    return False


def _parse_speaker_list(raw: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for part in item.split(","):
            name = normalize_nfc(part.strip())
            if name and name not in seen:
                seen.add(name)
                out.append(name)
    return out


def rewrite_audio_path(
    audio: str,
    audio_root: Path | None,
    strip_prefix: str = DEFAULT_STRIP_PREFIX,
) -> str:
    """Rewrite stored audio paths onto audio_root when provided; preserve as-is otherwise."""
    if audio_root is None:
        return audio

    root = audio_root.expanduser().resolve()
    prefix = strip_prefix.rstrip("/")
    if prefix and (audio == prefix or audio.startswith(prefix + "/")):
        rel = audio[len(prefix) + 1 :]
        return str(root / rel)

    audio_path = Path(audio)
    if not audio_path.is_absolute():
        return str(root / audio_path)

    if "/data/" in audio:
        rel = "data/" + audio.split("/data/", 1)[1]
        return str(root / rel)

    return audio


def discover_manifests(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Manifest path not found: {path}")
        if path.is_dir():
            sub = sorted(path.glob("*/manifest.jsonl"))
            if sub:
                found.extend(sub)
            elif (path / "manifest.jsonl").is_file():
                found.append(path / "manifest.jsonl")
            else:
                raise FileNotFoundError(f"No manifest.jsonl found under: {path}")
        else:
            found.append(path)
    if not found:
        raise FileNotFoundError("No manifest.jsonl files provided")
    return found


def load_manifests(paths: list[Path]) -> tuple[list[dict], int]:
    """Load and normalize manifest rows from files or dataset directories."""
    manifest_files = discover_manifests(paths)
    rows: list[dict] = []
    skipped = 0

    for mf in manifest_files:
        fallback_speaker = normalize_nfc(mf.parent.name)
        with mf.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, 1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{mf}:{line_no}: invalid JSON: {exc}") from exc

                if _is_excluded(row):
                    skipped += 1
                    continue

                text = normalize_nfc(str(row.get("text", ""))).replace("\r", " ").replace("\n", " ").strip()
                if not text:
                    skipped += 1
                    continue

                audio = str(row.get("audio", "")).strip()
                if not audio:
                    raise ValueError(f"{mf}:{line_no}: missing 'audio' field")

                try:
                    duration = float(row["duration"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{mf}:{line_no}: invalid 'duration' field") from exc
                if duration <= 0:
                    raise ValueError(f"{mf}:{line_no}: non-positive duration {duration}")

                speaker = normalize_nfc(str(row.get("speaker") or fallback_speaker).strip())
                if not speaker:
                    raise ValueError(f"{mf}:{line_no}: missing 'speaker' field")

                # Korean manifests omit "language"; default to "ko".
                lang = str(row.get("language") or "ko").strip().lower()
                if lang not in LANG_TAGS:
                    raise ValueError(f"{mf}:{line_no}: unsupported language '{lang}'")

                rows.append(
                    {
                        "audio": audio,
                        "text": text,
                        "duration": duration,
                        "speaker": speaker,
                        "language": lang,
                    }
                )

    return rows, skipped


def split_by_speaker(rows: list[dict], val_speakers: list[str]) -> tuple[list[dict], list[dict]]:
    """Split rows strictly by NFC speaker name with zero train/val leakage."""
    if not rows:
        raise ValueError("No valid manifest rows to export")

    requested = _parse_speaker_list(val_speakers)
    if not requested:
        raise ValueError("At least one validation speaker is required")

    available = {r["speaker"] for r in rows}
    missing = [s for s in requested if s not in available]
    if missing:
        raise ValueError(
            f"Validation speaker(s) not found: {missing}. Available: {sorted(available)}"
        )

    val_set = set(requested)
    train_rows = [r for r in rows if r["speaker"] not in val_set]
    val_rows = [r for r in rows if r["speaker"] in val_set]

    train_speakers = {r["speaker"] for r in train_rows}
    actual_val_speakers = {r["speaker"] for r in val_rows}
    overlap = train_speakers & actual_val_speakers
    if overlap:
        raise ValueError(f"Train/val speaker overlap detected: {sorted(overlap)}")
    if not train_rows:
        raise ValueError("Train split is empty; all speakers were assigned to validation")
    if not val_rows:
        raise ValueError("Validation split is empty")

    train_rows.sort(key=lambda r: (r["speaker"], r["audio"]))
    val_rows.sort(key=lambda r: (r["speaker"], r["audio"]))
    return train_rows, val_rows


def build_sensevoice_entry(
    row: dict,
    audio_root: Path | None = None,
    strip_prefix: str = DEFAULT_STRIP_PREFIX,
) -> dict:
    """Convert one manifest row into a 9-field FunASR SenseVoice JSONL entry."""
    speaker = normalize_nfc(row["speaker"])
    speaker_key = re.sub(r"\s+", "_", speaker)
    clip_stem = Path(row["audio"]).stem
    key = f"{speaker_key}__{clip_stem}"

    lang = str(row.get("language") or "ko").strip().lower()
    if lang not in LANG_TAGS:
        raise ValueError(f"Unsupported language '{lang}' for key '{key}'")

    target = normalize_nfc(str(row["text"])).replace("\r", " ").replace("\n", " ").strip()
    source = rewrite_audio_path(row["audio"], audio_root=audio_root, strip_prefix=strip_prefix)
    duration = float(row["duration"])

    return {
        "key": key,
        "text_language": LANG_TAGS[lang],
        "emo_target": "<|NEUTRAL|>",
        "event_target": "<|Speech|>",
        "with_or_wo_itn": "<|withitn|>",
        "target": target,
        "source": source,
        "target_len": len(target),
        "source_len": max(1, int(round(duration * 100))),
    }


def _split_stats(rows: list[dict]) -> dict:
    by_lang: dict[str, dict[str, float | int]] = {}
    lang_dur: dict[str, float] = defaultdict(float)
    lang_cnt: dict[str, int] = defaultdict(int)
    for r in rows:
        lang = r["language"]
        lang_cnt[lang] += 1
        lang_dur[lang] += r["duration"]
    for lang in sorted(lang_cnt):
        by_lang[lang] = {
            "clips": lang_cnt[lang],
            "hours": round(lang_dur[lang] / 3600.0, 3),
        }
    total_s = sum(r["duration"] for r in rows)
    return {
        "clips": len(rows),
        "speakers": sorted({r["speaker"] for r in rows}),
        "duration_s": round(total_s, 2),
        "hours": round(total_s / 3600.0, 3),
        "by_lang": by_lang,
    }


def export_sensevoice(
    manifest_paths: list[Path],
    out_dir: Path,
    val_speakers: list[str],
    audio_root: Path | None = None,
    strip_prefix: str = DEFAULT_STRIP_PREFIX,
    check_audio: bool = False,
) -> dict:
    rows, skipped = load_manifests(manifest_paths)
    train_rows, val_rows = split_by_speaker(rows, val_speakers)

    splits_rows = {"train": train_rows, "val": val_rows}
    splits_entries: dict[str, list[dict]] = {}
    seen_keys: set[str] = set()
    missing_audio: list[str] = []

    for split_name, subset in splits_rows.items():
        entries: list[dict] = []
        for row in subset:
            entry = build_sensevoice_entry(row, audio_root=audio_root, strip_prefix=strip_prefix)
            if entry["key"] in seen_keys:
                raise ValueError(f"Duplicate utterance key: {entry['key']}")
            seen_keys.add(entry["key"])
            if check_audio and not Path(entry["source"]).is_file():
                missing_audio.append(entry["source"])
            entries.append(entry)
        splits_entries[split_name] = entries

    if missing_audio:
        sample = ", ".join(missing_audio[:5])
        raise FileNotFoundError(
            f"Missing {len(missing_audio)} audio file(s) (first {min(5, len(missing_audio))}: {sample})"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, entries in splits_entries.items():
        jsonl_path = out_dir / f"{split_name}.jsonl"
        scp_path = out_dir / f"{split_name}_wav.scp"
        txt_path = out_dir / f"{split_name}_text.txt"
        with (
            jsonl_path.open("w", encoding="utf-8") as jf,
            scp_path.open("w", encoding="utf-8") as sf,
            txt_path.open("w", encoding="utf-8") as tf,
        ):
            for entry in entries:
                jf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                sf.write(f"{entry['key']} {entry['source']}\n")
                tf.write(f"{entry['key']} {entry['target']}\n")

    return {
        "out_dir": str(out_dir),
        "skipped": skipped,
        "train": _split_stats(train_rows),
        "val": _split_stats(val_rows),
    }


def format_stats(stats: dict) -> str:
    lines = [f"Exported SenseVoice dataset -> {stats['out_dir']}"]
    for split_name in ("train", "val"):
        s = stats[split_name]
        ko = s["by_lang"].get("ko", {"clips": 0, "hours": 0.0})
        en = s["by_lang"].get("en", {"clips": 0, "hours": 0.0})
        lines.append(
            f"  {split_name:5s}: {s['clips']:4d} clips, {s['hours']:.2f}h "
            f"(ko: {ko['clips']} / {ko['hours']:.2f}h, en: {en['clips']} / {en['hours']:.2f}h) "
            f"[{len(s['speakers'])} speakers: {', '.join(s['speakers'])}]"
        )
    total_clips = stats["train"]["clips"] + stats["val"]["clips"]
    total_hours = (stats["train"]["duration_s"] + stats["val"]["duration_s"]) / 3600.0
    lines.append(f"  total: {total_clips:4d} clips, {total_hours:.2f}h (skipped: {stats['skipped']})")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Export speaker manifest.jsonl files to FunASR SenseVoice train/val format."
    )
    ap.add_argument(
        "manifests",
        nargs="*",
        type=Path,
        help="Explicit manifest.jsonl files or directories (defaults to --dataset-dir).",
    )
    ap.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"Dataset root containing <speaker>/manifest.jsonl (default: {DEFAULT_DATASET_DIR}).",
    )
    ap.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for SenseVoice JSONL and Kaldi files (default: {DEFAULT_OUT_DIR}).",
    )
    ap.add_argument(
        "--val-speakers",
        nargs="+",
        default=list(DEFAULT_VAL_SPEAKERS),
        help=f"Speakers held out for validation (default: {' '.join(DEFAULT_VAL_SPEAKERS)}).",
    )
    ap.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help="Rewrite audio path prefix to this repo root (preserves paths if omitted).",
    )
    ap.add_argument(
        "--strip-prefix",
        default=DEFAULT_STRIP_PREFIX,
        help=f"Source repo prefix stripped by --audio-root (default: {DEFAULT_STRIP_PREFIX}).",
    )
    ap.add_argument(
        "--check-audio",
        action="store_true",
        help="Verify every referenced .wav file exists on disk.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_paths = args.manifests if args.manifests else [args.dataset_dir]
    try:
        stats = export_sensevoice(
            manifest_paths=input_paths,
            out_dir=args.out_dir,
            val_speakers=args.val_speakers,
            audio_root=args.audio_root,
            strip_prefix=args.strip_prefix,
            check_audio=args.check_audio,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(format_stats(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
