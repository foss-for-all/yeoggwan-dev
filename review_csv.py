#!/usr/bin/env python3
"""Export manifest.jsonl files to team-review CSVs and import reviewed CSVs back.

Usage:
  python3 review_csv.py export -o review.csv
  python3 review_csv.py export --out-dir review_csvs --audit-json audit.json
  python3 review_csv.py export -o flagged.csv --audit-json audit.json --flagged-only
  python3 review_csv.py import review.csv --out-dir reviewed_dataset --normalize
  python3 review_csv.py import review_csvs/*.csv -o reviewed_manifest.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from typing import Any

import rules

DEFAULT_DATASET_DIR = Path("data/f4a-conf-2025-dataset")
CSV_COLUMNS = (
    "speaker",
    "clip_id",
    "language",
    "duration",
    "audio",
    "flags",
    "raw_text",
    "auto_text",
    "corrected_text",
    "exclude",
    "note",
)
REQUIRED_IMPORT_COLUMNS = frozenset(
    {"speaker", "audio", "duration", "auto_text", "corrected_text", "exclude"}
)
EXCLUDE_TRUTHY = frozenset({"1", "y", "yes", "true", "x"})


def _manifest_excluded(item: dict[str, Any]) -> bool:
    """True when a manifest row was marked excluded (e.g. by review_app)."""
    for field in ("exclude", "excluded"):
        val = item.get(field)
        if val is True or (isinstance(val, str) and val.strip().lower() in EXCLUDE_TRUTHY):
            return True
    return False


def parse_speakers(raw: list[str] | None) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for part in item.split(","):
            name = rules.normalize_nfc(part.strip())
            if name and name not in seen:
                seen.add(name)
                out.append(name)
    return out


def _resolve_replacements(glossary: Path | None, no_glossary: bool) -> dict[str, str]:
    if no_glossary:
        return {}
    if glossary is not None:
        if not glossary.is_file():
            raise FileNotFoundError(f"Glossary file not found: {glossary}")
        return rules.load_replacements(glossary)
    if rules.DEFAULT_GLOSSARY_PATH.is_file():
        return rules.load_replacements(rules.DEFAULT_GLOSSARY_PATH)
    return {}


def load_audit_flags(
    audit_json: Path | None,
) -> tuple[dict[tuple[str, str], list[str]], dict[str, list[str]]]:
    """Load per-clip audit flags indexed by (speaker, clip_id) and audio path."""
    by_key: dict[tuple[str, str], list[str]] = {}
    by_audio: dict[str, list[str]] = {}
    if audit_json is None:
        return by_key, by_audio
    if not audit_json.is_file():
        raise FileNotFoundError(f"Audit JSON not found: {audit_json}")

    data = json.loads(audit_json.read_text(encoding="utf-8"))
    if isinstance(data, list):
        clips = data
    elif isinstance(data, dict):
        clips = data.get("clips") or data.get("flagged") or []
    else:
        raise ValueError(f"Unsupported audit JSON structure in {audit_json}")

    for item in clips:
        if not isinstance(item, dict):
            continue
        raw_flags = item.get("flags") or item.get("reasons") or []
        flags = [str(f).strip() for f in raw_flags if str(f).strip()]
        if not flags:
            continue

        speaker = rules.normalize_nfc(str(item.get("speaker") or "").strip())
        audio = str(item.get("audio") or "").strip()
        clip_id = str(item.get("clip_id") or (Path(audio).stem if audio else "")).strip()
        if speaker and clip_id:
            by_key[(speaker, clip_id)] = flags
        if audio:
            by_audio[audio] = flags
            rel_audio = rules.remap_audio_path(audio, None)
            if rel_audio:
                by_audio[rel_audio] = flags
    return by_key, by_audio


def discover_speaker_manifests(
    dataset_dir: Path,
    speakers: list[str] | None = None,
) -> list[tuple[str, Path]]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    found: dict[str, Path] = {}
    for mf in sorted(dataset_dir.glob("*/manifest.jsonl")):
        sp = rules.normalize_nfc(mf.parent.name)
        found[sp] = mf
    if not found:
        raise FileNotFoundError(f"No */manifest.jsonl files found under: {dataset_dir}")

    if speakers:
        missing = [sp for sp in speakers if sp not in found]
        if missing:
            raise ValueError(f"Requested speaker(s) not found: {', '.join(missing)}")
        return [(sp, found[sp]) for sp in speakers]

    return [(sp, found[sp]) for sp in sorted(found)]


def _dedup_preserve(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _format_audio(audio: str, audio_root: str | None, relative_audio: bool) -> str:
    if relative_audio:
        return rules.remap_audio_path(audio, None)
    if audio_root is not None:
        return rules.remap_audio_path(audio, audio_root)
    return audio


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def export_csv(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output: Path | None = None,
    out_dir: Path | None = None,
    speakers: list[str] | None = None,
    glossary: Path | None = None,
    no_glossary: bool = False,
    audit_json: Path | None = None,
    audio_root: str | None = None,
    relative_audio: bool = False,
    flagged_only: bool = False,
) -> dict[str, Any]:
    """Export manifest.jsonl clips to combined and/or per-speaker UTF-8-SIG CSVs."""
    if output is None and out_dir is None:
        raise ValueError("Specify at least one of -o/--output or --out-dir")

    replacements = _resolve_replacements(glossary, no_glossary)
    audit_by_key, audit_by_audio = load_audit_flags(audit_json)
    manifests = discover_speaker_manifests(dataset_dir, speakers)

    all_rows: list[dict[str, Any]] = []
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)

    auto_changed = 0
    glossary_applied = 0
    audit_flagged = 0
    remaining_violations = 0

    for dir_speaker, mf in manifests:
        with mf.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, 1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{mf}:{line_no}: invalid JSON: {exc}") from exc

                raw_text = str(item.get("text", "")).replace("\r", " ").replace("\n", " ")
                speaker = rules.normalize_nfc(str(item.get("speaker") or dir_speaker).strip())
                lang = str(item.get("language") or "ko").strip().lower() or "ko"
                raw_audio = str(item.get("audio", "")).strip()
                if not raw_audio:
                    raise ValueError(f"{mf}:{line_no}: missing 'audio' field")
                duration = item.get("duration")
                if duration is None:
                    raise ValueError(f"{mf}:{line_no}: missing 'duration' field")
                float(duration)

                clip_id = Path(raw_audio).stem
                audio = _format_audio(raw_audio, audio_root, relative_audio)
                excluded = _manifest_excluded(item)

                rule_only = rules.apply_rules(raw_text, lang=lang, replacements=None)
                auto_text = rules.apply_rules(raw_text, lang=lang, replacements=replacements)

                matched_audit = (
                    audit_by_key.get((speaker, clip_id))
                    or audit_by_audio.get(raw_audio)
                    or audit_by_audio.get(rules.remap_audio_path(raw_audio, None))
                    or []
                )
                # Clips excluded in the web review app are dropped at export time; nothing to fix.
                post_violations = (
                    [] if excluded else rules.find_violations(auto_text, replacements=replacements, lang=lang)
                )

                if flagged_only and not (matched_audit or post_violations):
                    continue

                row_flags: list[str] = []
                if matched_audit:
                    audit_flagged += 1
                    row_flags.extend(matched_audit)

                if auto_text != raw_text:
                    auto_changed += 1
                    row_flags.append("auto_changed")
                if replacements and auto_text != rule_only:
                    glossary_applied += 1
                    row_flags.append("glossary_applied")

                if post_violations:
                    remaining_violations += 1
                    row_flags.extend(post_violations)

                csv_row = {
                    "speaker": speaker,
                    "clip_id": clip_id,
                    "language": lang,
                    "duration": duration,
                    "audio": audio,
                    "flags": ";".join(_dedup_preserve(row_flags)),
                    "raw_text": raw_text,
                    "auto_text": auto_text,
                    "corrected_text": "",
                    "exclude": "1" if excluded else "",
                    "note": "",
                }
                all_rows.append(csv_row)
                by_speaker[speaker].append(csv_row)

    written_files: list[str] = []
    if output is not None:
        _write_csv(output, all_rows)
        written_files.append(str(output))
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for sp in sorted(by_speaker):
            dest = out_dir / f"{sp}.csv"
            _write_csv(dest, by_speaker[sp])
            written_files.append(str(dest))

    return {
        "speakers": len(by_speaker),
        "clips": len(all_rows),
        "auto_changed": auto_changed,
        "glossary_applied": glossary_applied,
        "audit_flagged": audit_flagged,
        "remaining_violations": remaining_violations,
        "written_files": written_files,
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def import_csv(
    csv_files: list[Path],
    output: Path | None = None,
    out_dir: Path | None = None,
    normalize: bool = False,
    glossary: Path | None = None,
    no_glossary: bool = False,
    audio_root: str | None = None,
    relative_audio: bool = False,
) -> dict[str, Any]:
    """Import one or more reviewed CSVs into reviewed manifest.jsonl file(s)."""
    if output is None and out_dir is None:
        raise ValueError("Specify at least one of -o/--output or --out-dir")
    if not csv_files:
        raise ValueError("Provide at least one CSV file to import")

    for csv_path in csv_files:
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

    replacements = _resolve_replacements(glossary, no_glossary)

    kept_records: list[dict[str, Any]] = []
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)

    excluded = 0
    empty_dropped = 0
    edited = 0
    warning_clips = 0
    warning_counts: Counter[str] = Counter()
    warning_samples: list[str] = []

    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise ValueError(f"{csv_path}: empty CSV or missing header")
            missing_cols = sorted(REQUIRED_IMPORT_COLUMNS - set(reader.fieldnames))
            if missing_cols:
                raise ValueError(f"{csv_path}: missing required columns: {', '.join(missing_cols)}")

            for row_no, row in enumerate(reader, 2):
                if not any((v or "").strip() for v in row.values()):
                    continue

                exclude_val = (row.get("exclude") or "").strip().lower()
                if exclude_val in EXCLUDE_TRUTHY:
                    excluded += 1
                    continue

                speaker = rules.normalize_nfc((row.get("speaker") or "").strip())
                if not speaker:
                    raise ValueError(f"{csv_path}:{row_no}: missing 'speaker'")

                raw_audio = (row.get("audio") or "").strip()
                if not raw_audio:
                    raise ValueError(f"{csv_path}:{row_no}: missing 'audio'")

                try:
                    duration = float((row.get("duration") or "").strip())
                except ValueError as exc:
                    raise ValueError(f"{csv_path}:{row_no}: invalid 'duration'") from exc

                lang = (row.get("language") or "ko").strip().lower() or "ko"
                audio = _format_audio(raw_audio, audio_root, relative_audio)

                corrected = " ".join((row.get("corrected_text") or "").splitlines()).strip()
                auto = " ".join((row.get("auto_text") or "").splitlines()).strip()

                if corrected:
                    text = corrected
                    edited += 1
                else:
                    text = auto

                if normalize:
                    text = rules.apply_rules(text, lang=lang, replacements=replacements)

                if not text:
                    empty_dropped += 1
                    warning_clips += 1
                    warning_counts["empty_text"] += 1
                    if len(warning_samples) < 10:
                        clip_id = (row.get("clip_id") or Path(raw_audio).stem).strip()
                        warning_samples.append(f"{speaker}/{clip_id}: empty_text (dropped)")
                    continue

                violations = rules.find_violations(text, replacements=replacements, lang=lang)
                if violations:
                    warning_clips += 1
                    for tag in violations:
                        warning_counts[tag] += 1
                    if len(warning_samples) < 10:
                        clip_id = (row.get("clip_id") or Path(raw_audio).stem).strip()
                        warning_samples.append(f"{speaker}/{clip_id}: {', '.join(violations)}")

                record = {
                    "audio": audio,
                    "text": text,
                    "duration": duration,
                    "speaker": speaker,
                    "language": lang,
                }
                kept_records.append(record)
                by_speaker[speaker].append(record)

    written_files: list[str] = []
    if output is not None:
        _write_jsonl(output, kept_records)
        written_files.append(str(output))
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for sp in sorted(by_speaker):
            dest = out_dir / sp / "manifest.jsonl"
            _write_jsonl(dest, by_speaker[sp])
            written_files.append(str(dest))

    return {
        "speakers": len(by_speaker),
        "kept": len(kept_records),
        "excluded": excluded,
        "empty_dropped": empty_dropped,
        "edited": edited,
        "warning_clips": warning_clips,
        "warning_counts": dict(warning_counts),
        "warning_samples": warning_samples,
        "written_files": written_files,
    }


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--glossary",
        type=Path,
        default=None,
        help="Path to glossary.csv (defaults to repo glossary.csv if present).",
    )
    parser.add_argument(
        "--no-glossary",
        action="store_true",
        help="Disable glossary.csv replacements and glossary violation checks.",
    )
    audio_grp = parser.add_mutually_exclusive_group()
    audio_grp.add_argument(
        "--audio-root",
        default=None,
        help="Remap /home/elicer/yeoggwan-dev/... audio paths under this repo root.",
    )
    audio_grp.add_argument(
        "--relative-audio",
        action="store_true",
        help="Remap audio paths to portable repo-relative paths.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert between speaker manifest.jsonl files and review CSVs."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export manifests to UTF-8-SIG review CSV(s).")
    p_exp.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Dataset root containing <speaker>/manifest.jsonl (default: data/f4a-conf-2025-dataset).",
    )
    p_exp.add_argument(
        "--speakers",
        nargs="+",
        default=None,
        help="Filter to specific speaker name(s) (space- or comma-separated).",
    )
    p_exp.add_argument(
        "--audit-json",
        type=Path,
        default=None,
        help="Optional audit.py --json output to merge flags from.",
    )
    p_exp.add_argument("-o", "--output", type=Path, default=None, help="Combined output CSV path.")
    p_exp.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for per-speaker <speaker>.csv files.",
    )
    p_exp.add_argument(
        "--flagged-only",
        action="store_true",
        help="Export only rows with audit flags or remaining guideline violations.",
    )
    _add_common_options(p_exp)

    p_imp = sub.add_parser("import", help="Import reviewed CSV(s) into manifest.jsonl file(s).")
    p_imp.add_argument("csv_files", nargs="+", type=Path, help="Reviewed CSV file(s) to import.")
    p_imp.add_argument("-o", "--output", type=Path, default=None, help="Merged output manifest.jsonl path.")
    p_imp.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output dataset directory for per-speaker <speaker>/manifest.jsonl files.",
    )
    p_imp.add_argument(
        "--normalize",
        action="store_true",
        help="Re-apply rules.py normalization and glossary replacements during import.",
    )
    _add_common_options(p_imp)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "export":
            stats = export_csv(
                dataset_dir=args.dataset_dir,
                output=args.output,
                out_dir=args.out_dir,
                speakers=parse_speakers(args.speakers) or None,
                glossary=args.glossary,
                no_glossary=args.no_glossary,
                audit_json=args.audit_json,
                audio_root=args.audio_root,
                relative_audio=args.relative_audio,
                flagged_only=args.flagged_only,
            )
            print(
                f"Exported {stats['clips']} clips ({stats['speakers']} speakers): "
                f"auto_changed={stats['auto_changed']}, "
                f"glossary_applied={stats['glossary_applied']}, "
                f"audit_flagged={stats['audit_flagged']}, "
                f"remaining_violations={stats['remaining_violations']}"
            )
            if args.output:
                print(f"Combined CSV: {args.output}")
            if args.out_dir:
                print(f"Per-speaker CSVs: {args.out_dir} ({stats['speakers']} files)")
            return 0

        if args.command == "import":
            stats = import_csv(
                csv_files=args.csv_files,
                output=args.output,
                out_dir=args.out_dir,
                normalize=args.normalize,
                glossary=args.glossary,
                no_glossary=args.no_glossary,
                audio_root=args.audio_root,
                relative_audio=args.relative_audio,
            )
            print(
                f"Imported {stats['kept']} clips ({stats['speakers']} speakers): "
                f"kept={stats['kept']}, excluded={stats['excluded']}, "
                f"empty_dropped={stats['empty_dropped']}, edited={stats['edited']}, "
                f"warnings={stats['warning_clips']}"
            )
            if stats["warning_counts"]:
                top = ", ".join(
                    f"{k}={v}"
                    for k, v in sorted(stats["warning_counts"].items(), key=lambda kv: (-kv[1], kv[0]))[:8]
                )
                print(f"Warning breakdown: {top}")
                for sample in stats["warning_samples"]:
                    print(f"  warn: {sample}")
            if args.output:
                print(f"Merged manifest: {args.output}")
            if args.out_dir:
                print(f"Per-speaker manifests: {args.out_dir} ({stats['speakers']} files)")
            return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
