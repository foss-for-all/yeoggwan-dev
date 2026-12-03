#!/usr/bin/env python3
"""Audit WhisperX speaker manifests and flag suspicious clips for review.

Usage:
  python3 audit.py
  python3 audit.py --speakers 남정현 Ian_Wagner
  python3 audit.py --json audit.json --top 30
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any

DEFAULT_DATASET_DIR = Path("data/f4a-conf-2025-dataset")

# CPS thresholds slightly inside prepare.py's raw bounds (ko 1.5-12, en 4-25)
# to surface near-boundary alignment or silence issues as well as outliers.
CPS_BOUNDS: dict[str, tuple[float, float]] = {
    "ko": (2.0, 9.5),
    "en": (5.0, 20.5),
}
DURATION_BOUNDS: tuple[float, float] = (1.0, 25.0)
MC_WINDOW = 5

FLAG_WEIGHTS: dict[str, int] = {
    "empty_text": 4,
    "repeat_ngram": 3,
    "script_mismatch": 3,
    "bad_duration": 2,
    "duplicate_text": 2,
    "low_cps": 2,
    "high_cps": 2,
    "mc_candidate": 2,
    "short_text": 2,
    "abnormal_punct": 1,
}

_TOKEN_RE = re.compile(r"[가-힣A-Za-z0-9']+")
_CHAR_RUN_RE = re.compile(r"(.)\1{4,}")
_HANGUL_RE = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_FOREIGN_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\u0400-\u04ff\u0600-\u06ff]")
_JAMO_RE = re.compile(r"[ㄱ-ㅎㅏ-ㅣ]")

_ABNORMAL_PUNCT_RE = re.compile(
    r"\u2026|\.{2,}|[.,?!]{2,}|!"
    r'|["\u201c\u201d\u2018\u2019\u00ab\u00bb\u300c\u300d\u300e\u300f]'
    r"|[\[\]()<>{}\u3010\u3011\u300a\u300b\u3008\u3009]"
    r"|[\u2013\u2014]|(?<!\S)-(?!\S)"
    r"|(?<![A-Za-z])'|'(?![A-Za-z])"
    r"|[~;:*_\\|/@#^=]"
)

_MC_KO_PATTERNS = (
    "박수",
    "다음 세션",
    "마지막 세션",
    "이번 세션",
    "이번 섹션",
    "이번 시간",
    "발표자",
    "연서자",
    "연사",
    "환영",
    "진행해주실",
    "진행해주신",
    "발표해 주실",
    "발표해주실",
    "발표해 주시겠습니다",
    "발표해주시겠습니다",
    "AI 번역",
    "시간이 많이 지체",
    "시간 다 돼서",
    "질문 없으시면",
)
_MC_EN_PATTERNS = (
    "round of applause",
    "next session",
    "please welcome",
    "out of time",
)


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def parse_speakers(raw: list[str] | None) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for part in item.split(","):
            name = normalize_nfc(part.strip())
            if name and name not in seen:
                seen.add(name)
                out.append(name)
    return out


def discover_manifests(
    dataset_dir: Path,
    speakers: list[str] | None = None,
) -> list[tuple[str, Path]]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    found: dict[str, Path] = {}
    for mf in sorted(dataset_dir.glob("*/manifest.jsonl")):
        found[normalize_nfc(mf.parent.name)] = mf
    if not found:
        raise FileNotFoundError(f"No */manifest.jsonl files found under: {dataset_dir}")

    if speakers:
        missing = [sp for sp in speakers if sp not in found]
        if missing:
            raise ValueError(f"Requested speaker(s) not found: {', '.join(missing)}")
        return [(sp, found[sp]) for sp in speakers]

    return [(sp, found[sp]) for sp in sorted(found)]


def has_repeat_ngram(text: str) -> bool:
    """Detect consecutive repeated tokens/phrases or Whisper loop breakdowns."""
    if _CHAR_RUN_RE.search(text):
        return True
    tokens = _TOKEN_RE.findall(text.lower())
    n_tok = len(tokens)
    if n_tok < 3:
        return False

    # Consecutive repeats: 1-gram >= 3, 2-gram >= 3, 3..6-gram >= 2.
    for n in range(1, 7):
        min_rep = 3 if n <= 2 else 2
        if n_tok < n * min_rep:
            continue
        i = 0
        limit = n_tok - n * min_rep
        while i <= limit:
            gram = tuple(tokens[i : i + n])
            rep = 1
            while (
                i + (rep + 1) * n <= n_tok
                and tuple(tokens[i + rep * n : i + (rep + 1) * n]) == gram
            ):
                rep += 1
            if rep >= min_rep:
                return True
            i += 1

    # Non-consecutive loop breakdown (e.g., same bigram >= 6 times in one clip).
    if n_tok >= 12:
        bigrams = Counter(zip(tokens, tokens[1:]))
        if bigrams and bigrams.most_common(1)[0][1] >= 6:
            return True

    return False


def has_script_mismatch(text: str, lang: str) -> bool:
    """Detect Korean in English clips, predominantly English in Korean clips, or foreign scripts."""
    if _FOREIGN_SCRIPT_RE.search(text):
        return True
    ko_cnt = len(_HANGUL_RE.findall(text))
    en_cnt = len(_LATIN_RE.findall(text))
    if lang == "en":
        return ko_cnt > 0
    if lang == "ko":
        if en_cnt >= 15 and ko_cnt == 0:
            return True
        if en_cnt >= 20 and en_cnt / (en_cnt + ko_cnt) > 0.70:
            return True
    return False


def has_abnormal_punct(text: str) -> bool:
    """Detect guideline-disallowed punctuation, control chars, non-NFC, or standalone Jamo."""
    if normalize_nfc(text) != text:
        return True
    if any(unicodedata.category(ch).startswith("C") for ch in text):
        return True
    if _JAMO_RE.search(text):
        return True
    return bool(_ABNORMAL_PUNCT_RE.search(text))


def is_mc_candidate(text: str, idx: int, total: int) -> bool:
    """Detect conference MC intro/outro announcements near the start or end of a talk."""
    if idx >= MC_WINDOW and idx < total - MC_WINDOW:
        return False
    if any(cue in text for cue in _MC_KO_PATTERNS):
        return True
    low = text.lower()
    return any(cue in low for cue in _MC_EN_PATTERNS)


def _dup_key(text: str) -> str:
    norm = re.sub(r"\s+", " ", normalize_nfc(text).strip()).lower()
    return norm.rstrip(".?!")


def audit_clip(
    text: str,
    duration: float,
    lang: str,
    idx: int = 0,
    total: int = 1,
    is_duplicate: bool = False,
) -> tuple[list[str], float, int]:
    """Return (flags, cps, priority) for a single clip."""
    flags: list[str] = []
    nosp_len = len(re.sub(r"\s+", "", text))
    cps = round(nosp_len / duration, 2) if duration > 0 else 0.0

    if nosp_len == 0:
        flags.append("empty_text")
    elif nosp_len <= 4:
        flags.append("short_text")

    if duration < DURATION_BOUNDS[0] or duration > DURATION_BOUNDS[1]:
        flags.append("bad_duration")

    if nosp_len > 0 and duration > 0:
        lo, hi = CPS_BOUNDS.get(lang, CPS_BOUNDS["ko"])
        if cps < lo:
            flags.append("low_cps")
        elif cps > hi:
            flags.append("high_cps")

    if nosp_len > 0:
        if has_repeat_ngram(text):
            flags.append("repeat_ngram")
        if has_script_mismatch(text, lang):
            flags.append("script_mismatch")
        if is_mc_candidate(text, idx, total):
            flags.append("mc_candidate")
        if has_abnormal_punct(text):
            flags.append("abnormal_punct")
        if is_duplicate:
            flags.append("duplicate_text")

    priority = sum(FLAG_WEIGHTS.get(f, 1) for f in flags)
    return flags, cps, priority


def audit_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    speakers: list[str] | None = None,
) -> dict[str, Any]:
    """Audit all matching speaker manifests and return a structured report."""
    manifests = discover_manifests(dataset_dir, speakers)

    loaded: list[tuple[str, list[dict[str, Any]]]] = []
    dup_counts: Counter[str] = Counter()

    for dir_speaker, mf in manifests:
        rows: list[dict[str, Any]] = []
        with mf.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, 1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{mf}:{line_no}: invalid JSON: {exc}") from exc
                if not isinstance(item, dict):
                    raise ValueError(f"{mf}:{line_no}: expected JSON object")
                rows.append(item)
                raw_text = item.get("text")
                key = _dup_key("" if raw_text is None else str(raw_text))
                if key:
                    dup_counts[key] += 1
        loaded.append((dir_speaker, rows))

    speaker_reports: list[dict[str, Any]] = []
    flagged_clips: list[dict[str, Any]] = []
    overall_flags: Counter[str] = Counter()
    by_lang: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"speakers": 0, "clips": 0, "duration_sec": 0.0, "flagged_clips": 0}
    )

    total_clips = 0
    total_dur = 0.0

    for dir_speaker, rows in loaded:
        sp_clips = len(rows)
        sp_dur = 0.0
        sp_flagged = 0
        sp_flags: Counter[str] = Counter()
        lang_counts: Counter[str] = Counter()

        for idx, item in enumerate(rows):
            speaker = normalize_nfc(str(item.get("speaker") or dir_speaker).strip())
            lang = str(item.get("language") or "ko").strip().lower() or "ko"
            raw_audio = item.get("audio")
            audio = "" if raw_audio is None else str(raw_audio).strip()
            clip_id = Path(audio).stem if audio else f"{idx:04d}"
            raw_dur = item.get("duration")
            if raw_dur is None or isinstance(raw_dur, bool):
                raise ValueError(f"{speaker}/{clip_id}: invalid duration: {raw_dur!r}")
            try:
                duration = float(raw_dur)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{speaker}/{clip_id}: invalid duration: {raw_dur!r}") from exc
            if not math.isfinite(duration):
                raise ValueError(f"{speaker}/{clip_id}: non-finite duration: {raw_dur!r}")
            raw_text = item.get("text")
            text = "" if raw_text is None else str(raw_text)

            sp_dur += duration
            lang_counts[lang] += 1

            dk = _dup_key(text)
            is_dup = bool(dk) and dup_counts[dk] > 1
            flags, cps, priority = audit_clip(
                text=text,
                duration=duration,
                lang=lang,
                idx=idx,
                total=sp_clips,
                is_duplicate=is_dup,
            )

            if flags:
                sp_flagged += 1
                sp_flags.update(flags)
                overall_flags.update(flags)
                flagged_clips.append(
                    {
                        "speaker": speaker,
                        "clip_id": clip_id,
                        "audio": audio,
                        "language": lang,
                        "duration": duration,
                        "cps": cps,
                        "flags": flags,
                        "priority": priority,
                        "text": text,
                    }
                )

        sp_lang = lang_counts.most_common(1)[0][0] if lang_counts else "ko"
        total_clips += sp_clips
        total_dur += sp_dur

        by_lang[sp_lang]["speakers"] += 1
        by_lang[sp_lang]["clips"] += sp_clips
        by_lang[sp_lang]["duration_sec"] += sp_dur
        by_lang[sp_lang]["flagged_clips"] += sp_flagged

        speaker_reports.append(
            {
                "speaker": dir_speaker,
                "language": sp_lang,
                "clips": sp_clips,
                "duration_sec": round(sp_dur, 2),
                "duration_min": round(sp_dur / 60.0, 2),
                "flagged_clips": sp_flagged,
                "flag_counts": dict(sorted(sp_flags.items())),
            }
        )

    flagged_clips.sort(key=lambda c: (-c["priority"], c["speaker"], c["clip_id"]))

    by_lang_out: dict[str, dict[str, Any]] = {}
    for lang in sorted(by_lang):
        info = by_lang[lang]
        by_lang_out[lang] = {
            "speakers": info["speakers"],
            "clips": info["clips"],
            "duration_sec": round(info["duration_sec"], 2),
            "duration_min": round(info["duration_sec"] / 60.0, 2),
            "flagged_clips": info["flagged_clips"],
        }

    return {
        "dataset_root": str(dataset_dir),
        "summary": {
            "speakers": len(speaker_reports),
            "clips": total_clips,
            "duration_sec": round(total_dur, 2),
            "duration_min": round(total_dur / 60.0, 2),
            "flagged_clips": len(flagged_clips),
            "flag_counts": dict(sorted(overall_flags.items(), key=lambda kv: (-kv[1], kv[0]))),
            "by_language": by_lang_out,
        },
        "speakers": speaker_reports,
        "clips": flagged_clips,
    }


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _pad_right(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def format_report(report: dict[str, Any], top: int = 25) -> str:
    """Format a compact human-readable audit report."""
    lines: list[str] = []
    summary = report["summary"]
    lines.append(f"Dataset: {report['dataset_root']}")
    lines.append(
        f"Total: {summary['speakers']} speakers, {summary['clips']} clips, "
        f"{summary['duration_min']:.1f} min ({summary['duration_sec'] / 3600:.2f} hr), "
        f"{summary['flagged_clips']} flagged "
        f"({(100.0 * summary['flagged_clips'] / summary['clips']) if summary['clips'] else 0.0:.1f}%)"
    )

    for lang, info in summary["by_language"].items():
        lines.append(
            f"  [{lang}] {info['speakers']} speakers, {info['clips']} clips, "
            f"{info['duration_min']:.1f} min, {info['flagged_clips']} flagged"
        )

    lines.append("")
    name_w = max(12, max((_display_width(s["speaker"]) for s in report["speakers"]), default=12))
    lines.append(
        f"{_pad_right('Speaker', name_w)}  {'Lang':4s}  {'Clips':>5s}  {'Min':>6s}  {'Flag':>4s}  Top flags"
    )
    lines.append("-" * (name_w + 46))
    for sp in report["speakers"]:
        fc = ", ".join(
            f"{k}:{v}"
            for k, v in sorted(sp["flag_counts"].items(), key=lambda kv: (-kv[1], kv[0]))
        )
        lines.append(
            f"{_pad_right(sp['speaker'], name_w)}  {sp['language']:4s}  "
            f"{sp['clips']:5d}  {sp['duration_min']:6.1f}  {sp['flagged_clips']:4d}  {fc or '-'}"
        )

    if summary["flag_counts"]:
        lines.append("")
        lines.append("Flag summary:")
        for flag, cnt in summary["flag_counts"].items():
            lines.append(f"  {flag:16s} {cnt:4d}")

    clips = report["clips"]
    if top > 0 and clips:
        shown = clips[:top]
        lines.append("")
        lines.append(f"Top {len(shown)} priority clips (of {len(clips)} flagged):")
        for c in shown:
            snippet = c["text"].replace("\n", " ")
            if len(snippet) > 90:
                snippet = snippet[:87] + "..."
            flags_str = ",".join(c["flags"])
            lines.append(
                f"  [p={c['priority']}] {c['speaker']}/{c['clip_id']} "
                f"({c['language']}, {c['duration']:.2f}s, cps={c['cps']:.1f}) "
                f"[{flags_str}] {snippet}"
            )

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit speaker manifests and flag suspicious clips for review priority."
    )
    parser.add_argument(
        "dataset_root",
        nargs="?",
        default=None,
        help=f"Dataset root containing */manifest.jsonl (default: {DEFAULT_DATASET_DIR})",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"Dataset root containing */manifest.jsonl (default: {DEFAULT_DATASET_DIR})",
    )
    parser.add_argument(
        "--speakers",
        nargs="+",
        default=None,
        help="Filter to specific speaker(s), space or comma separated.",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Write machine-readable per-clip flags and summary JSON to this path.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=25,
        help="Number of top-priority flagged clips to print (default: 25, 0 to hide).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dataset_dir = Path(args.dataset_root) if args.dataset_root else args.dataset_dir
    speakers = parse_speakers(args.speakers)

    try:
        report = audit_dataset(dataset_dir=dataset_dir, speakers=speakers or None)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(format_report(report, top=args.top))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote audit JSON: {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
