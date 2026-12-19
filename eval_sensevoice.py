#!/usr/bin/env python3
"""Evaluate a SenseVoice model on a SenseVoice JSONL validation set (CER/WER)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

from rules import apply_rules, load_replacements

DEFAULT_MODEL = "iic/SenseVoiceSmall"
DEFAULT_VAL_JSONL = Path("data/sensevoice/val.jsonl")

_TAG_RE = re.compile(r"<\|[^|]*\|>")
_PUNCT_RE = re.compile(r"[^\w\s]|_")


def strip_tags(text: str) -> str:
    """Remove SenseVoice special tokens such as <|ko|>, <|NEUTRAL|>, <|Speech|>, <|withitn|>."""
    return _TAG_RE.sub(" ", text)


def normalize_text(text: str, ignore_words: frozenset[str] = frozenset()) -> str:
    """Strip SenseVoice tags, normalize to NFC, lowercase, strip punctuation, drop ignore_words."""
    cleaned = strip_tags(text)
    cleaned = unicodedata.normalize("NFC", cleaned).lower()
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    return " ".join(w for w in cleaned.split() if w not in ignore_words)


def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    """Compute Levenshtein edit distance using O(min(|a|, |b|)) memory."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def char_errors(ref: str, hyp: str, ignore_words: frozenset[str] = frozenset()) -> tuple[int, int]:
    """Return (edit_distance, ref_char_count) on normalized text without spaces."""
    ref_chars = normalize_text(ref, ignore_words).replace(" ", "")
    hyp_chars = normalize_text(hyp, ignore_words).replace(" ", "")
    return levenshtein(ref_chars, hyp_chars), len(ref_chars)


def word_errors(ref: str, hyp: str, ignore_words: frozenset[str] = frozenset()) -> tuple[int, int]:
    """Return (edit_distance, ref_word_count) on whitespace-tokenized normalized text."""
    ref_words = normalize_text(ref, ignore_words).split()
    hyp_words = normalize_text(hyp, ignore_words).split()
    return levenshtein(ref_words, hyp_words), len(ref_words)


def _safe_rate(edits: int, total: int) -> float:
    if total == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / total


def cer(ref: str, hyp: str) -> float:
    """Character Error Rate as a ratio (0.0 for exact match)."""
    edits, total = char_errors(ref, hyp)
    return _safe_rate(edits, total)


def wer(ref: str, hyp: str) -> float:
    """Word Error Rate as a ratio (0.0 for exact match)."""
    edits, total = word_errors(ref, hyp)
    return _safe_rate(edits, total)


def extract_language(row: dict) -> str:
    tag = str(row.get("text_language", "")).strip()
    if tag.startswith("<|") and tag.endswith("|>"):
        lang = tag[2:-2].strip().lower()
        if lang:
            return lang
    return str(row.get("language") or "ko").strip().lower()


def infer_speaker(row: dict) -> str:
    if row.get("speaker"):
        return unicodedata.normalize("NFC", str(row["speaker"]).strip())
    key = str(row.get("key", ""))
    if "__" in key:
        return unicodedata.normalize("NFC", key.split("__", 1)[0])
    source = str(row.get("source", ""))
    if source:
        p = Path(source)
        if p.parent.name == "clips" and p.parent.parent.name:
            return unicodedata.normalize("NFC", p.parent.parent.name)
        if p.parent.name:
            return unicodedata.normalize("NFC", p.parent.name)
    return "unknown"


def load_postprocess(glossary: Path, train_jsonl: Path | None = None) -> dict[str, str]:
    """Glossary replacements for post-processing; with train_jsonl keep only terms seen in train targets.

    Filtering by train keeps the val set unseen: a glossary built while reading val transcripts
    would leak val answers into the score.
    """
    rep = load_replacements(glossary)
    if train_jsonl is None:
        return rep
    seen = " ".join(str(r.get("target", "")) for r in load_val_jsonl(train_jsonl)).lower()
    # Exception words map to themselves and must stay so shorter variants do not split them.
    return {bad: good for bad, good in rep.items() if bad == good or good.lower() in seen}


def score_record(
    row: dict,
    hyp: str,
    ignore_words: frozenset[str] = frozenset(),
    postprocess: dict[str, str] | None = None,
) -> dict:
    ref = str(row.get("target", ""))
    lang = extract_language(row)
    speaker = infer_speaker(row)
    hyp_raw = hyp
    if postprocess is not None:
        hyp = apply_rules(strip_tags(hyp), lang, postprocess)
    c_edits, c_len = char_errors(ref, hyp, ignore_words)
    w_edits, w_len = word_errors(ref, hyp, ignore_words)
    return {
        "key": str(row.get("key") or Path(str(row.get("source", ""))).stem),
        "speaker": speaker,
        "language": lang,
        "source": str(row.get("source", "")),
        "ref": ref,
        "hyp": hyp,
        "ref_norm": normalize_text(ref, ignore_words),
        "hyp_norm": normalize_text(hyp, ignore_words),
        "char_edits": c_edits,
        "ref_chars": c_len,
        "cer": round(_safe_rate(c_edits, c_len), 6),
        "word_edits": w_edits,
        "ref_words": w_len,
        "wer": round(_safe_rate(w_edits, w_len), 6),
        **({"hyp_raw": hyp_raw} if postprocess is not None else {}),
    }


def _summarize_bucket(items: list[dict], include_wer: bool = False) -> dict:
    c_edits = sum(r["char_edits"] for r in items)
    c_len = sum(r["ref_chars"] for r in items)
    out: dict = {
        "clips": len(items),
        "char_edits": c_edits,
        "ref_chars": c_len,
        "cer": round(_safe_rate(c_edits, c_len), 6),
    }
    if include_wer:
        w_edits = sum(r["word_edits"] for r in items)
        w_len = sum(r["ref_words"] for r in items)
        out["word_edits"] = w_edits
        out["ref_words"] = w_len
        out["wer"] = round(_safe_rate(w_edits, w_len), 6)
    return out


def aggregate_metrics(records: list[dict]) -> dict:
    """Compute micro-averaged overall, per-language, and per-speaker metrics."""
    by_lang_rows: dict[str, list[dict]] = defaultdict(list)
    by_spk_rows: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_lang_rows[rec["language"]].append(rec)
        by_spk_rows[rec["speaker"]].append(rec)

    by_language: dict[str, dict] = {}
    for lang in sorted(by_lang_rows):
        by_language[lang] = _summarize_bucket(by_lang_rows[lang], include_wer=(lang == "en"))

    by_speaker: dict[str, dict] = {}
    for spk in sorted(by_spk_rows):
        spk_rows = by_spk_rows[spk]
        langs = sorted({r["language"] for r in spk_rows})
        primary_lang = langs[0] if len(langs) == 1 else ",".join(langs)
        bucket = _summarize_bucket(spk_rows, include_wer=("en" in langs))
        by_speaker[spk] = {"language": primary_lang, **bucket}

    return {
        "overall": _summarize_bucket(records, include_wer=False),
        "by_language": by_language,
        "by_speaker": by_speaker,
    }


def _rate_delta(before: float, after: float) -> dict:
    delta = after - before
    rel_pct = (delta / before * 100.0) if before > 0 else 0.0
    return {
        "before": round(before, 6),
        "after": round(after, 6),
        "delta": round(delta, 6),
        "rel_pct": round(rel_pct, 2),
    }


def compare_summaries(baseline: dict, current: dict) -> dict:
    """Compute before/after CER (and WER when present) deltas against a baseline summary."""
    diff: dict = {
        "baseline_model": baseline.get("model", "baseline"),
        "current_model": current.get("model", "current"),
        "overall": {
            "cer": _rate_delta(baseline["overall"]["cer"], current["overall"]["cer"]),
        },
        "by_language": {},
        "by_speaker": {},
    }

    for lang, cur_m in current.get("by_language", {}).items():
        base_m = baseline.get("by_language", {}).get(lang)
        if not base_m:
            continue
        entry = {"cer": _rate_delta(base_m["cer"], cur_m["cer"])}
        if "wer" in base_m and "wer" in cur_m:
            entry["wer"] = _rate_delta(base_m["wer"], cur_m["wer"])
        diff["by_language"][lang] = entry

    for spk, cur_m in current.get("by_speaker", {}).items():
        base_m = baseline.get("by_speaker", {}).get(spk)
        if not base_m:
            continue
        entry = {"cer": _rate_delta(base_m["cer"], cur_m["cer"])}
        if "wer" in base_m and "wer" in cur_m:
            entry["wer"] = _rate_delta(base_m["wer"], cur_m["wer"])
        diff["by_speaker"][spk] = entry

    return diff


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100.0:.2f}%"


def _fmt_delta(d: dict) -> str:
    pp = d["delta"] * 100.0
    sign = "+" if pp >= 0 else ""
    rel_sign = "+" if d["rel_pct"] >= 0 else ""
    return (
        f"{_fmt_pct(d['before'])} -> {_fmt_pct(d['after'])} "
        f"({sign}{pp:.2f} pp, {rel_sign}{d['rel_pct']:.1f}% rel)"
    )


def format_report(summary: dict, comparison: dict | None = None) -> str:
    ov = summary["overall"]
    lines = [
        f"Model: {summary.get('model', 'unknown')}",
        f"Overall: CER={_fmt_pct(ov['cer'])} ({ov['char_edits']}/{ov['ref_chars']} chars, {ov['clips']} clips)",
    ]

    if summary.get("by_language"):
        lines.append("By language:")
        for lang, m in summary["by_language"].items():
            extra = f", WER={_fmt_pct(m['wer'])} ({m['word_edits']}/{m['ref_words']})" if "wer" in m else ""
            lines.append(
                f"  {lang:4s}: CER={_fmt_pct(m['cer'])} ({m['char_edits']}/{m['ref_chars']}){extra} [{m['clips']} clips]"
            )

    if summary.get("by_speaker"):
        lines.append("By speaker:")
        for spk, m in summary["by_speaker"].items():
            extra = f", WER={_fmt_pct(m['wer'])}" if "wer" in m else ""
            lines.append(
                f"  {spk} ({m['language']}): CER={_fmt_pct(m['cer'])}{extra} [{m['clips']} clips]"
            )

    if comparison is not None:
        lines.append(
            f"Comparison vs baseline ({comparison['baseline_model']} -> {comparison['current_model']}):"
        )
        lines.append(f"  overall CER: {_fmt_delta(comparison['overall']['cer'])}")
        for lang, d in comparison.get("by_language", {}).items():
            line = f"  lang {lang:4s} CER: {_fmt_delta(d['cer'])}"
            if "wer" in d:
                line += f" | WER: {_fmt_delta(d['wer'])}"
            lines.append(line)
        for spk, d in comparison.get("by_speaker", {}).items():
            line = f"  speaker {spk} CER: {_fmt_delta(d['cer'])}"
            if "wer" in d:
                line += f" | WER: {_fmt_delta(d['wer'])}"
            lines.append(line)

    return "\n".join(lines)


def load_val_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Validation JSONL not found: {path}")
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    if not rows:
        raise ValueError(f"Validation JSONL is empty: {path}")
    return rows


def evaluate_model(
    val_jsonl: Path,
    model_name_or_dir: str = DEFAULT_MODEL,
    device: str = "cuda:0",
    language_mode: str = "from-manifest",
    batch_size_s: int = 60,
    limit: int = 0,
    ignore_words: frozenset[str] = frozenset(),
    postprocess: dict[str, str] | None = None,
) -> tuple[dict, list[dict]]:
    rows = load_val_jsonl(val_jsonl)
    if limit > 0:
        rows = rows[:limit]

    missing = [str(r.get("source", "")) for r in rows if not Path(str(r.get("source", ""))).is_file()]
    if missing:
        sample = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"Missing {len(missing)} audio file(s) referenced in {val_jsonl} (first {min(5, len(missing))}: {sample})"
        )

    try:
        from funasr import AutoModel
    except ImportError as exc:
        raise RuntimeError(
            "funasr is not installed. Activate ~/stt-venv or run: pip install funasr modelscope"
        ) from exc

    model = AutoModel(
        model=model_name_or_dir,
        trust_remote_code=True,
        device=device,
        disable_update=True,
    )

    t0 = time.monotonic()
    records: list[dict] = []
    for row in rows:
        lang = extract_language(row) if language_mode == "from-manifest" else language_mode
        res = model.generate(
            input=row["source"],
            cache={},
            language=lang,
            use_itn=True,
            batch_size_s=batch_size_s,
        )
        raw_hyp = ""
        if isinstance(res, list) and res and isinstance(res[0], dict):
            raw_hyp = str(res[0].get("text", ""))
        records.append(score_record(row, raw_hyp, ignore_words, postprocess))

    elapsed_s = round(time.monotonic() - t0, 2)
    summary = {
        "model": model_name_or_dir,
        "val_jsonl": str(val_jsonl),
        "elapsed_s": elapsed_s,
        **aggregate_metrics(records),
    }
    return summary, records


def rescore_predictions(
    pred_jsonl: Path,
    ignore_words: frozenset[str] = frozenset(),
    postprocess: dict[str, str] | None = None,
) -> tuple[dict, list[dict]]:
    """Re-score a saved --predictions-jsonl file without running the model."""
    preds = load_val_jsonl(pred_jsonl)
    records = [
        score_record(
            {"key": p["key"], "speaker": p["speaker"], "language": p["language"],
             "source": p.get("source", ""), "target": p["ref"]},
            p.get("hyp_raw", p["hyp"]),
            ignore_words,
            postprocess,
        )
        for p in preds
    ]
    return {"model": f"rescore:{pred_jsonl}", "val_jsonl": str(pred_jsonl), **aggregate_metrics(records)}, records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate a SenseVoice model against a FunASR SenseVoice val.jsonl."
    )
    ap.add_argument(
        "val_jsonl",
        nargs="?",
        type=Path,
        default=DEFAULT_VAL_JSONL,
        help=f"Path to SenseVoice val.jsonl (default: {DEFAULT_VAL_JSONL}).",
    )
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"ModelScope ID or local fine-tuned checkpoint dir (default: {DEFAULT_MODEL}).",
    )
    ap.add_argument(
        "--device",
        default="cuda:0",
        help="Inference device passed to FunASR AutoModel (default: cuda:0).",
    )
    ap.add_argument(
        "--language",
        choices=("from-manifest", "auto", "ko", "en"),
        default="from-manifest",
        help="Decode language passed to SenseVoice (default: from-manifest).",
    )
    ap.add_argument(
        "--batch-size-s",
        type=int,
        default=60,
        help="Dynamic batch size in seconds for FunASR generate (default: 60).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N clips when > 0.",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Write evaluation summary JSON to this path.",
    )
    ap.add_argument(
        "--predictions-jsonl",
        type=Path,
        default=None,
        help="Write per-clip predictions and errors as JSONL to this path.",
    )
    ap.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Baseline --out-json file to print before/after CER delta.",
    )
    ap.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="Re-score this saved --predictions-jsonl file instead of running the model.",
    )
    ap.add_argument(
        "--ignore-words",
        nargs="+",
        default=[],
        help="Whole words removed from both ref and hyp before scoring (e.g. fillers: 이제 뭐 막).",
    )
    ap.add_argument(
        "--postprocess-glossary",
        type=Path,
        default=None,
        help="Apply rules.apply_rules with this glossary CSV to each hypothesis before scoring.",
    )
    ap.add_argument(
        "--glossary-train-jsonl",
        type=Path,
        default=None,
        help="Keep only glossary terms whose preferred form appears in this train JSONL (no val leakage).",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        baseline = None
        if args.compare is not None:
            if not args.compare.is_file():
                raise FileNotFoundError(f"Baseline summary JSON not found: {args.compare}")
            baseline = json.loads(args.compare.read_text(encoding="utf-8"))

        ignore = frozenset(unicodedata.normalize("NFC", w).lower() for w in args.ignore_words)
        post = None
        if args.postprocess_glossary is not None:
            post = load_postprocess(args.postprocess_glossary, args.glossary_train_jsonl)
        if args.rescore is not None:
            summary, records = rescore_predictions(args.rescore, ignore, post)
        else:
            summary, records = evaluate_model(
                val_jsonl=args.val_jsonl,
                model_name_or_dir=args.model,
                device=args.device,
                language_mode=args.language,
                batch_size_s=args.batch_size_s,
                limit=args.limit,
                ignore_words=ignore,
                postprocess=post,
            )
        if ignore:
            summary["ignore_words"] = sorted(ignore)
        if post is not None:
            summary["postprocess_glossary"] = str(args.postprocess_glossary)
            summary["glossary_train_jsonl"] = str(args.glossary_train_jsonl or "")
            summary["glossary_entries"] = len(post)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    comparison = compare_summaries(baseline, summary) if baseline is not None else None
    if comparison is not None:
        summary["comparison"] = comparison

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.predictions_jsonl is not None:
        args.predictions_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_jsonl.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(format_report(summary, comparison=comparison))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
