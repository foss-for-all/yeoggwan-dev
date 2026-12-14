"""Transcription guideline v1 normalizer, violation checker, and glossary loader.

Implements docs/transcription_guidelines.md v1:
  - NFC normalization
  - Strip quotes, brackets, ellipses, and stray dashes while keeping English
    contractions (don't) and technical hyphens/dots (RISC-V, llama.cpp, Apache-2.0)
  - Convert exclamation marks to periods
  - Remove standalone fillers (ko: 음/어, en: uh/um/uhm/erm/hmm) and short immediate stutters
  - Apply glossary.csv replacements longest-first with safe boundaries, leaving
    the words in the 예외 column untouched (메타데이터 stays when 메타 -> Meta)
  - Attach units to Arabic numerals (10 GB -> 10GB, 3 개 -> 3개, 2026 년 -> 2026년)
  - Clean punctuation spacing
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

DEFAULT_GLOSSARY_PATH = Path(__file__).resolve().parent / "glossary.csv"
KNOWN_AUDIO_PREFIXES = ("/home/elicer/yeoggwan-dev",)
DATASET_MARKER = "data/f4a-conf-2025-dataset/"

FILLER_KO = frozenset({"음", "어"})
FILLER_EN = frozenset({"uh", "um", "uhm", "erm", "hmm"})
# Consecutive English words that are frequently grammatical rather than stutters.
EN_KEEP_REPEAT = frozenset({"you", "that", "had"})

_ELLIPSIS_RE = re.compile(r"\u2026|\.{2,}")
_DASH_RE = re.compile(r"[\u2013\u2014]|(?<!\S)-(?!\S)")
_DOUBLE_QUOTE_RE = re.compile(r'["\u201c\u201d\u00ab\u00bb\u300c\u300d\u300e\u300f]')
_CURLY_CONTRACTION_RE = re.compile(r"(?<=[A-Za-z])\u2019(?=[A-Za-z])")
_STRAY_SINGLE_QUOTE_RE = re.compile(r"(?<![A-Za-z])['\u2018\u2019]|['\u2018\u2019](?![A-Za-z])")
_CLOSING_BRACKET_ATTACH_RE = re.compile(r"[\])>}\u3011\u300b\u3009](?=[\uac00-\ud7a3.,?])")
_BRACKET_RE = re.compile(r"[\[\]()<>{}\u3010\u3011\u300a\u300b\u3008\u3009]")
_EXCL_QUEST_RE = re.compile(r"[!?]*\?[!?]*")
_EXCL_RE = re.compile(r"\.?!+\.?")

_FORBIDDEN_PUNCT_RE = re.compile(
    r"\u2026|\.{2,}|[\u2013\u2014]|(?<!\S)-(?!\S)"
    r'|["\u201c\u201d\u00ab\u00bb\u300c\u300d\u300e\u300f]'
    r"|[\u2018\u2019]"
    r"|(?<![A-Za-z])'|'(?![A-Za-z])"
    r"|[\[\]()<>{}\u3010\u3011\u300a\u300b\u3008\u3009]"
    r"|!"
)

_ASCII_UNIT_RE = re.compile(
    r"(\d)\s+(GiB|MiB|KiB|TiB|GB|MB|KB|TB|GHz|MHz|kHz|Hz|ms|us|ns|s)(?![A-Za-z0-9_])"
)
_PERCENT_UNIT_RE = re.compile(r"(\d)\s+(%)")
_KO_UNIT_RE = re.compile(
    r"(\d)\s+(개|명|번|장|대|초|분|시간|일|월|년|배|점|줄|원|위|등|차|층|회|건|비트|바이트)"
    r"(?=(?:$|[^가-힣A-Za-z0-9_]|"
    r"(?:은|는|이|가|을|를|의|에|에서|에게|로|으로|도|만|와|과|랑|이랑|"
    r"씩|쯤|간|째|차|부터|까지|보다|처럼|마다|이나|나|이다|입니다|이에요|예요|짜리|정도)"
    r"(?![가-힣])))"
)

_PUNCT_SPACE_RE = re.compile(r"\s+([,?]|(?:\.(?![A-Za-z0-9_])))")
_MULTI_COMMA_RE = re.compile(r"(?:,\s*){2,}")
_COMMA_BEFORE_END_RE = re.compile(r",\s*(\?|\.(?![A-Za-z0-9_]))")
_LEADING_COMMA_RE = re.compile(r"^\s*,\s*")

_ASCII_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_]")
_KO_OR_ASCII_WORD_CHAR_RE = re.compile(r"[가-힣A-Za-z0-9_]")


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def load_glossary(csv_path: Path | str | None = DEFAULT_GLOSSARY_PATH) -> list[tuple[str, list[str], str]]:
    """Load glossary.csv rows as (preferred, [deprecated_variants], note)."""
    if csv_path is None:
        return []
    path = Path(csv_path)
    if not path.exists():
        return []

    entries: list[tuple[str, list[str], str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pref = normalize_nfc((row.get("선호표기") or row.get("preferred") or "").strip())
            raw_bad = row.get("비선호표기") or row.get("deprecated") or ""
            note = normalize_nfc((row.get("비고") or row.get("note") or "").strip())
            bads = [normalize_nfc(b.strip()) for b in raw_bad.split(",") if b.strip()]
            if pref:
                entries.append((pref, bads, note))
    return entries


def load_exceptions(csv_path: Path | str | None = DEFAULT_GLOSSARY_PATH) -> dict[str, list[str]]:
    """Load the 예외 column as {preferred: [words that must not be replaced]}."""
    if csv_path is None or not Path(csv_path).exists():
        return {}
    out: dict[str, list[str]] = {}
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            pref = normalize_nfc((row.get("선호표기") or row.get("preferred") or "").strip())
            raw = row.get("예외") or row.get("exceptions") or ""
            words = [normalize_nfc(w.strip()) for w in raw.split(",") if w.strip()]
            if pref and words:
                out[pref] = words
    return out


def load_replacements(csv_path: Path | str | None = DEFAULT_GLOSSARY_PATH) -> dict[str, str]:
    """Build {deprecated: preferred} sorted longest-first from glossary.csv.

    Exception words map to themselves. Because matching is longest-first, a
    longer exception such as 메타데이터 wins over the variant 메타 and is kept as is.
    """
    pairs: dict[str, str] = {}
    for pref, bads, _ in load_glossary(csv_path):
        for bad in bads:
            if bad and bad != pref and bad not in pairs:
                pairs[bad] = pref
    for words in load_exceptions(csv_path).values():
        for word in words:
            pairs.setdefault(word, word)
    return dict(sorted(pairs.items(), key=lambda kv: (-len(kv[0]), kv[0])))


def _term_pattern(bad: str) -> str:
    escaped = re.escape(bad)
    if bad.isascii():
        # Use ASCII word boundaries so Hangul particles ("K8s를") still match.
        left = r"(?<![A-Za-z0-9_])" if _ASCII_WORD_CHAR_RE.match(bad[0]) else ""
        right = r"(?![A-Za-z0-9_])" if _ASCII_WORD_CHAR_RE.match(bad[-1]) else ""
        return f"{left}{escaped}{right}"

    # Hangul terms disallow left-attached word chars (avoid "트러스트" -> "트Rust")
    # while allowing right-attached Korean particles ("쿠버네티스를" -> "Kubernetes를").
    left = r"(?<![가-힣A-Za-z0-9_])" if _KO_OR_ASCII_WORD_CHAR_RE.match(bad[0]) else ""
    right = r"(?![A-Za-z0-9_])" if _ASCII_WORD_CHAR_RE.match(bad[-1]) else ""
    return f"{left}{escaped}{right}"


@lru_cache(maxsize=32)
def _compile_replacements_cached(items: tuple[tuple[str, str], ...]) -> tuple[re.Pattern[str], dict[str, str]]:
    ordered = sorted(items, key=lambda kv: (-len(kv[0]), kv[0]))
    lookup = dict(ordered)
    pattern = re.compile("|".join(_term_pattern(bad) for bad, _ in ordered))
    return pattern, lookup


def _compile_replacements(
    replacements: dict[str, str] | None,
) -> tuple[re.Pattern[str], dict[str, str]] | None:
    if not replacements:
        return None
    normalized = tuple((normalize_nfc(k), normalize_nfc(v)) for k, v in replacements.items() if k)
    if all(k == v for k, v in normalized):
        return None
    return _compile_replacements_cached(normalized)


def _replace_glossary(text: str, replacements: dict[str, str] | None) -> str:
    compiled = _compile_replacements(replacements)
    if compiled is None:
        return text
    pattern, lookup = compiled
    return pattern.sub(lambda m: lookup[m.group(0)], text)


def _strip_fillers_and_stutters(text: str, lang: str) -> str:
    fillers = FILLER_KO if lang == "ko" else FILLER_EN
    cleaned: list[str] = []
    for word in text.split():
        bare = word.strip(".,").lower()
        if bare in fillers:
            continue

        if cleaned:
            prev = cleaned[-1]
            if not prev.endswith((".", "?")):
                prev_core = prev.rstrip(",").lower()
                cur_bare = word.rstrip(".,?").lower()
                if (
                    prev_core == cur_bare
                    and cur_bare
                    and len(cur_bare) <= 3
                    and not cur_bare.isdigit()
                    and not (lang == "en" and cur_bare in EN_KEEP_REPEAT)
                ):
                    # Keep the latest token so "I, I, I." collapses to "I.".
                    cleaned[-1] = word
                    continue
        cleaned.append(word)
    return " ".join(cleaned)


def apply_rules(
    text: str,
    lang: str = "ko",
    replacements: dict[str, str] | None = None,
) -> str:
    """Apply transcription guideline v1 normalization and optional glossary replacements."""
    text = normalize_nfc(text).strip()
    if not text:
        return ""

    # 1. Strip ellipses, stray dashes, quotes, brackets; map ! to period.
    text = _ELLIPSIS_RE.sub(" ", text)
    text = _DASH_RE.sub(" ", text)
    text = _EXCL_QUEST_RE.sub("?", text)
    text = _EXCL_RE.sub(".", text)
    text = _CURLY_CONTRACTION_RE.sub("'", text)
    text = _DOUBLE_QUOTE_RE.sub("", text)
    text = _STRAY_SINGLE_QUOTE_RE.sub("", text)
    text = _CLOSING_BRACKET_ATTACH_RE.sub("", text)
    text = _BRACKET_RE.sub(" ", text)

    # 2. Remove standalone fillers and short immediate word stutters.
    text = _strip_fillers_and_stutters(text, lang=lang)

    # 3. Apply glossary replacements longest-first in a single pass.
    text = _replace_glossary(text, replacements)

    # 4. Attach units to preceding Arabic numerals.
    text = _ASCII_UNIT_RE.sub(r"\1\2", text)
    text = _PERCENT_UNIT_RE.sub(r"\1\2", text)
    text = _KO_UNIT_RE.sub(r"\1\2", text)

    # 5. Clean punctuation spacing and collapse whitespace.
    text = _PUNCT_SPACE_RE.sub(r"\1", text)
    text = _MULTI_COMMA_RE.sub(", ", text)
    text = _COMMA_BEFORE_END_RE.sub(r"\1", text)
    text = _LEADING_COMMA_RE.sub("", text)
    text = " ".join(text.split())
    return text


def find_violations(
    text: str,
    replacements: dict[str, str] | None = None,
    lang: str | None = None,
) -> list[str]:
    """Return guideline v1 violation tags found in text."""
    issues: list[str] = []
    if not text or not text.strip():
        return ["empty_text"]

    if normalize_nfc(text) != text:
        issues.append("non_nfc")

    nfc_text = normalize_nfc(text)

    compiled = _compile_replacements(replacements)
    if compiled is not None:
        pattern, lookup = compiled
        seen_glossary: set[tuple[str, str]] = set()
        for match in pattern.finditer(nfc_text):
            bad = match.group(0)
            pref = lookup[bad]
            if bad == pref:  # exception word, protected from replacement
                continue
            pair = (bad, pref)
            if pair not in seen_glossary:
                seen_glossary.add(pair)
                issues.append(f"glossary:{bad}->{pref}")

    if _FORBIDDEN_PUNCT_RE.search(nfc_text):
        issues.append("forbidden_punct")

    if (
        _ASCII_UNIT_RE.search(nfc_text)
        or _PERCENT_UNIT_RE.search(nfc_text)
        or _KO_UNIT_RE.search(nfc_text)
    ):
        issues.append("unit_spacing")

    fillers = FILLER_KO if lang == "ko" else FILLER_EN if lang == "en" else (FILLER_KO | FILLER_EN)
    seen_fillers: set[str] = set()
    for word in nfc_text.split():
        bare = word.strip(".,\u2026").lower()
        if bare in fillers and bare not in seen_fillers:
            seen_fillers.add(bare)
            issues.append(f"filler:{bare}")

    if _PUNCT_SPACE_RE.search(nfc_text):
        issues.append("punct_spacing")

    return issues


def remap_audio_path(path: str, repo_root: Path | str | None = None) -> str:
    """Turn /home/elicer/yeoggwan-dev/... into a portable relative or remapped path."""
    norm = normalize_nfc(path.strip()).replace("\\", "/")
    if not norm:
        return ""

    rel: str | None = None
    for prefix in KNOWN_AUDIO_PREFIXES:
        clean_prefix = prefix.rstrip("/")
        if norm == clean_prefix:
            rel = ""
            break
        if norm.startswith(clean_prefix + "/"):
            rel = norm[len(clean_prefix) + 1 :]
            break

    if rel is None:
        if not norm.startswith("/"):
            rel = norm
            while rel.startswith("./"):
                rel = rel[2:]
        elif f"/{DATASET_MARKER}" in norm:
            rel = DATASET_MARKER + norm.split(f"/{DATASET_MARKER}", 1)[1]
        elif "/data/" in norm:
            rel = "data/" + norm.split("/data/", 1)[1]

    if rel is None:
        # Unrecognized external absolute path; leave unchanged.
        return norm

    if repo_root is None or str(repo_root).strip() == "":
        return rel

    root_str = normalize_nfc(str(repo_root)).replace("\\", "/").rstrip("/")
    if not root_str or root_str == ".":
        return rel
    return f"{root_str}/{rel}" if rel else root_str
