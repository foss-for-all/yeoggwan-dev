#!/usr/bin/env python3
"""Web UI for listening to clips and correcting manifest.jsonl transcripts in place.

Usage:
  docker compose up                       # http://localhost:8000
  python3 review_app/server.py --dataset-dir data/f4a-conf-2025-dataset --port 8000

Saving a clip rewrites only that line of <speaker>/manifest.jsonl:
  - text:      corrected transcript (NFC, single line)
  - auto_text: first-pass transcript, kept on the first save
  - reviewed:  true
  - exclude:   true when the clip should be dropped (export_sensevoice.py skips it)
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import unicodedata
from urllib.parse import unquote, urlparse

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
CLIP_ID_RE = re.compile(r"^[0-9]+(?:_[0-9]+)?$")
CHUNK = 256 * 1024

# rules.py and docs/ live at the repo root (next to server.py in the Docker image).
for candidate in (APP_DIR, APP_DIR.parent):
    if (candidate / "rules.py").is_file():
        sys.path.insert(0, str(candidate))
        break
GUIDELINES = Path(os.environ["GUIDELINES_PATH"]) if os.environ.get("GUIDELINES_PATH") else next(
    (p for p in (d / "docs" / "transcription_guidelines.md" for d in (APP_DIR, APP_DIR.parent)) if p.is_file()),
    None,
)
try:
    import rules
except ImportError:  # suggestions are optional
    rules = None

_write_lock = threading.Lock()
_glossary_cache: dict[str, object] = {"mtime": None, "replacements": None}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def clean_text(text: str) -> str:
    return " ".join(nfc(text).split())


def glossary_path() -> Path:
    return Path(os.environ.get("GLOSSARY_PATH") or rules.DEFAULT_GLOSSARY_PATH)


def replacements() -> dict[str, str] | None:
    if rules is None:
        return None
    path = glossary_path()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    if _glossary_cache["mtime"] != mtime:
        _glossary_cache["replacements"] = rules.load_replacements(path)
        _glossary_cache["mtime"] = mtime
    return _glossary_cache["replacements"]  # type: ignore[return-value]


def suggestion(text: str, lang: str) -> tuple[str | None, list[str]]:
    if rules is None:
        return None, []
    repl = replacements()
    suggested = rules.apply_rules(text, lang=lang, replacements=repl)
    issues = rules.find_violations(text, replacements=repl, lang=lang)
    return (suggested if suggested != text else None), issues


def glossary() -> list[dict]:
    if rules is None:
        return []
    exceptions = rules.load_exceptions(glossary_path())
    return [
        {"preferred": pref, "variants": bads, "note": note, "exceptions": exceptions.get(pref, [])}
        for pref, bads, note in rules.load_glossary(glossary_path())
    ]


def guidelines() -> str:
    return GUIDELINES.read_text(encoding="utf-8") if GUIDELINES and GUIDELINES.is_file() else ""


class Dataset:
    def __init__(self, root: Path):
        self.root = root

    def speakers(self) -> list[str]:
        return sorted(
            nfc(p.name) for p in self.root.iterdir() if (p / "manifest.jsonl").is_file()
        )

    def speaker_dir(self, speaker: str) -> Path:
        speaker = nfc(speaker)
        if speaker not in self.speakers():
            raise KeyError(speaker)
        return self.root / speaker

    def read_manifest(self, speaker: str) -> list[dict]:
        path = self.speaker_dir(speaker) / "manifest.jsonl"
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def write_manifest(self, speaker: str, rows: list[dict]) -> None:
        path = self.speaker_dir(speaker) / "manifest.jsonl"
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".manifest.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, path.stat().st_mode & 0o777)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @staticmethod
    def clip_id(row: dict) -> str:
        return Path(str(row.get("audio", ""))).stem

    def summary(self) -> list[dict]:
        out = []
        for name in self.speakers():
            rows = self.read_manifest(name)
            out.append(
                {
                    "name": name,
                    "language": str(rows[0].get("language") or "ko") if rows else "ko",
                    "total": len(rows),
                    "reviewed": sum(1 for r in rows if r.get("reviewed")),
                    "excluded": sum(1 for r in rows if r.get("exclude")),
                }
            )
        return out

    def clip_view(self, row: dict) -> dict:
        lang = str(row.get("language") or "ko").strip().lower() or "ko"
        text = str(row.get("text", ""))
        suggested, issues = suggestion(text, lang)
        return {
            "clip_id": self.clip_id(row),
            "text": text,
            "auto_text": str(row.get("auto_text", text)),
            "duration": row.get("duration"),
            "language": lang,
            "reviewed": bool(row.get("reviewed")),
            "exclude": bool(row.get("exclude")),
            "suggestion": suggested,
            "issues": issues,
        }

    def clips(self, speaker: str) -> list[dict]:
        return [self.clip_view(r) for r in self.read_manifest(speaker)]

    def update(self, speaker: str, clip_id: str, payload: dict) -> dict:
        with _write_lock:
            rows = self.read_manifest(speaker)
            for row in rows:
                if self.clip_id(row) == clip_id:
                    break
            else:
                raise KeyError(clip_id)
            if "text" in payload:
                text = clean_text(str(payload["text"]))
                if not text and not payload.get("exclude", row.get("exclude")):
                    raise ValueError("빈 문장은 제외 처리할 때만 저장할 수 있습니다.")
                row.setdefault("auto_text", row.get("text", ""))
                row["text"] = text
            if "exclude" in payload:
                if payload["exclude"]:
                    row["exclude"] = True
                else:
                    row.pop("exclude", None)
            if "reviewed" in payload:
                if payload["reviewed"]:
                    row["reviewed"] = True
                else:
                    row.pop("reviewed", None)
            self.write_manifest(speaker, rows)
            return self.clip_view(row)

    def audio_path(self, speaker: str, clip_id: str) -> Path:
        if not CLIP_ID_RE.match(clip_id):
            raise KeyError(clip_id)
        path = self.speaker_dir(speaker) / "clips" / f"{clip_id}.wav"
        if not path.is_file():
            raise KeyError(clip_id)
        return path


class Handler(SimpleHTTPRequestHandler):
    dataset: Dataset

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, fmt, *args):
        if os.environ.get("REVIEW_ACCESS_LOG"):
            super().log_message(fmt, *args)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def parts(self) -> list[str]:
        return [nfc(unquote(p)) for p in urlparse(self.path).path.split("/") if p]

    def send_json(self, data, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_error_json(self, status: HTTPStatus, message: str) -> None:
        self.send_json({"error": message}, status)

    def do_GET(self):
        parts = self.parts()
        try:
            if parts == ["api", "glossary"]:
                return self.send_json(glossary())
            if parts == ["api", "guidelines"]:
                return self.send_json({"markdown": guidelines()})
            if parts == ["api", "speakers"]:
                return self.send_json(self.dataset.summary())
            if len(parts) == 4 and parts[:2] == ["api", "speakers"] and parts[3] == "clips":
                return self.send_json(self.dataset.clips(parts[2]))
            if len(parts) == 3 and parts[0] == "audio" and parts[2].endswith(".wav"):
                return self.send_audio(self.dataset.audio_path(parts[1], parts[2][:-4]))
        except KeyError as e:
            return self.send_error_json(HTTPStatus.NOT_FOUND, f"not found: {e}")
        if parts and parts[0] in ("api", "audio"):
            return self.send_error_json(HTTPStatus.NOT_FOUND, "not found")
        return super().do_GET()

    def do_PUT(self):
        parts = self.parts()
        if not (len(parts) == 5 and parts[:2] == ["api", "speakers"] and parts[3] == "clips"):
            return self.send_error_json(HTTPStatus.NOT_FOUND, "not found")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("JSON object required")
            return self.send_json(self.dataset.update(parts[2], parts[4], payload))
        except KeyError as e:
            return self.send_error_json(HTTPStatus.NOT_FOUND, f"not found: {e}")
        except ValueError as e:
            return self.send_error_json(HTTPStatus.BAD_REQUEST, str(e))

    def send_audio(self, path: Path) -> None:
        size = path.stat().st_size
        start, end = 0, size - 1
        status = HTTPStatus.OK
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(size - int(m.group(2)), 0)
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT
        self.send_response(status)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            remaining = end - start + 1
            try:
                while remaining > 0:
                    chunk = f.read(min(CHUNK, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(os.environ.get("DATASET_DIR", "data/f4a-conf-2025-dataset")),
    )
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    if not args.dataset_dir.is_dir():
        parser.error(f"dataset dir not found: {args.dataset_dir}")
    Handler.dataset = Dataset(args.dataset_dir.resolve())
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving {args.dataset_dir} on http://{args.host}:{args.port}", flush=True)
    if rules is None:
        print("rules.py not found: rule suggestions disabled", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
