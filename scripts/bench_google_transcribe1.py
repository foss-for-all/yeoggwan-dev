"""Benchmark (Exp 14): Google Transcribe 1 (API model gemini-transcribe-1) per clip.

Language hint from val.jsonl, no transcription rules or glossary. Resumes: clips already in the output are skipped.
usage: GEMINI_API_KEY=... python3 scripts/bench_google_transcribe1.py data/sensevoice/val.jsonl out_pred.jsonl [limit]
"""
import base64, json, os, sys, time, urllib.request, urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
val, out = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-transcribe-1:generateContent?key=" + os.environ["GEMINI_API_KEY"]
REPO = str(Path(__file__).resolve().parent.parent)  # val.jsonl stores server paths
LANG = {"ko": "Korean", "en": "English"}
rows = [json.loads(l) for l in open(val)]
done = {json.loads(l)["key"] for l in open(out)} if os.path.exists(out) else set()
rows = [r for r in rows if r["key"] not in done][: limit or None]

def call(r):
    lang = r["text_language"].strip("<|>")
    body = {"contents": [{"parts": [
        {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(open(r["source"].replace("/home/elicer/yeoggwan-dev", REPO), "rb").read()).decode()}},
        {"text": f"Transcribe this {LANG[lang]} audio verbatim."}]}]}
    for attempt in range(8):
        t = time.time()
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=120))
            hyp = "".join(p.get("text", "") for p in d["candidates"][0]["content"].get("parts", [])).strip()
            return {"key": r["key"], "speaker": r["key"].split("__")[0], "language": lang, "source": r["source"],
                    "ref": r["target"], "hyp": hyp, "sec": round(time.time() - t, 3)}
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code in (429, 500, 503) and attempt < 7: time.sleep(30 * (attempt + 1)); continue
            raise RuntimeError(f"{r['key']} HTTP {e.code}: {msg}")

with open(out, "a") as fh, ThreadPoolExecutor(2) as ex:
    for rec in ex.map(call, rows):
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
print("ok", len(rows))
