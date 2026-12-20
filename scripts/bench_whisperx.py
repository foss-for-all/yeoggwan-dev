"""Benchmark (Exp 14): WhisperX large-v3 per clip, language from val.jsonl (same as the SenseVoice eval).

Writes a pred jsonl that `eval_sensevoice.py --rescore` can score. Needs a GPU and `pip install whisperx` (separate venv).
usage: python3 scripts/bench_whisperx.py data/sensevoice/val.jsonl results/exp14_whisperx_pred.jsonl
"""
import json, sys, time, wave
import numpy as np, whisperx
val, out = sys.argv[1], sys.argv[2]
model = whisperx.load_model("large-v3", "cuda", compute_type="float16")
rows = [json.loads(l) for l in open(val)]
t0 = time.time()
with open(out, "w") as fh:
    for r in rows:
        lang = r["text_language"].strip("<|>")
        with wave.open(r["source"]) as w:  # server has no ffmpeg; clips are 16 kHz mono PCM
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        t = time.time()
        res = model.transcribe(a, batch_size=16, language=lang)
        hyp = " ".join(s["text"].strip() for s in res["segments"])
        fh.write(json.dumps({"key": r["key"], "speaker": r["key"].split("__")[0], "language": lang, "source": r["source"],
                             "ref": r["target"], "hyp": hyp, "sec": round(time.time() - t, 3)}, ensure_ascii=False) + "\n")
print(f"done {len(rows)} clips in {time.time()-t0:.0f}s")
