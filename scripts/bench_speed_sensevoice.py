"""Benchmark (Exp 16): per-clip SenseVoice inference time, same protocol as scripts/bench_whisperx.py.

Clips are read into memory before timing and fed one at a time; writes a pred jsonl with a `sec` field per clip.
usage: python3 scripts/bench_speed_sensevoice.py <val.jsonl> <out_pred.jsonl> --model checkpoints/eval-exp13-avg3 [--device cpu --threads 8]
"""
import argparse, json, time, wave
import numpy as np
from funasr import AutoModel

ap = argparse.ArgumentParser()
ap.add_argument("val")
ap.add_argument("out")
ap.add_argument("--model", required=True)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--threads", type=int, default=8)
args = ap.parse_args()

model = AutoModel(model=args.model, trust_remote_code=True, device=args.device, ncpu=args.threads, disable_update=True)
rows = [json.loads(l) for l in open(args.val)]
with open(args.out, "w") as fh:
    for r in rows:
        lang = r["text_language"].strip("<|>")
        with wave.open(r["source"]) as w:
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        t = time.time()
        res = model.generate(input=a, cache={}, language=lang, use_itn=True, batch_size_s=60, disable_pbar=True)
        fh.write(json.dumps({"key": r["key"], "speaker": r["key"].split("__")[0], "language": lang, "source": r["source"],
                             "ref": r["target"], "hyp": res[0]["text"], "sec": round(time.time() - t, 3)}, ensure_ascii=False) + "\n")
