"""Benchmark (Exp 19): Qwen3-ASR per clip, language from val.jsonl (same as the SenseVoice eval).
Writes a pred jsonl that `eval_sensevoice.py --rescore` can score. Needs a GPU and `pip install qwen-asr` (separate venv).
usage: python3 scripts/bench_qwen3asr.py data/sensevoice/val.jsonl results/exp19_qwen17_pred.jsonl [--model Qwen/Qwen3-ASR-0.6B]
"""
import argparse, json, time, wave
import numpy as np
import torch
from qwen_asr import Qwen3ASRModel

ap = argparse.ArgumentParser()
ap.add_argument("val")
ap.add_argument("out")
ap.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
args = ap.parse_args()
# model card evaluation settings: bf16, greedy; clips are <=20 s so 256 new tokens is enough
model = Qwen3ASRModel.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0",
                                      max_inference_batch_size=1, max_new_tokens=256)
LANG = {"ko": "Korean", "en": "English"}
rows = [json.loads(l) for l in open(args.val)]
t0 = time.time()
with open(args.out, "w") as fh:
    for r in rows:
        lang = r["text_language"].strip("<|>")
        with wave.open(r["source"]) as w:  # server has no ffmpeg; clips are 16 kHz mono PCM
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        t = time.time()
        hyp = model.transcribe(audio=(a, 16000), language=LANG[lang])[0].text
        fh.write(json.dumps({"key": r["key"], "speaker": r["key"].split("__")[0], "language": lang, "source": r["source"],
                             "ref": r["target"], "hyp": hyp, "sec": round(time.time() - t, 3)}, ensure_ascii=False) + "\n")
print(f"done {len(rows)} clips in {time.time()-t0:.0f}s")
