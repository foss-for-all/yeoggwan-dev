"""Benchmark (Exp 14-16): WhisperX large-v3 per clip, language from val.jsonl (same as the SenseVoice eval).

Writes a pred jsonl that `eval_sensevoice.py --rescore` can score. Needs a GPU and `pip install whisperx` (separate venv).
usage: python3 scripts/bench_whisperx.py data/sensevoice/val.jsonl results/exp14_whisperx_pred.jsonl
       [--no-vad | --vad-onset 0.3 --vad-offset 0.2]
"""
import argparse, json, time, wave
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("val")
ap.add_argument("out")
ap.add_argument("--no-vad", action="store_true", help="skip VAD: run the same large-v3 weights with faster-whisper directly")
ap.add_argument("--vad-onset", type=float, help="pyannote VAD onset (WhisperX default 0.500)")
ap.add_argument("--vad-offset", type=float, help="pyannote VAD offset (WhisperX default 0.363)")
ap.add_argument("--device", default="cuda", help="cuda (float16) or cpu (int8)")
ap.add_argument("--threads", type=int, default=8, help="CPU threads")
args = ap.parse_args()
ctype = "float16" if args.device == "cuda" else "int8"

if args.no_vad:
    import torch  # noqa: F401  loads the pip CUDA libs (libcublas) that ctranslate2 needs
    from faster_whisper import WhisperModel
    fw = WhisperModel("large-v3", args.device, compute_type=ctype, cpu_threads=args.threads)

    def transcribe(a, lang):
        # decoding options mirror WhisperX defaults
        segs, _ = fw.transcribe(a, language=lang, beam_size=5, best_of=5, condition_on_previous_text=False,
                                without_timestamps=True, vad_filter=False)
        return " ".join(s.text.strip() for s in segs)
else:
    import whisperx
    vad = {k: v for k, v in (("vad_onset", args.vad_onset), ("vad_offset", args.vad_offset)) if v is not None}
    model = whisperx.load_model("large-v3", args.device, compute_type=ctype, vad_options=vad or None, threads=args.threads)

    def transcribe(a, lang):
        return " ".join(s["text"].strip() for s in model.transcribe(a, batch_size=16, language=lang)["segments"])

rows = [json.loads(l) for l in open(args.val)]
t0 = time.time()
with open(args.out, "w") as fh:
    for r in rows:
        lang = r["text_language"].strip("<|>")
        with wave.open(r["source"]) as w:  # server has no ffmpeg; clips are 16 kHz mono PCM
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        t = time.time()
        hyp = transcribe(a, lang)
        fh.write(json.dumps({"key": r["key"], "speaker": r["key"].split("__")[0], "language": lang, "source": r["source"],
                             "ref": r["target"], "hyp": hyp, "sec": round(time.time() - t, 3)}, ensure_ascii=False) + "\n")
print(f"done {len(rows)} clips in {time.time()-t0:.0f}s")
