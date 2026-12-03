# usage: python prepare.py <mp3> [<mp3> ...]   -> OUT/<이름>/{conf.wav, clips/, manifest.jsonl}
import os, sys, json, subprocess, unicodedata
import whisperx
from pydub import AudioSegment

OUT = os.path.expanduser("~/yeoggwan-dev/data/f4a-conf-2025-dataset")
PAD = 0.15
LANG = "ko"
device = "cuda"

model = whisperx.load_model("large-v3", device, compute_type="float16", language=LANG)
align_model, meta = whisperx.load_align_model(language_code=LANG, device=device)

for src in sys.argv[1:]:
    name = unicodedata.normalize("NFC", os.path.splitext(os.path.basename(src))[0])  # 원본은 NFD
    d = f"{OUT}/{name}"
    if os.path.exists(f"{d}/manifest.jsonl"):
        print(f"[skip] {name}"); continue
    os.makedirs(f"{d}/clips", exist_ok=True)
    wav_path = f"{d}/conf.wav"
    print(f"[1/4] {name}: 16kHz mono 변환", flush=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ar", "16000", "-ac", "1", wav_path], check=True)

    print(f"[2/4] {name}: 전사", flush=True)
    audio = whisperx.load_audio(wav_path)
    result = model.transcribe(audio, batch_size=32, language=LANG)
    print(f"[3/4] {name}: 단어 정렬 ({len(result['segments'])} segments)", flush=True)
    result = whisperx.align(result["segments"], align_model, meta, audio, device)

    print(f"[4/4] {name}: 클립 생성", flush=True)
    wav = AudioSegment.from_wav(wav_path)
    total_ms, rows, dropped = len(wav), [], 0
    for i, s in enumerate(result["segments"]):
        text = s.get("text", "").strip()
        if "start" not in s or "end" not in s:
            dropped += 1; continue
        dur = s["end"] - s["start"]
        if not text or dur < 1.0 or dur > 30:
            dropped += 1; continue
        cps = len(text.replace(" ", "")) / dur
        if cps < 1.5 or cps > 12:  # 한국어 대략값, 결과 보고 조정
            dropped += 1; continue
        st = max(0, int((s["start"] - PAD) * 1000))
        en = min(total_ms, int((s["end"] + PAD) * 1000))
        path = f"{d}/clips/{i:04d}.wav"
        wav[st:en].export(path, format="wav")
        rows.append({"audio": path, "text": text, "duration": round((en - st) / 1000, 2), "speaker": name})

    with open(f"{d}/manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[done] {name}: {len(rows)} clips, {dropped} dropped, {sum(r['duration'] for r in rows)/60:.1f} min", flush=True)
