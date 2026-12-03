# usage: python prepare.py <mp3> [<mp3> ...]   -> OUT/<이름>/{conf.wav, clips/, manifest.jsonl}
import os, sys, json, subprocess, unicodedata
import whisperx
from pydub import AudioSegment

OUT = os.path.expanduser("~/yeoggwan-dev/data/f4a-conf-2025-dataset")
PAD = 0.15
LANG = os.environ.get("STT_LANG", "ko")  # 영어 발표: STT_LANG=en
CPS = {"ko": (1.5, 12), "en": (4, 25)}[LANG]  # 초당 글자 수 허용 범위 (공백 제외)
MAX = 20.0
device = "cuda"


def merge_short(segs, short=3.0, gap=1.0):
    """짧은 세그먼트(short초 미만)를 간격 gap초 이내의 인접 세그먼트와 합침 (합친 길이 ≤ MAX)"""
    out = []
    for s in segs:
        p = out[-1] if out else None
        if (p and "start" in s and "start" in p and s["start"] - p["end"] <= gap
                and s["end"] - p["start"] <= MAX
                and (p["end"] - p["start"] < short or s["end"] - s["start"] < short)):
            out[-1] = {"start": p["start"], "end": s["end"],
                       "text": p["text"].strip() + " " + s["text"].strip(),
                       "words": p.get("words", []) + s.get("words", [])}
        else:
            out.append(s)
    return out


def split_long(seg):
    """MAX초 초과 세그먼트를 단어 경계에서 나눔. 반환: [(start, end, text)]"""
    if seg["end"] - seg["start"] <= MAX or not seg.get("words"):
        return [(seg["start"], seg["end"], seg["text"].strip())]
    chunks, cur, t0 = [], [], None
    for w in seg["words"]:
        if "start" not in w:  # 타임스탬프 없는 단어(숫자 등)는 현재/앞 조각에 붙임
            (cur if cur or not chunks else chunks[-1]).append(w); continue
        if t0 is not None and w["end"] - t0 > MAX:
            chunks.append(cur); cur, t0 = [], None
        if t0 is None: t0 = w["start"]
        cur.append(w)
    if cur: chunks.append(cur)
    out = []
    for c in chunks:
        timed = [w for w in c if "start" in w]
        if timed:
            out.append((timed[0]["start"], timed[-1]["end"], " ".join(w["word"] for w in c).strip()))
    return out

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
    if LANG == "en":  # 영어는 문장이 잘게 쪼개져 1초 미만 조각이 많이 버려짐
        result["segments"] = merge_short(result["segments"])

    print(f"[4/4] {name}: 클립 생성", flush=True)
    wav = AudioSegment.from_wav(wav_path)
    total_ms, rows, dropped = len(wav), [], 0
    for i, s in enumerate(result["segments"]):
        if "start" not in s or "end" not in s:
            dropped += 1; continue
        parts = split_long(s)
        for j, (start, end, text) in enumerate(parts):
            dur = end - start
            if not text or dur < 1.0 or dur > 30:
                dropped += 1; continue
            cps = len(text.replace(" ", "")) / dur
            if cps < CPS[0] or cps > CPS[1]:
                dropped += 1; continue
            st = max(0, int((start - PAD) * 1000))
            en = min(total_ms, int((end + PAD) * 1000))
            path = f"{d}/clips/{i:04d}.wav" if len(parts) == 1 else f"{d}/clips/{i:04d}_{j}.wav"
            wav[st:en].export(path, format="wav")
            rows.append({"audio": path, "text": text, "duration": round((en - st) / 1000, 2), "speaker": name, "language": LANG})

    with open(f"{d}/manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[done] {name}: {len(rows)} clips, {dropped} dropped, {sum(r['duration'] for r in rows)/60:.1f} min", flush=True)
