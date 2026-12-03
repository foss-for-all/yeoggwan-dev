# yeoggwan-dev

FOSS for All 컨퍼런스 2025 발표 음성으로 SenseVoice-Small 파인튜닝 데이터셋을 만든다.

## 현재 상태 (2026-12-03)

| 경로 | 내용 |
|---|---|
| `data/f4a-conf-2025/` | 원본 발표 mp3 16개 (약 7.6시간) |
| `data/f4a-conf-2025-dataset/<발표자>/` | 자동 분할·전사 결과 (15명, 클립 2,616개, 약 6.2시간) |
| `prepare.py` | 데이터셋 생성 스크립트 |
| `docs/transcription_guidelines.md` | 전사 규칙 |
| `glossary.csv` | 용어집 |

- 한국어 10명: 김성진, 김윤성, 김종민, 남정현, 유진의, 이광춘, 이성민, 한영빈, 김인제(원본 `UNSTABLE_김인제.mp3`), Harry_Yoo
- 영어 5명: Ian_Wagner, Joey, Mac_Taylor, Masafumi_Ohta, Matthias_Geisler
- 제외: Justin_Yoo (대부분 영어 발표라 ko로 전사하면 번역문이 나옴. 필요하면 `en`으로 다시 생성)
- **`manifest.jsonl`의 `text`는 교정 전 자동 전사 결과다.** 전문용어 오인식이 많다. (예: 데뷔한→Debian, 포스폴→FOSS for All)

### 발표자 폴더 구조

```
data/f4a-conf-2025-dataset/<발표자>/
├── conf.wav          # 16kHz 모노 전체 음성 (학습에 사용하지 않음)
├── clips/NNNN.wav    # 분할 클립, 20초 초과 구간을 나눈 경우 NNNN_k.wav
└── manifest.jsonl    # 클립당 한 줄
```

```json
{"audio": ".../clips/0001.wav", "text": "...", "duration": 6.42, "speaker": "김성진"}
```

영어 manifest에는 `"language": "en"`이 있다. 한국어 manifest에는 이 필드가 없으므로 `ko`로 간주한다.

## 데이터셋 생성 (`prepare.py`)

1. mp3 → 16kHz 모노 WAV (ffmpeg)
2. WhisperX large-v3 전사 (GPU, float16), 단어 단위 정렬
3. (영어만) 3초 미만 세그먼트를 간격 1초 이내의 이웃과 병합
4. 20초 초과 세그먼트는 단어 경계에서 분할 (문장 중간에서 끊길 수 있음, ASR 학습에는 문제없음)
5. 클립 앞뒤 0.15초 여유를 두고 저장
6. 이상 구간 제외: 1초 미만, 30초 초과, 초당 글자 수(공백 제외) 범위 밖 (ko 1.5~12, en 4~25)

화자 분리는 하지 않는다. 파일 하나가 발표자 한 명이므로 파일명을 `speaker`로 쓴다.

```bash
source ~/stt-venv/bin/activate
python prepare.py data/f4a-conf-2025/<파일>.mp3              # 한국어 (기본)
STT_LANG=en python prepare.py data/f4a-conf-2025/<파일>.mp3  # 영어
```

- 여러 파일을 한 번에 넘기면 모델을 한 번만 로드한다. 30분 발표 하나에 약 1분 걸린다.
- `manifest.jsonl`이 이미 있는 발표자는 건너뛴다. 다시 만들려면 해당 폴더를 지운다.
- 원본 한글 파일명은 NFD로 저장돼 있다. 출력 폴더 이름은 NFC로 정규화한다.

### 환경

- GPU: NVIDIA A100 80GB, MIG 3g.40gb 슬라이스
- Python 3.10, venv `~/stt-venv`: whisperx 3.8.6, torch 2.8.0 (CUDA 12.8)
- ffmpeg 4.4.2

## TODO

- [x] GPU 인스턴스 계정 생성 및 환경 설정
- [x] 컨퍼런스 음성 데이터 수집
- [x] 전사 규칙(`docs/transcription_guidelines.md`), 용어집(`glossary.csv`) v1
- [x] 음성 자동 분할과 자동 전사 (15명)
- [ ] 이상 클립 자동 리포트 (단어 반복, 환각 의심 클립 표시, 교정 우선순위용)
- [ ] 교정용 CSV 변환 스크립트 (manifest ↔ CSV), `glossary.csv` 기반 자동 치환
- [ ] `glossary.csv` 보강: 자동 전사에서 확인된 오인식 추가
  (데뷔한→Debian, 포스폴→FOSS for All, 우브투→Ubuntu, 시즈봇→syzbot, 템폰키→Tampermonkey 등)
- [ ] 사람이 텍스트 교정 (전사 규칙 기준, 알아듣기 어려운 클립은 제외)
- [ ] 발표자 기준 train/val 분리 (예: 한국어 1~2명, 영어 1명을 val로)
- [ ] SenseVoice JSONL 변환 (언어 태그 `<|ko|>`/`<|en|>`, 숫자는 아라비아 숫자이므로 `<|withitn|>`)
- [ ] 원본 SenseVoice-Small로 val CER 측정 (기준선)
- [ ] 파인튜닝 (`finetune.sh`)
- [ ] 학습 후 val CER 비교
