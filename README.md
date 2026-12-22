# yeoggwan-dev

FOSS for All 컨퍼런스 2025·2026 발표 음성으로 SenseVoice-Small 파인튜닝 데이터셋을 만든다.

## 현재 상태 (2026-12-20)

| 경로 | 내용 |
|---|---|
| `data/f4a-conf-2025/` | 원본 발표 mp3 16개 (약 7.6시간) |
| `data/f4a-conf-2025-dataset/<발표자>/` | 분할·전사 결과. 2025 발표 18명 + 2026 발표 25명(영어 7, 한국어 18, `<이름>_2026`), 학습·평가에 쓰는 클립 6,537개 약 17.45시간(train 16.64h / val 0.81h), 제외 74클립. 자세한 구성은 [`docs/dataset.md`](docs/dataset.md) |
| `prepare.py` | 데이터셋 생성 스크립트 (WhisperX 분할·전사, GPU) |
| `split_silence.py` | 쉬는 구간 기준 클립 분할 (ffmpeg만 필요, 텍스트는 비워 둠) |
| `docs/transcription_guidelines.md` | 전사 규칙 |
| `glossary.csv` | 용어집 (173항목, `예외` 열로 자동 치환 제외 단어 지정) |
| `audit.py` | 이상 클립 자동 점검 및 교정 우선순위 리포트 |
| `rules.py` | 전사 규칙 정규화 및 `glossary.csv` 치환 모듈 |
| `review_csv.py` | 교정용 CSV 변환 (`manifest.jsonl` ↔ CSV) |
| `review_app/`, `docker-compose.yml` | 웹 교정 도구 (음성 듣고 `manifest.jsonl` 바로 수정) |
| `export_sensevoice.py` | 발표자 기준 train/val 분리 및 SenseVoice JSONL 변환 |
| `eval_sensevoice.py` | SenseVoice CER/WER 평가, 기준선 비교, 저장된 예측 재채점 |
| `finetune.sh` | FunASR `train_ds.py` 기반 SenseVoice-Small 파인튜닝 |
| `scripts/bench_*.py` | 다른 모델 벤치마크와 속도 측정 (SenseVoice, WhisperX, Google Transcribe 1). 결과는 `eval_sensevoice.py --rescore`로 채점 |
| `tests/test_pipeline.py` | 파이프라인 단위·통합 테스트 |
| `docs/report.md` | 파인튜닝 결과 보고 (처음 읽을 문서, 계속 갱신) |
| `docs/dataset.md` | 데이터 보고서 (발표자별 구성, 전사 방법, 제외 기준, 알려진 문제) |
| `docs/experiments.md` | 실험별 상세 기록 (Exp 0~18) |

- 한국어 12명: 김성진, 김윤성, 김종민, 남정현, 유진의, 이광춘, 이성민, 한영빈, 김인제(원본 `UNSTABLE_김인제.mp3`), Harry_Yoo, 장형기, 홍민희
- 영어 6명: Ian_Wagner, Joey, Mac_Taylor, Masafumi_Ohta, Matthias_Geisler, RichiH
- 키노트 3명(장형기, 홍민희, RichiH)은 원본 영상에서 추출한 `conf.wav`를 `split_silence.py`로 나눴다. 원본 mp3는 `data/f4a-conf-2025/`에 없다.
- 제외: Justin_Yoo (대부분 영어 발표라 ko로 전사하면 번역문이 나옴. 필요하면 `en`으로 다시 생성)
- **`manifest.jsonl`의 `text`는 정답 텍스트다.** val 2명(남정현, Ian_Wagner)과 train 2명(Harry_Yoo, Masafumi_Ohta)은 사람이 검수했고, 나머지는 자동 재전사에 전사 규칙을 적용한 결과다(`reviewed` 없음). WhisperX 1차 전사가 있으면 `auto_text`에 보존돼 있다.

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

## 교정 및 학습 파이프라인

### 1. 이상 클립 리포트 (`audit.py`)

```bash
python3 audit.py                                       # 전체 15명 요약 및 상위 25개 의심 클립
python3 audit.py --json audit.json                     # review_csv.py 연동용 JSON 저장
python3 audit.py --speakers 남정현 Ian_Wagner --top 20
```

### 2. 교정용 CSV 변환 (`review_csv.py`, `rules.py`)

```bash
# manifest.jsonl -> 교정용 UTF-8-SIG CSV (규칙 정규화, glossary 치환, audit 플래그 병합)
python3 review_csv.py export -o review.csv --audit-json audit.json
python3 review_csv.py export --out-dir review_csvs --speakers 남정현 Ian_Wagner --relative-audio
python3 review_csv.py export -o flagged.csv --audit-json audit.json --flagged-only  # audit/규칙 위반 클립만 우선 추출

# 교정된 CSV -> manifest.jsonl (exclude 행 제외, corrected_text 우선 반영)
python3 review_csv.py import review.csv --out-dir reviewed_dataset --normalize
python3 review_csv.py import review_csvs/*.csv -o reviewed_manifest.jsonl --normalize
```

### 2-1. 웹 교정 도구 (`review_app/`)

클립을 들으면서 전사문을 고치면 해당 발표자의 `manifest.jsonl`에 바로 저장된다. Docker만 있으면 된다.

```bash
docker compose up -d --build    # http://localhost:8000
docker compose down             # 종료
REVIEW_PORT=9000 docker compose up -d   # 포트 변경
```

- 탭: 교정, 전사 규칙(`docs/transcription_guidelines.md`), 용어집(`glossary.csv`, 검색 가능). 교정 화면 위에 영어/한글 표기 기준을 항상 표시한다.
- 발표자 선택, 보기 필터(전체, 미검토, 검토 완료, 제외, 규칙 위반), 재생 속도 0.75~2배 (pitch 유지)
- `glossary.csv`와 `rules.py` 기준 자동 수정 제안을 보여 주고, 버튼을 누르면 적용된다.
- 단축키: `Ctrl+Enter` 저장 후 다음 클립 (자동 재생), `Alt+P` 재생/정지, `Alt+R` 처음부터, `Alt+X` 제외, `Alt+↑/↓` 이동, `Alt+,`/`Alt+.` 속도
- 저장하면 그 줄만 바뀐다. `text`에 교정문, `auto_text`에 1차 전사(처음 저장할 때 보존), `reviewed: true`가 들어가고, 제외한 클립에는 `exclude: true`가 들어간다. `export_sensevoice.py`는 `exclude` 클립을 건너뛴다.
- 데이터는 git으로 추적되므로 `git diff data/`로 교정 내역을 확인할 수 있다.
- 컨테이너는 UID/GID 1000으로 파일을 쓴다. Linux에서 계정 UID가 다르면 `REVIEW_UID=$(id -u) REVIEW_GID=$(id -g) docker compose up -d`로 실행한다.
- Docker 없이 실행: `python3 review_app/server.py --port 8000`

### 3. SenseVoice 데이터셋 변환 (`export_sensevoice.py`)

발표자 단위로 train/val을 엄격히 분리하고 FunASR SenseVoice JSONL(`train.jsonl`, `val.jsonl`) 및 Kaldi 형식(`*_wav.scp`, `*_text.txt`)을 생성한다.

```bash
# 기본 val 발표자(남정현, Ian_Wagner)로 변환
python3 export_sensevoice.py -o data/sensevoice

# 교정본 기준 + GPU 서버 경로 재매핑 및 오디오 파일 존재 확인
python3 export_sensevoice.py --dataset-dir reviewed_dataset -o data/sensevoice \
  --val-speakers 남정현 Ian_Wagner --audio-root /home/elicer/yeoggwan-dev --check-audio
```

### 4. 평가 및 파인튜닝 (`eval_sensevoice.py`, `finetune.sh`)

GPU 서버(`~/stt-venv`, `funasr` 설치 필요)에서 실행한다.

```bash
# 기준선(원본 SenseVoice-Small) val CER/WER 측정
python3 eval_sensevoice.py data/sensevoice/val.jsonl \
  --model iic/SenseVoiceSmall \
  --out-json results/base.json \
  --predictions-jsonl results/base_pred.jsonl

# 파인튜닝 (환경변수로 하이퍼파라미터/경로 오버라이드 가능)
# 권장 설정 (약 10분, Exp 21은 용어 클립 반복을 더함: docs/experiments.md). 더 길게 학습하면 2 epoch 이후 과적합된다 (docs/report.md)
EPOCHS=5 LR=1e-4 WARMUP_STEPS=50 BATCH_BINS=20000 DEVICE=cuda:0 OUT_DIR=checkpoints/sensevoice-small-ft ./finetune.sh

# 학습 후 val CER/WER 비교
python3 eval_sensevoice.py data/sensevoice/val.jsonl \
  --model checkpoints/sensevoice-small-ft \
  --out-json results/ft.json \
  --compare results/base.json
```

### 5. 테스트

```bash
python3 -m unittest discover -s tests -v
```

## TODO

- [x] GPU 인스턴스 계정 생성 및 환경 설정
- [x] 컨퍼런스 음성 데이터 수집
- [x] 전사 규칙(`docs/transcription_guidelines.md`), 용어집(`glossary.csv`) v1
- [x] 음성 자동 분할과 자동 전사 (15명)
- [x] 이상 클립 자동 리포트 (`audit.py`: 단어 반복, 환각 의심 클립 표시, 교정 우선순위용)
- [x] 교정용 CSV 변환 스크립트 (`rules.py`, `review_csv.py`: manifest ↔ CSV, `glossary.csv` 기반 자동 치환)
- [x] `glossary.csv` 정리: 표준 표기, 띄어쓰기, 대소문자 변형만 유지 (173항목, 253개 변형)
- [x] 웹 교정 도구 (`review_app/`, `docker compose up`)
- [x] 사람이 텍스트 교정: val 2명, train 2명 (나머지는 재전사 결과 사용)
- [x] 키노트 3명 데이터 추가 (`split_silence.py`, 354클립)
- [x] 발표자 기준 train/val 분리 (`export_sensevoice.py`, 기본 val: `남정현`, `Ian_Wagner`)
- [x] SenseVoice JSONL 변환 (`export_sensevoice.py`: `<|ko|>`/`<|en|>`, `<|withitn|>`)
- [x] 원본 SenseVoice-Small로 val CER 측정 (기준선, `eval_sensevoice.py`)
- [x] 파인튜닝 실행 (`finetune.sh`)
- [x] 학습 후 val CER 비교 (`eval_sensevoice.py --compare`): 한국어 CER 19.42% → 12.79%, 영어 WER 7.52% → 7.57% (Exp 21) ([결과 보고](docs/report.md), [실험 기록](docs/experiments.md))
- [x] Hugging Face에 파인튜닝 모델 공개: [`fossforall/sensevoice-small-ko-foss4all`](https://huggingface.co/fossforall/sensevoice-small-ko-foss4all) (Exp 21 avg3, sherpa-onnx int8 포함, [FunASR Model License](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)), [브라우저 데모](https://huggingface.co/spaces/fossforall/sensevoice-ko-foss4all-demo)
  - [ ] 업로드용 폴더 준비: `config.yaml`의 절대 경로 제거, 폴더만으로 추론되는지 시험
  - [ ] 모델 카드 작성: 용도, 성능(val 2명 기준), 한계(처음 보는 영어 용어, 30초 넘는 파일은 VAD 필요)
  - [ ] private 저장소로 올려 `hub="hf"` 다운로드 시험 후 public 전환
