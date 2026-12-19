# SenseVoice-Small 파인튜닝 실험 기록

FOSS for All 2025 발표 음성으로 SenseVoice-Small을 파인튜닝한 과정과 결과를 실험 순서대로 기록한다.
원본 결과 파일은 `docs/experiments/`에 있다.

## 1. 공통 환경

| 항목 | 값 |
|---|---|
| GPU | NVIDIA A100 80GB PCIe, MIG 3g.40gb (40GB) |
| CPU / RAM | 8코어 / 96GB |
| Python | 3.10.12 (`~/stt-venv`) |
| torch | 2.8.0+cu128 |
| funasr / modelscope | 1.4.29 / 1.40.3 |
| 기반 모델 | `iic/SenseVoiceSmall` |

### 데이터셋

`export_sensevoice.py`로 발표자 단위 분리. train과 val에 같은 발표자가 들어가지 않는다.

| 구분 | 클립 | 시간 | 한국어 | 영어 | 발표자 |
|---|---|---|---|---|---|
| train | 2,217 | 5.40h | 1,567 (3.98h) | 650 (1.43h) | 13명 |
| val | 393 | 0.81h | 163 (0.37h) | 230 (0.45h) | 남정현(ko), Ian_Wagner(en) |
| 제외 | 6 | | | | |

### 평가 지표

`eval_sensevoice.py`

- 출력의 SenseVoice 태그(`<|ko|>`, `<|withitn|>` 등)를 지운다.
- NFC 정규화, 소문자화, 문장부호 제거 후 비교한다.
- **CER**: 띄어쓰기를 지우고 글자 단위 편집 거리를 계산한다. 한국어 주 지표.
- **WER**: 단어 단위 편집 거리. 영어 주 지표.

## 2. 데이터 준비 과정

### 전사 흐름

| 단계 | 내용 | 대상 |
|---|---|---|
| 1 | WhisperX로 1차 전사 | 전체 15명 |
| 2 | Antigravity로 재전사 (WhisperX 결과는 `auto_text`에 보존) | 전체 (Harry_Yoo 제외) |
| 3 | 사람이 듣고 검수 (`review_app`) | val 2명, Harry_Yoo, Masafumi_Ohta |
| 4 | 나머지 11명은 재전사 결과를 그대로 사용 | train 11명 |

재전사를 도입한 이유: 남정현 4클립 시험에서 WhisperX보다 오류가 절반 이하였다.

| 전사 | CER (사람 교정본 기준, 4클립) |
|---|---|
| WhisperX | 35.5% |
| Antigravity | 16.0% |

검수량: Ian_Wagner는 231클립 중 4클립만 사람이 고쳤다.

### 전사 규칙 결정 사항 (`docs/transcription_guidelines.md`)

| 항목 | 결정 | 이유 |
|---|---|---|
| 추임새 | "음", "어"만 빼고 이제/뭐/막/네/그/좀 등 들리는 말은 모두 쓴다 | 들리는 대로 받아쓰게 학습시키기 위해 |
| 더듬기 | 반복한 말은 한 번만 쓴다 | |
| 숫자 | 고유어로 읽으면 한글(한 명, 세 가지), 한자어로 읽으면 아라비아 숫자(2021년, 30분) | 말소리에 가깝고 기존 교정본과 일치 |
| 영어 | 고유명사·약어·식별자는 원문(Linux, LWN, Signed-off-by), 일반 영어 단어는 한글(커밋, 리뷰) | |
| 클립 끝 | 잘린 음절 조각은 쓰지 않는다 | |

### 제외 클립

| 발표자 | 클립 | 사유 |
|---|---|---|
| Harry_Yoo | 0112 | 검수 중 제외 (빈 텍스트) |
| 남정현 | 0004 | 검수 중 제외 |
| Ian_Wagner | 0239 | 영어 발표에 한국어 사회자 멘트 |
| Joey | 0000, 0001 | 영어 발표에 한국어 사회자 멘트 (WhisperX는 영어로 번역해 적었음) |
| 김윤성 | 0018_1 | 1.3초, 알아들을 수 없음 |

## 3. 실험 요약

| Exp | 내용 | 한국어 CER | 영어 WER | 전체 CER | 비고 |
|---|---|---|---|---|---|
| 0 | 원본 SenseVoice-Small (기준선) | 19.42% | 7.52% | 8.24% | |
| 1 | 1 epoch 시험, 기본 warmup | - | - | - | 학습률이 오르지 않음 |
| 2 | 1 epoch 시험, warmup 30 | - | - | - | val loss 94.4 → 25.5 |
| 3 | 20 epoch, warmup 150, lr 2e-4 → **avg3** | **14.07%** | 7.74% | **6.68%** | 2 epoch 이후 과적합 |

## 4. 실험 상세

### Exp 0. 기준선 (원본 SenseVoice-Small)

- **목적**: 파인튜닝 전 성능 측정
- **명령**: `python3 eval_sensevoice.py data/sensevoice/val.jsonl --model iic/SenseVoiceSmall --out-json results/base.json --predictions-jsonl results/base_pred.jsonl`
- **소요**: 추론 24초 (val 49분 분량, 실시간 대비 약 120배). 첫 실행은 모델 다운로드(936MB) 12분 추가.
- **결과**: `experiments/exp0_base.json`

| 언어 | 발표자 | CER | WER | 클립 |
|---|---|---|---|---|
| 한국어 | 남정현 | 19.42% | | 163 |
| 영어 | Ian_Wagner | 4.25% | 7.52% | 230 |
| 전체 | | 8.24% | | 393 |

한국어 오류 유형:

| 유형 | 예 (정답 → 출력) |
|---|---|
| 영어 용어를 한글 소리로 적음 | Windows → 윈도우, AGPLv3 → 에지 피 브스, WPF → 더블리 피프, GPT-OSS → 지 피티 오스 |
| 추임새 누락 | 정답의 이제/뭐/막 106개 중 30개만 출력 |
| 고유명사 | 식탁보 → 식탁부, 디스콰이엇 → 디스스코이 어 |
| 숫자 (`withitn`) | 네 가지 → 4 가지 (고유어 수도 아라비아 숫자로 변환) |

### Exp 1. 1 epoch 시험 (기본 설정)

- **목적**: 학습이 돌아가는지, epoch당 시간 측정
- **명령**: `EPOCHS=1 OUT_DIR=checkpoints/test-1epoch ./finetune.sh`
- **문제 1**: 학습 시작 전 실패. funasr가 import할 때 ffmpeg 안내문을 stdout에 찍어 `train_ds.py` 경로가 오염됨. → `finetune.sh`에서 마지막 줄만 쓰도록 수정 (`871d99a`).
- **문제 2**: 수정 후 학습은 됐지만 학습률이 거의 오르지 않음.

| 항목 | 값 |
|---|---|
| epoch당 step | 75 |
| epoch당 시간 | 36초 |
| 학습률 최고값 | 5.7e-07 (목표 2e-4의 0.3%) |
| val loss | 94.35 |

- **원인**: SenseVoice 기본 `warmup_steps`가 25,000. 이 데이터는 20 epoch여도 1,500 step.
- **문제 3**: val acc가 `nan`이라 best 체크포인트 선택과 평균이 동작하지 않음. SenseVoice는 CTC 모델이라 acc 지표가 없다.
- **조치**: `finetune.sh`에 `WARMUP_STEPS`(기본 150) 추가, 체크포인트 순위 기준을 val loss로 변경 (`929d9f2`).

### Exp 2. 1 epoch 시험 (warmup 30)

- **명령**: `EPOCHS=1 WARMUP_STEPS=30 OUT_DIR=checkpoints/test-1epoch ./finetune.sh`

| 항목 | Exp 1 | Exp 2 |
|---|---|---|
| 학습률 최고값 | 5.7e-07 | 1.97e-04 |
| val loss | 94.35 | 25.53 |
| best / avg 체크포인트 | 생성 안 됨 | 생성됨 |

- **결론**: warmup 수정으로 학습이 정상 동작한다.

### Exp 3. 20 epoch (warmup 150, lr 2e-4)

- **명령**: `OUT_DIR=checkpoints/sensevoice-small-ft ./finetune.sh`
- **설정**: epochs 20, lr 2e-4, warmup 150, batch_bins 20000, 체크포인트는 val loss 상위 5개 보관·상위 3개 평균
- **소요**: 770초 (약 13분)

epoch별 loss:

| epoch | train loss | val loss | | epoch | train loss | val loss |
|---|---|---|---|---|---|---|
| 1 | 55.2 | 25.76 | | 11 | 12.1 | 32.52 |
| **2** | 35.3 | **24.71** | | 12 | 11.3 | 32.82 |
| 3 | 28.7 | 26.42 | | 13 | 11.2 | 33.74 |
| 4 | 23.2 | 28.13 | | 14 | | 33.53 |
| 5 | | 28.74 | | 15 | | 33.37 |
| 6 | | 29.61 | | 16 | | 34.43 |
| 7 | | 30.75 | | 17 | | 34.84 |
| 8 | 15.6 | 30.65 | | 18 | 9.0 | 35.65 |
| 9 | 14.1 | 31.28 | | 19 | | 35.32 |
| 10 | | 32.19 | | 20 | 8.8 | 34.99 |

- train loss는 epoch 중 마지막으로 기록된 값(step 70/75)이다. 로그 간격 때문에 빈 칸이 있다.
- val loss는 epoch 끝의 전체 val 평균이다.
- **2 epoch 이후 과적합**: train loss는 계속 내려가지만 val loss는 ep2가 최저이고 이후 계속 오른다.

체크포인트별 val 성능:

| 체크포인트 | 한국어 CER | 영어 CER | 영어 WER | 전체 CER |
|---|---|---|---|---|
| 원본 (Exp 0) | 19.42% | 4.25% | 7.52% | 8.24% |
| best (ep2) | 14.82% | 4.35% | 8.26% | 7.10% |
| **avg3 (ep1~3 평균)** | **14.07%** | **4.04%** | 7.74% | **6.68%** |
| ep20 (마지막) | 15.00% | 5.58% | 10.02% | 8.06% |

- **결론**:
  - avg3가 가장 좋다. 한국어 CER이 19.42% → 14.07%로 약 28% 줄었다.
  - 영어는 거의 유지(WER +0.2%p). 오래 학습하면(ep20) 영어가 나빠진다(WER 10.02%).
- **다음 실험**: epoch를 줄이고 학습률을 낮춘다 (Exp 5). avg3의 남은 한국어 오류 유형을 분석한다 (Exp 4).
- **결과**: `experiments/exp3_{best,avg3,ep20}.json`
