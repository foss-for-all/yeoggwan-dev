# 데이터 보고서

- **최종 갱신: 2026-12-23** (Exp 18 데이터 기준)
- FOSS for All 2025·2026 컨퍼런스 발표 음성으로 만든 음성 인식 학습 데이터의 구성, 만드는 방법, 알려진 문제를 정리한다.
- 실험 결과는 [`report.md`](report.md), 날짜별 작업은 [`experiments.md`](experiments.md)를 본다.

## 1. 한눈에 보기

| 구분 | 발표자 | 클립 | 시간 | 한국어 | 영어 |
|---|---|---|---|---|---|
| train, 2025 | 16명 | 2,570 | 6.62h | 4.82h | 1.80h |
| train, 2026 | 25명 | 3,574 | 10.01h | 6.32h | 3.70h |
| **train 합계** | **41명** | **6,144** | **16.64h** | **11.14h** | **5.50h** |
| **val** | 2명 | 393 | 0.81h | 0.37h (남정현) | 0.45h (Ian_Wagner) |

- 클립은 1~20초 길이의 16kHz 모노 wav다. 레포에 모두 커밋돼 있다(`data/f4a-conf-2025-dataset/`).
- train과 val은 **발표자 단위로 나눈다.** val 발표자의 다른 발표(Ian Wagner 2026)도 train에 넣지 않는다.
- 언어 표시는 발표가 아니라 **클립 단위**다. 한국어 발표 안의 영어 클립은 영어로 학습된다.
- 실험별로 쓴 train: Exp 0~12는 2,217클립 5.40h(13명), Exp 13은 2,570클립 6.62h, Exp 17a는 3,582클립 9.85h, Exp 18은 위 표 전체다.

## 2. 폴더와 파일 형식

```
data/f4a-conf-2025-dataset/<발표자>[_2026]/
  conf.wav          # 발표 전체 음성 (16kHz 모노)
  clips/NNNN.wav    # 나눈 클립
  manifest.jsonl    # 클립마다 한 줄
```

manifest 한 줄의 필드

| 필드 | 뜻 |
|---|---|
| `audio` | 클립 경로 (서버 기준 절대 경로) |
| `text` | 정답 전사 |
| `duration` | 길이(초) |
| `speaker` | 발표자 폴더 이름 |
| `language` | `ko` 또는 `en`. 없으면 `ko` |
| `exclude` | `true`면 학습·평가에서 뺀다 |

`export_sensevoice.py`가 manifest를 읽어 SenseVoice 학습용 `train.jsonl`, `val.jsonl`을 만든다.

## 3. 만드는 방법

| 묶음 | 클립 나누기 | 전사 | 사람 검수 |
|---|---|---|---|
| 2025 일반 발표 15명 | WhisperX 구간 | WhisperX 초안 → Antigravity 재전사 | val 2명, Harry_Yoo, Masafumi_Ohta |
| 2025 키노트 3명 | `split_silence.py` (무음 기준) | Antigravity | 없음 |
| 2026 영어 7명 | `split_silence.py --lang en` | Antigravity | 없음 |
| 2026 한국어 18명 | `split_silence.py --lang ko` | Antigravity | 없음 |

- **2026 원본 처리**: 48kHz 24bit 스테레오를 16kHz 모노로 바꾸고, 발표마다 다른 녹음 음량을 최대 -3dB로 맞췄다.
- **전사 후 처리**: 모든 전사에 `rules.apply_rules`(전사 규칙 자동 정리, 용어집 치환)를 적용했다. 레포 테스트가 모든 manifest에 규칙 위반과 용어집 비선호표기가 남아 있지 않은지 검사한다.
- **재전사 도입 근거**: 시험한 클립에서 WhisperX보다 오류가 절반 이하였다(CER 35.5% → 16.0%). 영어 val 231클립 중 사람이 고친 것은 4클립뿐이었다. WhisperX는 "이제", "뭐" 같은 습관어를 대부분 빠뜨린다.
- **2026 영어 전사 점검**: 같은 클립을 WhisperX(VAD 끄기)로 전사해 비교했다. 빠뜨린 전사는 없었고, IT 용어 표기는 Antigravity가 더 정확했다(LiteRT-LM / WhisperX RTLM 등).
- **언어 판정(2026)**: 한글이 들어간 단어와 영어 단어의 개수를 비교해 많은 쪽으로 정한다. 한글이 들어간 단어("Linux도")는 한국어로 센다.

전사 규칙은 [`transcription_guidelines.md`](transcription_guidelines.md), 용어 표기는 [`../glossary.csv`](../glossary.csv)(218개)를 따른다. 요점은 다음과 같다.

| 항목 | 규칙 |
|---|---|
| 습관어 | "음", "어"만 빼고 들리는 말은 모두 쓴다(이제, 뭐, 막) |
| 더듬기 | 같은 말 반복은 한 번만 쓴다 |
| 숫자 | 고유어로 읽으면 한글(세 가지), 한자어로 읽으면 숫자(30분) |
| 영어 | 고유명사·약어·식별자는 원문(Linux, LLM), 일반 단어는 한글(커밋, 리뷰) |
| 문장부호 | 마침표, 물음표, 긴 문장의 쉼표만 |

## 4. 제외 기준

| 이유 | 클립 수 | 예 |
|---|---|---|
| 빈 전사(무음, 박수, 데모 대기) | 41 | Shoyu_Vanilla_2026 라이브 데모 빌드 대기 18클립 |
| 영어 발표 속 한국어가 들어간 클립 | 19 | Ciarán 2026의 한국어 인사 |
| 한 클립 안에 한국어·영어 문장이 섞임 | 6 | "그거는 사샤한테 부탁하자. See, I'm giving…" |
| 일본어·한자가 섞임 | 3 | qiqihuang77 2026 |
| 알아들을 수 없거나 다른 언어(2025 검수·정리 중) | 5 | Joey 2, Ian_Wagner 1, 남정현 1, 김윤성 1 |
| **합계** | **74** | |

발표 단위로 넣지 않은 것

| 발표 | 이유 |
|---|---|
| Ian Wagner 2026 | val 발표자. 같은 목소리·주제가 train에 들어가면 val 점수가 부푼다 |
| Masafumi Ohta 2026 | 대부분 합성 음성(TTS) 데모 |
| 2026 개회사·폐회사 | 발표가 아님 |

## 5. 발표자별 구성

시간은 학습에 쓰는 클립 기준(분). 2026 홍민희·장형기·이성민·RichiH는 2025와 다른 발표다.

| 연도 | 발표자 | 종류 | 분할 | 전체 클립 | 사용 | 제외 | 한국어(분) | 영어(분) | 전사 | 사람 검수 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025 | Ian_Wagner | 발표 | **val** | 231 | 230 | 1 | 0.0 | 26.8 | WhisperX → Antigravity | O |
| 2025 | 남정현 | 발표 | **val** | 164 | 163 | 1 | 22.0 | 0.0 | WhisperX → Antigravity | O |
| 2025 | Harry_Yoo | 발표 | train | 149 | 148 | 1 | 26.4 | 0.0 | WhisperX → Antigravity | O |
| 2025 | Joey | 발표 | train | 79 | 77 | 2 | 0.0 | 11.2 | WhisperX → Antigravity |  |
| 2025 | Mac_Taylor | 발표 | train | 179 | 179 | 0 | 0.0 | 23.0 | WhisperX → Antigravity |  |
| 2025 | Masafumi_Ohta | 발표 | train | 162 | 162 | 0 | 0.0 | 23.3 | WhisperX → Antigravity | O |
| 2025 | Matthias_Geisler | 발표 | train | 232 | 232 | 0 | 0.0 | 28.1 | WhisperX → Antigravity |  |
| 2025 | RichiH | 키노트 | train | 110 | 109 | 1 | 0.0 | 21.7 | Antigravity |  |
| 2025 | 김성진 | 발표 | train | 182 | 182 | 0 | 26.8 | 0.0 | WhisperX → Antigravity |  |
| 2025 | 김윤성 | 발표 | train | 155 | 154 | 1 | 26.5 | 0.0 | WhisperX → Antigravity |  |
| 2025 | 김인제 | 발표 | train | 165 | 165 | 0 | 18.3 | 0.0 | WhisperX → Antigravity |  |
| 2025 | 김종민 | 발표 | train | 165 | 165 | 0 | 25.9 | 0.0 | WhisperX → Antigravity |  |
| 2025 | 유진의 | 발표 | train | 181 | 181 | 0 | 29.8 | 0.0 | WhisperX → Antigravity |  |
| 2025 | 이광춘 | 발표 | train | 148 | 148 | 0 | 27.8 | 0.0 | WhisperX → Antigravity |  |
| 2025 | 이성민 | 발표 | train | 229 | 229 | 0 | 27.5 | 0.0 | WhisperX → Antigravity |  |
| 2025 | 장형기 | 키노트 | train | 140 | 140 | 0 | 30.8 | 0.0 | Antigravity |  |
| 2025 | 한영빈 | 발표 | train | 195 | 195 | 0 | 29.6 | 0.0 | WhisperX → Antigravity |  |
| 2025 | 홍민희 | 키노트 | train | 104 | 104 | 0 | 20.0 | 0.7 | Antigravity |  |
| 2026 | 0xlet0_2026 | 발표 | train | 140 | 139 | 1 | 27.9 | 0.0 | Antigravity |  |
| 2026 | 22m-rft64_2026 | 발표 | train | 182 | 181 | 1 | 27.7 | 0.0 | Antigravity |  |
| 2026 | Ciaran_ORiordan_2026 | 발표 | train | 183 | 165 | 18 | 0.0 | 26.4 | Antigravity |  |
| 2026 | Howard_Van_Der_Wal_2026 | 발표 | train | 15 | 14 | 1 | 0.0 | 3.0 | Antigravity |  |
| 2026 | Jeena_2026 | 발표 | train | 150 | 150 | 0 | 0.0 | 33.0 | Antigravity |  |
| 2026 | RichiH_2026 | 발표 | train | 126 | 125 | 1 | 0.0 | 29.9 | Antigravity |  |
| 2026 | Sasha_Denisov_2026 | 발표 | train | 304 | 303 | 1 | 0.0 | 43.2 | Antigravity |  |
| 2026 | Shinji_Enoki_2026 | 발표 | train | 137 | 137 | 0 | 0.0 | 30.8 | Antigravity |  |
| 2026 | Shoyu_Vanilla_2026 | 발표 | train | 173 | 155 | 18 | 27.9 | 0.0 | Antigravity |  |
| 2026 | qiqihuang77_2026 | 발표 | train | 125 | 118 | 7 | 0.0 | 27.1 | Antigravity |  |
| 2026 | 고영진_2026 | 라이트닝 | train | 24 | 23 | 1 | 5.1 | 0.0 | Antigravity |  |
| 2026 | 김세웅_2026 | 발표 | train | 129 | 129 | 0 | 26.0 | 0.0 | Antigravity |  |
| 2026 | 김현서_2026 | 라이트닝 | train | 14 | 14 | 0 | 2.2 | 0.0 | Antigravity |  |
| 2026 | 문태훈_2026 | 라이트닝 | train | 22 | 22 | 0 | 5.1 | 0.0 | Antigravity |  |
| 2026 | 박찬웅_2026 | 발표 | train | 157 | 155 | 2 | 29.1 | 0.0 | Antigravity |  |
| 2026 | 유성균_2026 | 발표 | train | 183 | 182 | 1 | 28.2 | 0.0 | Antigravity |  |
| 2026 | 윤범진_2026 | 발표 | train | 160 | 151 | 9 | 26.9 | 0.0 | Antigravity |  |
| 2026 | 이성민_2026 | 발표 | train | 109 | 109 | 0 | 22.3 | 0.1 | Antigravity |  |
| 2026 | 이용재_2026 | 발표 | train | 253 | 253 | 0 | 27.7 | 0.0 | Antigravity |  |
| 2026 | 이주희_2026 | 발표 | train | 145 | 145 | 0 | 24.7 | 0.0 | Antigravity |  |
| 2026 | 임현수_2026 | 라이트닝 | train | 22 | 22 | 0 | 0.0 | 4.0 | Antigravity |  |
| 2026 | 장형기_2026 | 발표 | train | 141 | 138 | 3 | 3.7 | 24.1 | Antigravity |  |
| 2026 | 전길남_2026 | 발표 | train | 388 | 386 | 2 | 42.1 | 0.2 | Antigravity |  |
| 2026 | 추용혁_2026 | 발표 | train | 146 | 145 | 1 | 24.5 | 0.0 | Antigravity |  |
| 2026 | 홍민희_2026 | 발표 | train | 213 | 213 | 0 | 27.9 | 0.0 | Antigravity |  |

## 6. 알려진 문제

- **train 41명 중 39명은 사람이 검수하지 않았다.** Antigravity 전사를 그대로 썼다. 2026 데이터의 품질은 규칙 준수율과 WhisperX 대조로만 확인했다.
- **val 한국어(남정현) 정답에 습관어 누락이 있다.** 사람이 들어 본 10클립에서 모델이 더 쓴 "이제" 11개 중 8개가 실제 발화였다(Exp 8). 다시 듣고 고칠 예정이다.
- **검수 기준이 섞여 있다.** Harry_Yoo는 습관어 규칙을 정하기 전에 검수해 습관어가 적다.
- **용어집은 val 전사도 보며 만들었다.** 용어집 후처리 수치는 train에 나온 용어만 남겨 쟀다(Exp 12).
- **Shinji_Enoki_2026**은 비원어민 영어에 녹음 음량이 작아 Antigravity와 WhisperX 전사의 WER 차이가 36%다. 데이터에는 남겨 두었다(17a/17b에서 넣고 빼도 결과 차이 없음).
- **용량**: 레포 `.git`이 약 5.2GB다. `conf.wav` 일부가 GitHub 권장 크기(50MB)를 조금 넘는다(51~54MB).
