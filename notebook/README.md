# Colab GPU 학습 환경 — 사용 가이드

Tiny-ImageNet 200 클래스, scratch 학습. 목표 정확도 **70%+**.

---

## 0. 산출물 위치

```
AI PROJECT/
├── docs/Guidelines — AI Project.pdf
├── student_data/              # 원본 데이터셋 (train 200 cls, public_val 5k)
├── student_data.zip           # ← Drive 업로드용 (205 MB, 자동 생성됨)
└── notebook/
    ├── train_tiny_imagenet.ipynb   # ← Colab에서 열 노트북
    └── README.md                    # (이 파일)
```

## 1. Google Drive 준비

1. 브라우저에서 [Google Drive](https://drive.google.com) 접속
2. 새 폴더 생성: **`AI_PROJECT`** (`MyDrive/AI_PROJECT/`)
3. 방금 생성된 `student_data.zip` (205 MB)을 이 폴더에 업로드
   - 업로드는 회선에 따라 5~15분 소요
   - Drive 데스크톱 앱을 쓰면 폴더에 떨군 뒤 자동 동기화

업로드 완료 후 Drive에서 다음 구조 확인:
```
MyDrive/AI_PROJECT/student_data.zip
```

## 2. Colab 노트북 열기

방법 A — 직접 업로드:
1. [Google Colab](https://colab.research.google.com) 접속
2. `파일` → `노트북 업로드` → `notebook/train_tiny_imagenet.ipynb` 선택

방법 B — Drive 경유 (재실행 편함):
1. `notebook/train_tiny_imagenet.ipynb`를 `MyDrive/AI_PROJECT/`에 업로드
2. Drive에서 더블클릭 → `Google Colaboratory`로 열기

## 3. GPU 런타임 설정 (중요)

노트북 상단 메뉴에서:

- `런타임` → `런타임 유형 변경`
- **하드웨어 가속기: GPU**
- (가능하면) GPU 유형: **T4 / L4 / A100** 중 빠른 것
- 저장

확인: 1번 셀에서 `!nvidia-smi` 실행 → GPU 정보가 출력되어야 함.

> Colab 무료 등급은 T4. Colab Pro/Pro+ 가입시 L4·A100 우선 배정.

## 4. 노트북 실행

위에서 아래로 셀을 순서대로 실행하면 됩니다.

1. **GPU 확인 & Drive mount** — Drive 인증 1회 필요
2. **데이터 unzip** — `ZIP_PATH` 변수만 본인 경로에 맞춰 수정 (기본값 그대로면 OK)
3. **Imports & 설정** — 하이퍼파라미터 한눈에
4. **Dataset/DataLoader**
5. **모델 정의** — 파라미터 수 (`≤ 5,000,000`) 자동 검증
6. **학습 유틸**
7. **학습 루프** — T4 기준 1 epoch ≈ 90~120s, 200 epoch ≈ 5~7시간
   - 매 epoch마다 `Drive/AI_PROJECT/ckpt/last.pt`에 자동 저장
   - 세션 끊겨도 다시 7번 셀 재실행 시 이어서 학습
8. **TorchScript export** — `Drive/AI_PROJECT/my_model.pt` 생성
9. **로컬 다운로드** — `.pt` 파일 받기
10. (선택) 소스 코드 정리 — 제출시 함께 업로드 필요

## 5. 정확도 70% 달성을 위한 팁

기본 레시피로 보통 `EMA val acc 65~70%` 수준. 70% 안정적으로 넘으려면:

| 항목 | 시도해볼 것 |
|---|---|
| epoch | 200 → 300 (더 길게) |
| label smoothing | 0.1 → 0.05 |
| RandAugment | `magnitude` 9 → 11 |
| 채널 폭 | `(44,88,176,352)` → `(48, 96, 192, 320)` 등 (≤ 5M 유지) |
| optimizer | SGD → AdamW (lr 1e-3, wd 0.05) |
| 입력 해상도 | 64×64 그대로 (서버 평가 spec) |

`CFG` 딕셔너리에서 바로 조정 가능. 변경 후 `best_ema.pt` 비교하면서 ablation.

## 6. 세션 끊김 대응

- Colab 무료는 12시간 / 비활성 90분 한도 → 학습 도중 끊길 수 있음
- 체크포인트는 **Drive에 저장**되므로, 재접속 후 노트북 위에서 아래로 다시 실행하면 7번 셀이 자동 resume
- 단 GPU가 다른 종류로 잡힐 수 있어 epoch 시간이 달라질 수 있음

## 7. 제출

1. `my_model.pt` 다운로드 (9번 셀)
2. 사이즈 ≤ 50MB, 파라미터 ≤ 5M, output shape `(1, 200)` 확인 (8번 셀에서 자동 검증)
3. 노트북을 `.py`로 export (`파일 → 다운로드 → .py`) 또는 핵심 코드만 추려서 `model.py` + `train.py`로 정리 → `source.zip`
4. 리더보드에 `.pt`와 소스 함께 업로드
5. 보고서(PDF)도 마감 전까지 별도 업로드

## 8. 트러블슈팅

- **`zip을 찾을 수 없음`** → `ZIP_PATH` 변수 경로 확인. Drive 폴더명/파일명 대소문자 일치 필수.
- **CUDA OOM** → `CFG['batch_size']`를 256 → 128로
- **DataLoader 너무 느림** → `num_workers`를 4 → 2로 (Colab는 코어 수가 적음)
- **첫 epoch 시간이 매우 길다** → 정상. JIT/cudnn benchmark 워밍업 + 데이터 캐싱
- **EMA acc가 일반 val acc보다 낮다** → 학습 초반엔 정상. 50 epoch 이후로 EMA가 앞서야 함
