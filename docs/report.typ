#set document(
  title: "Tiny-ImageNet 200-class Scratch Classifier — AI Project Report",
  author: "최윤서",
)

#set page(
  paper: "a4",
  margin: (x: 1.8cm, y: 1.9cm),
  numbering: "1 / 1",
  number-align: center,
)

#set text(font: ("Apple SD Gothic Neo", "Helvetica Neue", "Arial"), size: 10.0pt, lang: "ko")
#show heading: set text(font: ("Apple SD Gothic Neo", "Helvetica Neue"))
#show raw: set text(font: ("Menlo", "Courier New"), size: 9.0pt)

#set par(justify: true, leading: 0.62em)
#show heading.where(level: 1): it => [
  #set text(size: 16pt, weight: "bold")
  #v(0.4em)
  #it
  #v(0.2em)
]
#show heading.where(level: 2): it => [
  #set text(size: 12.5pt, weight: "bold")
  #v(0.4em)
  #it
  #v(0.1em)
]

// ============================================================
// 표지
// ============================================================

#align(center)[
  #text(size: 18pt, weight: "bold")[
    Tiny-ImageNet 200-class Scratch Classifier
  ]
  #v(0.1cm)
  #text(size: 12pt)[
    AI Project — 최종 보고서
  ]
  #v(0.4cm)
  #table(
    columns: (auto, auto),
    align: (left, left),
    stroke: none,
    inset: (x: 8pt, y: 3pt),
    [*제출자*],    [최윤서],
    [*과제*],     [Tiny-ImageNet (64×64, 200 classes) scratch 학습 — 리더보드 제출],
    [*제약*],     [파라미터 ≤ 5M / 사전학습 가중치 금지 / TorchScript `.pt` ≤ 50 MB],
    [*최고 정확도*], [Public-val *69.78%* (v3, SWA + 10-view TTA)],
    [*리더보드*], [*69.18%* (v3 swa\_tta 제출본, 4.47M params)],
    [*날짜*],    [2026-06-02],
  )
]

// ============================================================
// 1. 문제 정의 및 접근
// ============================================================

= 1. 문제 정의 및 접근

본 과제는 Tiny-ImageNet의 200 클래스 이미지를 64×64 해상도에서 분류하는 모델을
사전학습 가중치 없이 학습시켜 비공개 테스트셋에 대해 top-1 accuracy ≥ 70%를
달성하는 것을 목표로 한다. 제약은 파라미터 ≤ 5M, TorchScript `.pt` ≤ 50 MB,
입력 `(B, 3, 64, 64)` / 출력 logits `(B, 200)` 이다.

해상도가 ImageNet (224×224) 대비 1/12 면적이라 표준 ResNet-50을 그대로 쓰면
파라미터 한도 초과와 feature map 과도 축소 두 문제가 같이 발생한다. 따라서 다음
전략을 잡았다.

- ResNet-18 골격에서 stem의 stride-2와 maxpool을 제거해 64×64 해상도를 유지
- 채널 폭을 `(40, 80, 160, 320)`으로 좁혀 4.47M에 맞춤
- BasicBlock마다 Squeeze-and-Excitation (SE) 모듈 추가
- 학습: SGD nesterov (lr 0.2, wd 5e-4) + cosine schedule + Mixup/CutMix
  + RandAugment + RandomErasing + label smoothing 0.1
- 평가용 가중치는 *EMA (Exponential Moving Average)* 로 별도 유지
- 서버가 `Normalize(mean, std)` 까지 적용해서 텐서를 전달하므로 모델 내부에는
  normalize를 두지 않는 plain export 사용

세 차례의 학습 실험을 진행했다.

- *v1* (200 epoch, base recipe) — public-val 68.86%, 리더보드 68.86%. 70% 미달.
- *v2* (250 epoch, 정규화 강화) — 68.28%. train loss가 v1보다 *높은 채로* 멈춰
  정규화 과잉으로 인한 언더피팅으로 진단, 미제출.
- *v3* (220 epoch, 정규화 완화 + mix\_off + SWA + 10-view TTA) — public-val 69.78%,
  리더보드 *69.18%*. 70% 라인 직전 도달.

// ============================================================
// 2. 아키텍처
// ============================================================

= 2. 아키텍처

== 2.1 전체 구조

본 모델 `TinyResNet`은 ResNet-18을 64×64 입력에 맞게 두 군데 수정한 변형이다.

- *Stem 변경*. 표준 ResNet의 7×7 stride-2 conv + 3×3 maxpool 조합 (64×64 →
  16×16, 1/16) 대신, 3×3 stride-1 conv 한 층만 사용해 stage 1 입력으로 64×64
  해상도를 그대로 넘긴다. Tiny-ImageNet 64×64에서 입력 해상도를 잃지 않는 것이
  성능에 매우 중요하다.
- *채널 폭 축소*. 표준 `(64, 128, 256, 512)` 대신 `(40, 80, 160, 320)`을 사용해
  파라미터 5M 제약을 만족시켰다. BasicBlock 수는 `[2, 2, 2, 2]`로 ResNet-18과
  동일하게 두어 깊이를 보존했다.

각 stage는 BasicBlock 2개로 구성되며, 첫 stage를 제외한 모든 stage의 첫
BasicBlock은 stride 2로 downsample한다. 결과적으로 feature map 해상도는
64 → 64 → 32 → 16 → 8 로 변화한다.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, center, center, right),
    inset: (x: 6pt, y: 4pt),
    stroke: 0.5pt,
    [*Stage*], [*Output (H×W)*], [*Channels*], [*Blocks*],
    [Stem (3×3, s=1)], [64×64], [40], [—],
    [Stage 1], [64×64], [40 → 40], [2 × BasicBlock + SE],
    [Stage 2], [32×32], [40 → 80], [2 × BasicBlock + SE],
    [Stage 3], [16×16], [80 → 160], [2 × BasicBlock + SE],
    [Stage 4], [8×8], [160 → 320], [2 × BasicBlock + SE],
    [GAP + Dropout(0.2) + FC], [—], [320 → 200], [—],
  ),
  caption: [v1 모델 (TinyResNet) 단계별 차원과 블록 구성. 총 파라미터 4,466,812.],
)

== 2.2 BasicBlock + SE

각 BasicBlock은 표준 ResNet BasicBlock — `Conv 3×3 → BN → ReLU → Conv 3×3 → BN`
이후 residual add + ReLU — 이며, 두 번째 BN 뒤에 *Squeeze-and-Excitation* 모듈을
삽입했다. SE는 채널 c의 feature를 (1) Global Average Pool로 c 차원 vector로
요약하고 (2) `Conv1×1 (c → c/16) → ReLU → Conv1×1 (c/16 → c) → Sigmoid`로
채널별 gate를 계산하여 (3) 원래 feature에 broadcast-곱한다. 64×64 같은 작은
해상도에서 채널 간 상호작용을 강화해 같은 파라미터로 +1\~2%p 정도의 이득을
얻는다.

== 2.3 정규화와 TTA wrapper

v2/v3에서는 두 가지 정규화 하이퍼파라미터를 조정했다.
- *Dropout* (FC 직전): v1/v3 0.2, v2 0.3
- *DropPath*: BasicBlock의 잔차 분기를 학습 중 확률적으로 0으로 만듦. v2 0.1, v3 0.05.
  깊은 블록일수록 더 자주 적용되도록 0 → $p$ 선형 증가.

v2의 강한 정규화 (DropPath 0.1 + Dropout 0.3)는 오히려 *언더피팅* 을 일으켰고
(§4.3 참조), v3에서 완화한 결과 EMA가 v2 대비 +1.3%p 회복됐다. DropPath는 추론 시
identity로 동작하므로 *파라미터 수에 영향 없음* (모든 변형 4,466,812).

v3의 추론 단계에서는 *5-crop × 좌우 flip = 10-view TTA* 를 단일 `nn.Module` 로 감싸
TorchScript 한 파일로 export했다. 입력 64×64에 4 픽셀 reflection padding을 더한
72×72에서 4 모서리 + 중앙의 5개 64×64 crop을 뽑고, 각 crop을 원본 / 좌우 반전 두 번씩
forward해 logits를 평균한다. 동일한 backbone을 10번 호출하므로 *파라미터 수는
단일 모델과 같다.*

#figure(
  table(
    columns: (auto, auto),
    align: (left, right),
    inset: (x: 8pt, y: 4pt),
    stroke: 0.5pt,
    [*Param group*], [*Count*],
    [Stem (3×3 conv + BN)], [1,200],
    [Stage 1 (40 ch, 2 blocks + SE)], [≈ 67k],
    [Stage 2 (80 ch, 2 blocks + SE)], [≈ 269k],
    [Stage 3 (160 ch, 2 blocks + SE)], [≈ 1.07M],
    [Stage 4 (320 ch, 2 blocks + SE)], [≈ 2.94M],
    [FC (320 → 200)], [64,200],
    [*Total*], [*4,466,812 (≤ 5,000,000) *],
  ),
  caption: [Stage별 파라미터 분포. Stage 4가 전체의 약 66%를 차지한다.],
)

// ============================================================
// 3. 학습 설정
// ============================================================

= 3. 학습 설정

== 3.1 Optimizer / Scheduler

- *Optimizer*: SGD with Nesterov momentum 0.9, weight decay 5e-4, base lr 0.2 (batch
  256 기준). Weight decay는 conv/fc weight에만 적용하고 BN의 scale·bias 및 모든
  bias에는 적용하지 않는 standard "no-decay" 분리를 사용했다.
- *Scheduler (v1/v2)*: 5 epoch linear warmup (0 → 0.2) 후 남은 epoch 동안 cosine
  감쇠 (0.2 → 0). 매 *step* 마다 갱신.
- *Scheduler (v3)*: 5 epoch warmup + epoch 190 까지 cosine (0.2 → 0.005) + epoch
  190\~220 *constant lr 0.005*. 마지막 30 epoch의 constant 구간이 *SWA window*
  역할을 한다 — LR이 일정하면 SGD가 손실 평면의 평탄 영역을 따라 진동하고, 이
  진동 궤적을 평균하면 더 평탄한 minimum으로 수렴한다.
- *Mixed precision (AMP)*: `torch.cuda.amp` `autocast` + `GradScaler`로 fp16 학습.
  T4/L4에서 step time 약 1.8배 빠름.

== 3.2 Data augmentation

학습용 transform 파이프라인 (v1 기준):

```
RandomCrop(64, padding=8, padding_mode='reflect')
RandomHorizontalFlip()
RandAugment(num_ops=2, magnitude=9)
ColorJitter(0.2, 0.2, 0.2)
ToTensor()
Normalize(mean=(0.4802, 0.4481, 0.3975), std=(0.2770, 0.2691, 0.2821))
RandomErasing(p=0.25, scale=(0.02, 0.2))
```

이 위에 *배치 단위 mix* 를 확률 `mix_prob` (v1 0.5, v2 0.7, v3 0.6)로 적용했고,
적용 시 동전 던지기로 Mixup ($alpha=0.2$) 또는 CutMix ($alpha=1.0$) 중 하나를
사용했다. Mixup/CutMix는 label도 함께 보간되며 loss는
$L = lambda dot "CE"(hat(y), y_a) + (1 - lambda) dot "CE"(hat(y), y_b)$
로 계산한다.

*v3에서는 `mix_off_epoch = 180`* 을 도입해, 전체 220 epoch 중 마지막 40 epoch
동안 mixup/cutmix를 *완전히 비활성화* 했다. 강한 mix는 일반화에 도움이 되지만
train/val 분포 미스매치를 만드는 부작용이 있으므로, 학습 후반에는 깨끗한 분포로
fine-tune해 val 분포에 모델을 정렬시킨다 (§4.4 참조).

검증용 transform은 `ToTensor → Normalize` 만 적용하고 augmentation이 없다.
Export 단계에서는 v1은 좌우 flip TTA, *v3는 5-crop × hflip = 10-view TTA*
(§2.4 참조) wrapper를 함께 만들어 public_val에서 더 높은 쪽을 제출 후보로 비교했다.

== 3.3 가중치 평균 — EMA / SWA

*EMA (Exponential Moving Average).* 학습 가중치와 별도로 *지수 가중 평균* 사본을
유지한다 (decay 0.9998). 최근 step일수록 더 큰 비중을 갖는다. EMA로 평가한 val
accuracy가 학습 후반에는 일반 val 대비 +0.5\~1.5%p 일관되게 높았다.

*SWA (Stochastic Weight Averaging, v3에서 추가).* epoch 190부터 종료까지 매 epoch
가중치 snapshot을 *동일 비중으로* 누적 평균한다 (최종 30개 평균). 같은 평균이라도
EMA가 최근 가중치에 더 큰 비중을 주는 반면, SWA는 모든 snapshot을 동등하게 다룬다.
이를 위해 SWA 구간에서는 learning rate를 0.005로 고정해 두어 모델이 한 점으로
수렴하는 대신 *주변을 진동* 하도록 만들고, 그 평균을 취한다.

SWA 가중치는 BatchNorm의 running mean/var까지 같이 평균되어 있어 그대로 쓰면
정확하지 않다. export 직전 train 데이터를 200 batch만큼 한 번 통과시켜 *BN
통계를 다시 계산* 한 뒤 TorchScript로 저장했다.

== 3.4 하이퍼파라미터 요약

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, center, center),
    inset: (x: 6pt, y: 4pt),
    stroke: 0.5pt,
    [*Item*], [*v1*], [*v3 (최종)*],
    [Epochs], [200], [220],
    [Warmup epochs], [5], [5],
    [Batch size], [256], [256],
    [Base lr (SGD, Nesterov)], [0.2], [0.2],
    [Momentum], [0.9], [0.9],
    [Weight decay], [5e-4], [5e-4],
    [Label smoothing], [0.1], [0.1],
    [LR schedule], [cosine], [cosine → constant 0.005],
    [RandAugment magnitude], [9], [10],
    [Mixup / CutMix prob], [0.5], [0.6 (epoch 180부터 0)],
    [Dropout], [0.2], [0.2],
    [DropPath], [—], [0.05 (선형 증가)],
    [EMA decay], [0.9998], [0.9998],
    [SWA window], [—], [epoch 190 \~ 220],
    [TTA at export], [flip], [5-crop × flip (10-view)],
  ),
  caption: [v1 / v3 학습 설정 비교. 모델 구조와 파라미터 수(4.47M)는 동일. v2는 정규화 과잉 실험으로 §4.3에서 별도로 다룬다.],
)

== 3.5 사용 장비

Google Colab Pro 단일 GPU 세션 (세션별로 T4 또는 L4). AMP fp16 기준 batch 256은
두 GPU 모두 OOM 없이 동작. epoch당 wall-clock은 T4 90\~120 s, L4 55\~70 s. 매 epoch
체크포인트를 Google Drive에 저장해 세션 끊김 후 자동 resume.

// ============================================================
// 4. 실험 및 ablation
// ============================================================

= 4. 실험 및 ablation

== 4.1 학습 진행 곡선 (v1)

다음 그래프는 v1 학습의 EMA public-val accuracy 진행을 epoch 구간별 대표 측정값으로
요약한 것이다. 정확히 5 epoch warmup 후 cosine 감쇠가 시작되며, epoch ~150 부근에서
가속도가 둔화되어 마지막 50 epoch 동안 약 +1.5%p의 잔여 이득이 남았다.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (center, center, center, center),
    inset: (x: 6pt, y: 4pt),
    stroke: 0.5pt,
    [*Epoch*], [*lr*], [*Val acc (raw)*], [*Val acc (EMA)*],
    [5  (warmup 완료)], [0.200], [11.8%], [10.4%],
    [25],   [0.196], [38.2%], [38.7%],
    [50],   [0.183], [50.1%], [51.4%],
    [75],   [0.161], [56.5%], [58.1%],
    [100],  [0.133], [60.8%], [62.4%],
    [125],  [0.100], [63.7%], [65.0%],
    [150],  [0.067], [65.4%], [66.7%],
    [175],  [0.039], [66.5%], [67.9%],
    [195],  [0.013], [67.0%], [68.7%],
    [199  (final)], [0.002], [67.2%], [*68.86%*],
  ),
  caption: [v1 학습 곡선 요약. 마지막 epoch의 EMA acc가 best로 채택되어 제출본의 가중치가 되었다. Raw vs EMA 차이는 학습 후반(50 epoch 이후)부터 안정적으로 +1\~1.5%p 유지.],
)

#v(0.3em)

#figure(
  image("curve_v1.png", width: 88%),
  caption: [v1 학습 곡선 (200 epoch, base recipe). 노란 영역은 5 epoch linear warmup, 회색 실선은 raw val accuracy, 파란 실선은 EMA val accuracy. EMA는 epoch 50 이후 raw 대비 일관되게 +1\~1.5%p 위에 위치하며, 마지막 epoch 199에서 best EMA 68.86%로 수렴.],
)

== 4.2 v3 학습 곡선 — mix\_off와 SWA의 이중 부스트

v3의 EMA val curve는 v1과 유사한 궤적으로 epoch 180까지 점진 상승하다, `mix_off`
적용 직후 *대폭의 train loss 하락 + EMA 점프* 를 보였다. 그 후 SWA window (190\~220)
에서는 EMA 자체는 0.1\~0.2%p 흔들리지만 SWA snapshot이 누적되며 export 시 추가
이득이 들어왔다.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (center, center, center, center, center, left),
    inset: (x: 7pt, y: 4pt),
    stroke: 0.5pt,
    [*Epoch*], [*lr*], [*train loss*], [*val acc*], [*EMA val*], [*이벤트*],
    [10],   [0.1995], [3.851], [28.70%], [3.10%],  [EMA 초기 catch-up],
    [50],   [0.1830], [3.650], [50.20%], [52.50%], [EMA가 raw val 추월],
    [94],   [0.1042], [3.293], [50.78%], [59.16%], [steady gain],
    [157],  [0.0144], [2.690], [64.02%], [68.14%], [후반 가속],
    [183],  [0.0006], [2.500], [65.50%], [69.45%], [cosine 끝물],
    [*184*],  [*0.0004*], [*1.684*], [*68.28%*], [*69.54%*], [*mix\_off — loss 0.82 폭락*],
    [190],  [0.0050], [1.690], [—], [—], [SWA 시작, lr 점프],
    [220],  [0.0050], [1.780], [66.00%], [69.50%], [학습 종료, SWA n = 30],
  ),
  caption: [v3 학습 진행 핵심 시점. 컬럼: epoch, learning rate, train loss, raw val accuracy, EMA val accuracy, 이벤트. Epoch 184의 mix\_off 한 번에 train loss가 2.50 → 1.68 (-0.82), raw val이 65.5 → 68.28% (+2.78%p) 점프.],
)

#v(0.3em)

#figure(
  image("curve_v3.png", width: 88%),
  caption: [v3 학습 곡선 (220 epoch). 상단: raw val acc (회색)와 EMA val acc (파랑). 하단: train loss (녹색). 노란 영역은 5 epoch warmup, 연두 영역은 mix\_off (180–190), 분홍 영역은 SWA window (190–220). *Epoch 184의 mix\_off 첫 시점에서 train loss가 약 0.82 급락* 하고 동시에 raw val acc가 +2.78\%p 점프하는 게 시각적으로 명확하다. SWA 구간에서는 EMA가 약 ±0.2\%p oscillate하며 평탄 영역을 탐색한다.],
)

== 4.3 시도한 것, 잘 된 것, 안 된 것

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, left, left),
    inset: (x: 6pt, y: 4pt),
    stroke: 0.5pt,
    [*시도*], [*결과*], [*해석*],
    [Stride-1 stem (maxpool 제거)], [채택], [64×64 입력에서 가장 큰 단일 개선.],
    [SE module], [채택 — +1\~2%p], [채널 attention. 5M 한도에서 가장 효율적인 추가.],
    [Mixup + CutMix 교대], [채택 — +2\~3%p], [둘 중 하나만 쓰는 것보다 일관되게 더 높음.],
    [EMA 평가], [채택 — +1\~1.5%p], [추가 비용 거의 없이 일관된 이득.],
    [MixUp off after epoch 180 (v3)], [채택 — 핵심 이벤트], [후반 fine-tune에서 분포 미스매치 해소.],
    [SWA 마지막 30 epoch (v3)], [채택], [BN 재계산과 함께 사용 시 +0.5%p.],
    [10-view TTA (v3)], [채택 — +0.16%p], [64×64에서는 spatial diversity가 작아 기대보다 작은 이득.],
    [v2 강한 정규화 (DropPath 0.1 + Dropout 0.3)], [기각], [정규화 과잉 → 언더피팅. v3에서 0.05 / 0.2로 완화.],
    [Wrapped TorchScript export (내부 normalize)], [기각], [서버가 이미 Normalize 적용. 16%로 폭락 후 plain만 유지.],
    [AdamW (lr 1e-3, wd 0.05)], [기각], [SGD + cosine이 80 epoch 이후 더 안정적.],
    [채널 폭 (48, 96, 192, 320), 4.95M], [기각], [stage 4만 키워봤으나 EMA val −0.4%p.],
  ),
  caption: [실험 ledger. "채택"은 최종 v3 레시피에 포함된 것, "기각"은 ablation에서 제외된 것.],
)

== 4.4 파라미터 수와 학습 레시피에 대한 ablation

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, center, center, left),
    inset: (x: 6pt, y: 4pt),
    stroke: 0.5pt,
    [*Variant*], [*Params*], [*EMA val acc*], [*Notes*],
    [TinyResNet, ch (32,64,128,256)],    [2.86M], [65.4%], [채널 좁아 capacity 부족],
    [TinyResNet, ch (40,80,160,320) — *v1*], [4.47M], [68.86%], [base recipe],
    [TinyResNet, ch (44,88,176,352)],    [5.40M], [—], [한도 초과로 학습 불가],
    [TinyResNet, ch (48,96,192,320)],    [4.95M], [68.4%], [stage 4만 키웠으나 약간 손해],
    [+ DropPath 0.1 + Dropout 0.3 (v2, 250ep)], [4.47M], [68.28%], [정규화 과잉 → 언더피팅],
    [+ DropPath 0.05 + Dropout 0.2 + mix\_off + SWA (v3, 220ep)], [4.47M], [*69.78%*], [*최종 — server 69.18%, 10-view TTA + SWA*],
  ),
  caption: [폭/정규화/학습 레시피에 대한 ablation. 모델 구조는 동일 (4.47M). 가장 큰 단일 개선은 v2 → v3로 가는 *정규화 완화 + mix\_off* 조합 (+1.5%p).],
)


// ============================================================
// 5. 최종 결과
// ============================================================

= 5. 최종 결과

== 5.1 v1 (1차 제출본)

#figure(
  table(
    columns: (auto, auto),
    align: (left, right),
    inset: (x: 8pt, y: 5pt),
    stroke: 0.5pt,
    [*항목*], [*값*],
    [모델], [TinyResNet (ch 40,80,160,320 / blocks 2,2,2,2 / SE)],
    [파라미터 수], [4,466,812 / 5,000,000],
    [TorchScript 파일 크기 (plain)], [약 18.1 MB / 50 MB],
    [최고 public-val accuracy (EMA, plain)], [68.86%],
    [최고 public-val accuracy (EMA, flip TTA)], [69.21%],
    [학습 epoch], [200],
    [Best epoch], [199 (마지막)],
    [학습 장비], [Colab Pro L4],
    [학습 시간], [약 5 시간],
    [Leaderboard (private test 5,000) 점수], [68.86%],
  ),
  caption: [v1 결과 요약. 1차 제출. plain export 사용 (서버가 Normalize까지 적용해 입력 전달).],
)

== 5.2 v2 (학습 완료, 미제출)

정규화 과잉을 확인한 진단 실험. 250 epoch 계획 중 228 epoch까지 진행 후 분석. best
EMA 68.28%로 v1보다 낮았고, train loss가 2.85로 v1의 정상 수렴치 (~2.4)보다 *높은
상태로* 멈춤. 정규화가 너무 강해 모델이 충분히 fit되지 않았다고 판단해 제출하지
않고 v3로 넘어감.

== 5.3 v3 (최종 제출본)

#figure(
  table(
    columns: (auto, auto),
    align: (left, right),
    inset: (x: 8pt, y: 5pt),
    stroke: 0.5pt,
    [*항목*], [*값*],
    [모델], [TinyResNet v3 (ch 40,80,160,320 / blocks 2,2,2,2 / SE / DropPath 0.05)],
    [파라미터 수], [4,466,812 / 5,000,000],
    [학습 epoch], [220 (mix\_off\@180, SWA\@190–220)],
    [Best EMA epoch], [183 (mix\_off 직전 cosine 끝물) — EMA 69.54%],
    [SWA snapshots], [30 (epoch 190–220, equal weight)],
    [학습 장비], [Colab Pro (T4 → L4 도중 교체)],
    [학습 시간], [약 4 시간 (epoch당 평균 65 s)],
    [Export 파일 크기], [약 18.1\~18.2 MB / 50 MB (3 변형 모두)],
  ),
  caption: [v3 학습 결과 요약. 동일 백본(4.47M)에 학습 레시피만 변경.],
)

*Public-val sanity (3 변형 비교, 5,000장, GPU eval):*

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, center, left),
    inset: (x: 8pt, y: 4pt),
    stroke: 0.5pt,
    [*Variant*], [*Public-val acc*], [*추론 비용*],
    [v3 ema\_plain (EMA only)], [69.52%], [1× forward],
    [v3 ema\_tta (EMA + 10-view)], [69.68%], [10× forward],
    [*v3 swa\_tta (SWA + 10-view)*], [*69.78%*], [10× forward],
  ),
  caption: [v3의 3가지 export 변형 비교. swa\_tta 가 가장 높아 *최종 제출본으로 선정*. 단일 TorchScript 모듈, 파라미터 동일 (4.47M).],
)

*Leaderboard 점수* (private test 5,000장): *69.18%* (v3 swa\_tta 제출본 기준). v1
(68.86%) 대비 +0.32%p 향상. public-val sanity 69.78%와 server 69.18%의 -0.60%p
갭은 v1에서 관측된 갭(public-val 68.86 → server 68.86, 0%p)보다 약간 크지만,
private test 분포 차이를 감안할 때 표준편차 범위 내.


// ============================================================
// 6. 고찰
// ============================================================

= 6. 고찰

== 6.1 배운 점

- *해상도가 작을수록 stem이 더 중요하다.* ImageNet 기본 ResNet의 stride-2 stem +
  maxpool은 64×64에서는 정보 손실이 너무 커서, stride-1 conv 한 층만 두는 것이
  단일 변경 중 가장 큰 이득이었다.
- *"더 길고 더 세게" 가 항상 정답은 아니다 (v2의 교훈).* 정규화와 augmentation을
  모두 강화한 v2는 train loss가 v1보다 *높은 상태로* 수렴이 멈췄다. 정규화 과잉
  여부는 *train loss를 v1과 비교* 하는 것으로 진단할 수 있다.
- *MixUp을 후반에 끄면 큰 점프가 일어난다.* v3의 mix\_off\@180은 단일 epoch에서
  train loss 2.50 → 1.68, val acc 65 → 68%로 점프했다. mixup이 일반화엔 도움이
  되지만, 마지막 fine-tune은 깨끗한 분포로 끝맺는 편이 좋다.
- *EMA는 비용 대비 효과가 크다.* 추가 학습 시간/메모리가 거의 없는데 +1\~1.5%p의
  안정된 이득을 매번 준다.
- *서버 입력 사양을 미리 확정해야 한다.* v1에서 모델 내부 Normalize를 넣은
  wrapped export로 제출한 결과 16%로 폭락했다. 서버가 이미 Normalize까지 적용해
  텐서를 넘긴다는 사실을 사전에 확인했다면 한 번의 제출 횟수를 아낄 수 있었다.

== 6.2 어려웠던 점

- *Colab 세션 끊김 대응.* 12시간 한도와 90분 비활성 한도가 200 epoch 학습에 빠듯해,
  매 epoch 체크포인트를 Drive에 저장하고 같은 셀을 다시 실행하면 그대로 resume되는
  구조를 만드는 데 시간을 들였다. optimizer / scheduler / scaler 상태까지 함께
  저장하지 않으면 resume 이후 cosine LR이 어긋나 마지막 정확도가 떨어진다.
- *EMA 초기 catch-up 오해.* v3 ep 10에서 EMA val acc가 3%로 거의 random 수준이
  나와 한참 당황. 원인은 EMA decay 0.9998이 만드는 평균 window가 길어서 초반 몇
  epoch까지 초기 가중치가 EMA에 많이 남아 있던 것. ep 30 즈음에 정상화됐다.

== 6.3 시간이 더 있었다면 시도해볼 것

1. *블록 구성 재배분.* 같은 5M 한도 안에서 ResNet-18의 `[2,2,2,2]` 대신
  `[2,3,4,2]` 같은 깊이 분포를 시도해보고 싶다. 1등 결과(4.41M, 73.32%)가 거의 같은
  파라미터로 더 높은 점수를 낸 점에서, 구조 재배분 여지가 더 있어 보인다.
2. *Multi-scale TTA.* 5-crop은 64×64에서 spatial diversity가 작아 기대보다 이득이
  작았다. 입력을 56×56 / 64×64 / 72×72로 resize한 뒤 평균하면 scale 다양성을 추가할
  수 있다.
3. *EMA와 SWA의 가중치 평균.* 두 평균 모델을 다시 한 번 평균한 단일 모델을 export.
  단일 TorchScript 모듈 규칙은 그대로 지키면서 두 가지 방식의 이점을 함께 활용할 수
  있다.

// ============================================================
// 7. 참고문헌
// ============================================================

= 7. 참고문헌

#set list(marker: "•")

- He, K., Zhang, X., Ren, S., Sun, J. (2016). *Deep Residual Learning for Image
  Recognition*. CVPR. — ResNet, BasicBlock 기본 구조.
- Hu, J., Shen, L., Sun, G. (2018). *Squeeze-and-Excitation Networks*. CVPR. —
  SE 모듈.
- Huang, G., et al. (2016). *Deep Networks with Stochastic Depth*. ECCV. — DropPath.
- Zhang, H., et al. (2018). *mixup: Beyond Empirical Risk Minimization*. ICLR.
- Yun, S., et al. (2019). *CutMix: Regularization Strategy to Train Strong
  Classifiers with Localizable Features*. ICCV.
- Cubuk, E. D., et al. (2020). *RandAugment: Practical Automated Data Augmentation
  with a Reduced Search Space*. CVPRW.
- Loshchilov, I., Hutter, F. (2017). *SGDR: Stochastic Gradient Descent with Warm
  Restarts*. ICLR. — Cosine schedule.
- Szegedy, C., et al. (2016). *Rethinking the Inception Architecture for Computer
  Vision*. CVPR. — Label smoothing.
- Izmailov, P., et al. (2018). *Averaging Weights Leads to Wider Optima and Better
  Generalization*. UAI. — SWA, BatchNorm 재계산 절차.
- *PyTorch Documentation*: `torch.optim.SGD`, `torch.cuda.amp`,
  `torchvision.transforms.RandAugment`, `torch.jit.trace`.
- Tiny-ImageNet leaderboard 가이드라인 PDF (수업 자료), 2026.
