# 학교 문의 이메일 초안 (영어)

> 받는 사람: 담당 교수님 / 조교 (TA)
> 보낸 사람: 본인
> 사용처: `.pt` 제출 전, 서버 평가 입력 사양 확인

---

## Subject
```
[AI Project] Question on input tensor specification for server-side evaluation
```

## Body

```
Dear Professor (or TA),

I am preparing my TorchScript submission for the AI Project (Tiny-ImageNet
leaderboard) and would like to confirm the exact tensor format that the
grading server feeds into the submitted model.

The guidelines state that the input shape is (B, 3, 64, 64) and that
inference is run with model.eval() and torch.no_grad(), batch size 64.
However, the expected value range and normalization are not specified.

Could you confirm which of the following the server passes to model(x)?

  (a) Float tensor in [0.0, 1.0]  — i.e. only transforms.ToTensor() applied
  (b) Float tensor normalized with the Tiny-ImageNet mean/std
      (mean = (0.4802, 0.4481, 0.3975), std = (0.2770, 0.2691, 0.2821))
  (c) Raw uint8 tensor in [0, 255]
  (d) Something else (please specify)

If (b), could you also share the exact mean/std values used, since
different references use slightly different ones?

The reason for the question is that my model performs internal
normalization, so I would like to make sure the submitted .pt file
matches the server's preprocessing exactly to avoid an unintended
accuracy drop.

Thank you for your time.

Best regards,
[Your Name]
[Student ID]
```

---

## 짧은 한국어 버전 (필요 시)
```
교수님 안녕하세요,

AI 프로젝트 모델 제출을 준비 중입니다. 가이드라인에 input shape는
(B, 3, 64, 64)로 명시되어 있는데, 서버 평가 시 모델에 전달되는
텐서의 정확한 값 범위/정규화 여부를 알 수 있을까요?

(a) ToTensor() 만 적용된 [0, 1] float
(b) Normalize(mean, std)까지 적용된 float
(c) raw uint8 [0, 255]
(d) 그 외

(b)라면 사용하시는 정확한 mean/std 값도 함께 알려주시면 감사하겠습니다.
제 모델 내부 정규화와 일치시켜야 정확도 손실이 없어 여쭙습니다.

감사합니다.
[이름] / [학번]
```

---

## 메모

- 답변 받기 전이라도 학습은 진행 가능 (모델은 동일)
- 답변 받으면:
  - **(a)** → `my_model_wrapped.pt` 제출
  - **(b)** → `my_model_plain.pt` 제출 (학교가 주는 mean/std와 내 MEAN/STD가 다르면 재export 필요)
  - **(c)** → `NormWrapper` 식을 `(x/255.0 - mean) / std` 로 바꿔서 재export
  - **(d)** → 케이스에 맞게 추가 wrapper 작성
