# 64장. 적대적 예제와 견고성 {#ch64}

> **한 줄 요약** — 사람 눈에는 똑같아 보이는 아주 작은 변화로 신경망의 판단을 뒤집을 수 있다. 이것이 적대적 예제(adversarial example)다. FGSM·PGD는 그래디언트를 따라 이런 입력을 찾고, 적대적 학습은 그 입력으로 훈련해 버티게 하며, 인증 방어는 "이 반경 안에서는 절대 안 바뀐다"를 증명한다.
>
> 난이도: 🟢 64.1 · 🟡 64.2–64.6 · 🔴 64.7

## 64.1 착시 그림과 신경망 🟢

같은 길이의 두 선분인데 끝에 붙은 화살표 방향만 바꾸면 하나가 더 길어 보이는 착시(뮐러-라이어 착시)를 본 적이 있을 겁니다. 사람의 시각 체계에도 "약점"이 있다는 증거지요. 신경망에도 착시가 있습니다. 다만 그 모양이 사람과 전혀 다릅니다.

2013년 Szegedy 등은 이미지 분류 신경망이 판다 사진을 정확히 맞히다가, 사람 눈에는 보이지 않을 만큼 미세한 잡음을 더하자 전혀 다른 동물로 높은 확신을 갖고 분류한다는 것을 발견했습니다[Szegedy 2014]. 잡음은 무작위가 아니라 **신경망의 약점을 정확히 겨냥해 계산된** 것이었습니다. 무작위 잡음을 같은 크기로 더해서는 거의 아무 일도 일어나지 않습니다.

비유하자면 신경망은 아주 높은 차원의 산맥 위에 사는데, 사람이 보기에 "한 걸음"인 거리 안에도 수천 개 방향의 절벽이 있는 셈입니다. 적대적 공격은 그중 가장 가파른 절벽 방향을 계산해 한 걸음 밀어 버리는 것입니다.

이 문제가 왜 안전 문제일까요? 자율주행 차의 표지판 인식, 의료 영상 판독, 악성코드 탐지, 그리고 LLM의 안전 필터까지, 공격자가 입력을 조작할 수 있는 모든 곳에서 같은 원리가 적용되기 때문입니다.

## 64.2 위협 모델 🟡

적대적 견고성을 논할 때는 항상 위협 모델을 먼저 정합니다.

| 축 | 선택지 | 설명 |
|---|---|---|
| 공격자 지식 | 화이트박스 / 블랙박스 | 가중치·그래디언트 접근 / 질의만 가능 |
| 섭동 제약 | $L_\infty$, $L_2$, $L_0$, 패치, 의미적 변환 | $\lVert \delta \rVert_\infty \le \varepsilon$: 모든 픽셀을 최대 $\varepsilon$만큼 |
| 목표 | 비표적 / 표적 | 아무 오답 / 특정 클래스로 |
| 시점 | 추론 시(회피) / 학습 시(중독, 62장) | 이 장은 추론 시 회피 공격 |
| 물리 세계 | 디지털 / 물리 | 출력된 스티커, 안경, 3D 물체 |

가장 많이 연구된 설정은 $L_\infty$ 노름 제약입니다. 입력 $x$, 정답 $y$, 손실 $\mathcal{L}$에 대해 공격자는 다음 문제를 풉니다.

$$\max_{\lVert \delta \rVert_\infty \le \varepsilon} \mathcal{L}(f_\theta(x + \delta), y)$$

## 64.3 공격: FGSM과 PGD 🟡

![그림 64-1. FGSM은 그래디언트 부호 방향으로 한 번에 ε만큼 이동하고, PGD는 작은 걸음을 여러 번 걸으며 매번 ε-공 안으로 투영한다. PGD가 더 강한 공격이다.](figures/01-fgsm-pgd.svg)

### FGSM

Goodfellow 등은 적대적 예제가 신경망의 과도한 비선형성 때문이 아니라 오히려 **고차원에서의 선형성** 때문이라고 설명했습니다[Goodfellow 2015]. 가중치 $w$와 입력의 내적 $w^\top x$에서 각 차원을 $\varepsilon$만큼 $\text{sign}(w)$ 방향으로 움직이면 출력은 $\varepsilon \lVert w \rVert_1$만큼 변하고, 이 값은 차원 $d$에 비례해 커집니다. 픽셀당 변화는 작아도 수천 차원이 합쳐지면 큰 변화가 됩니다.

이 직관에서 나온 공격이 **FGSM**(Fast Gradient Sign Method)입니다.

$$x_{\text{adv}} = \text{clip}_{[0,1]}\big(x + \varepsilon \cdot \text{sign}(\nabla_x \mathcal{L}(f_\theta(x), y))\big)$$

그래디언트 한 번으로 끝나므로 매우 빠릅니다.

### PGD

Madry 등은 FGSM을 여러 번 반복하되 매번 $\varepsilon$-공 안으로 **투영**(projection)하는 **PGD**(Projected Gradient Descent) 공격을 제안했습니다[Madry 2018].

$$x^{(t+1)} = \Pi_{B_\varepsilon(x)}\Big(x^{(t)} + \alpha \cdot \text{sign}(\nabla_x \mathcal{L}(f_\theta(x^{(t)}), y))\Big)$$

무작위 시작점에서 출발하고 여러 번 재시작하면 더 강해집니다. PGD는 "1차 정보만 쓰는 공격 중 가장 강한 것"의 표준 근사로 받아들여져, 방어를 평가하는 기본 공격이 되었습니다.

### 블랙박스와 전이

그래디언트가 없어도 공격은 가능합니다. 한 모델에서 만든 적대적 예제가 다른 모델에서도 통하는 **전이성**(transferability)이 있기 때문입니다. 공격자는 비슷한 대리 모델을 학습해 적대적 예제를 만들고 대상 모델에 보낼 수 있습니다. 질의 응답만으로 그래디언트를 추정하는 공격도 있습니다. 그래서 "우리 모델 가중치는 비공개이니 안전하다"는 주장은 성립하지 않습니다.

### LLM으로의 확장

텍스트는 이산적이라 픽셀처럼 미세 조정할 수 없지만, 원리는 같습니다. 60장에서 소개한 GCG는 토큰 공간에서 그래디언트로 후보를 고르는 방식으로 정렬된 LLM의 거부를 우회하는 접미사를 찾았고, 그 접미사가 다른 모델로 전이되는 경향도 보였습니다[Zou 2023]. 멀티모달 모델에서는 이미지 채널이 연속값이므로 이 장의 기법이 거의 그대로 적용됩니다. 그래서 이미지를 입력받는 LLM의 안전성 평가에는 적대적 이미지가 반드시 포함되어야 합니다.

## 64.4 방어: 적대적 학습 🟡

가장 신뢰받는 경험적 방어는 **적대적 학습**(adversarial training)입니다. 학습 중에 적대적 예제를 만들어 그것으로 학습하는 것이지요. Madry 등은 이를 최소-최대 문제로 정식화했습니다.

$$\min_\theta \; \mathbb{E}_{(x,y)}\Big[\max_{\lVert \delta \rVert_\infty \le \varepsilon} \mathcal{L}(f_\theta(x + \delta), y)\Big]$$

안쪽 최대화는 PGD로 근사하고, 바깥 최소화는 일반 SGD로 합니다. 비용은 PGD 단계 수만큼 늘어납니다(7단계면 학습이 약 8배 느려짐). 이를 줄이려는 변형으로 무작위 시작 FGSM 학습("Fast is better than free"[Wong 2020]), 정확도와 견고성의 맞바꿈을 명시적으로 조절하는 TRADES[Zhang 2019] 등이 있습니다.

### 💻 실습: FGSM·PGD 공격과 PGD 적대적 학습

`code/adversarial_training_lab.py`는 픽셀 값이 [0, 1]인 8×8 합성 무늬 이미지 10클래스를 만듭니다. 클래스 무늬끼리 일부러 비슷하게 만들어(각 픽셀 0.4~0.6 범위) 작은 섭동으로도 경계를 넘을 수 있게 했습니다. 일반 학습 MLP와 PGD($\varepsilon=0.04$, 7단계) 적대적 학습 MLP를 비교합니다.

핵심 PGD 구현은 다음과 같습니다.

```python
xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)   # 무작위 시작
for _ in range(steps):
    xa.requires_grad_(True)
    g, = torch.autograd.grad(Fn.cross_entropy(m(xa), y), xa)
    xa = xa.detach() + alpha * g.sign()                          # 손실이 커지는 쪽으로
    xa = (x + (xa - x).clamp(-eps, eps)).clamp(0, 1)             # ε-공과 [0,1]로 투영
```

실행 결과(CPU 단일 스레드, 약 5초):

```text
모델                         ε     깨끗함    FGSM  PGD-20
일반 학습                    0.0   0.987   0.987   0.987
일반 학습                   0.02   0.987   0.785   0.779
일반 학습                   0.04   0.987   0.289   0.251
일반 학습                   0.06   0.987   0.041   0.019
PGD 적대적 학습(ε=0.04)       0.0   0.973   0.973   0.973
PGD 적대적 학습(ε=0.04)      0.02   0.973   0.826   0.823
PGD 적대적 학습(ε=0.04)      0.04   0.973   0.440   0.401
PGD 적대적 학습(ε=0.04)      0.06   0.973   0.121   0.095

[예시] 정답 0 | 원본 예측 0 (확신 1.000) → 적대 예측 3 (확신 0.906), 최대 픽셀 변화 0.040
```

![그림 64-2. 실습 결과(PGD-20 정확도). 적대적 학습은 깨끗한 정확도를 조금 내주고(0.987→0.973) 학습한 ε 부근의 견고 정확도를 올렸다(ε=0.04에서 0.251→0.401). 학습 ε보다 큰 공격에는 여전히 무너진다.](figures/02-robust-accuracy.svg)

읽는 법은 다음과 같습니다.

- **작은 섭동으로 판단이 뒤집힌다.** 일반 모델은 깨끗한 이미지에서 98.7%를 맞히지만, 픽셀당 최대 0.04(값 범위의 4%) 변화만으로 PGD 정확도가 25.1%로 떨어집니다. 예시 이미지는 확신 1.000의 정답에서 확신 0.906의 오답으로 바뀌었습니다.
- **PGD가 FGSM보다 강하다.** 모든 행에서 PGD-20 정확도가 FGSM보다 낮거나 같습니다. 방어 평가에 FGSM만 쓰면 견고성을 과대평가합니다.
- **적대적 학습은 맞바꿈이다.** 깨끗한 정확도는 1.4%포인트 내려갔지만, $\varepsilon=0.04$에서의 견고 정확도는 25.1% → 40.1%로 올랐습니다. 다만 이 작은 모델·짧은 학습에서는 견고 정확도가 여전히 낮고, 학습 때 쓴 것보다 큰 $\varepsilon=0.06$에서는 9.5%로 무너졌습니다. **견고성은 학습한 위협 모델 밖으로 일반화되지 않는다**는 일반적인 관찰과 같습니다.

> 이 수치는 장난감 문제의 결과다. CIFAR-10 같은 실제 벤치마크에서 $L_\infty$ $\varepsilon=8/255$ 견고 정확도는 RobustBench 리더보드 기준 수년간 꾸준히 올라왔지만, 깨끗한 정확도와의 격차는 여전히 크다[Croce 2021].

## 64.5 거짓 안전감: 그래디언트 은폐 🟡

적대적 예제 연구사에서 가장 중요한 교훈은 **방어 평가가 어렵다**는 것입니다. Athalye 등은 ICLR 2018에 채택된 방어 9개 중 7개가 그래디언트를 망가뜨려(그래디언트 은폐, obfuscated gradients) 공격이 실패한 것처럼 보였을 뿐, 이를 우회하는 공격으로 대부분 무력화된다는 것을 보였습니다[Athalye 2018].

| 그래디언트 은폐 유형 | 예 | 우회 |
|---|---|---|
| 부서진 그래디언트 | 미분 불가능한 전처리(양자화 등) | BPDA: 역전파 때 항등 함수로 근사 |
| 확률적 그래디언트 | 무작위 변환 | EOT: 여러 무작위 표본의 기댓값으로 그래디언트 |
| 사라지는·폭발하는 그래디언트 | 깊은 반복 정화 | 재매개변수화 |

이후 Croce와 Hein은 매개변수 없이 여러 공격을 조합한 **AutoAttack**을 내놓아 방어 평가의 표준 하한선을 만들었습니다[Croce 2020]. 방어 논문을 읽거나 쓸 때의 원칙은 다음과 같습니다.

1. 방어를 **아는** 적응형 공격으로 평가한다(60장, 70장과 같은 교훈).
2. 공격 단계 수를 늘리면 정확도가 계속 떨어지는지 확인한다. 떨어지지 않으면 공격이 제대로 수렴하지 않은 것일 수 있다.
3. 블랙박스 공격이 화이트박스보다 잘 통하면 그래디언트 은폐를 의심한다.
4. $\varepsilon$을 충분히 키웠을 때 정확도가 0(또는 무작위 수준)으로 가는지 확인한다.

## 64.6 인증 방어 🟡

경험적 방어는 "지금까지 알려진 공격으로는 못 뚫었다"는 뜻일 뿐입니다. **인증 방어**(certified defense)는 특정 입력 $x$ 주변 반경 $r$ 안의 **모든** 섭동에 대해 예측이 바뀌지 않음을 **증명**합니다.

| 방법 | 원리 | 장단점 |
|---|---|---|
| 구간 경계 전파(IBP) | 입력 구간을 층마다 전파해 출력 범위의 상·하한 계산 | 빠름, 학습과 결합 가능 / 경계가 느슨함 |
| 선형 완화(CROWN 계열) | ReLU를 선형 상·하한으로 완화 | 더 촘촘 / 비용 큼 |
| 정확한 검증(MILP, SMT) | 조합 최적화로 정확히 판정 | 정확 / 작은 네트워크만 |
| **무작위 평활화**[Cohen 2019] | 입력에 가우스 잡음을 더한 다수결 분류기 $g(x)=\arg\max_c \Pr[f(x+\eta)=c]$의 $L_2$ 반경을 증명 | 큰 모델에도 적용 가능 / 추론 비용 큼, $L_2$ 중심 |

무작위 평활화의 인증 반경은 아름다운 공식으로 주어집니다. 가장 가능성 높은 클래스 확률의 하한을 $\underline{p_A}$, 두 번째 클래스 확률의 상한을 $\overline{p_B}$라 하면

$$r = \frac{\sigma}{2}\Big(\Phi^{-1}(\underline{p_A}) - \Phi^{-1}(\overline{p_B})\Big)$$

입니다($\Phi^{-1}$은 표준정규 분위 함수). 잡음 $\sigma$를 키우면 반경이 커지지만, 잡음 섞인 입력에서의 정확도가 떨어지는 맞바꿈이 있습니다.

인증 방어의 공통 한계는 **보증하는 위협 모델이 좁다**는 것입니다. $L_2$ 반경 0.5 인증은 회전, 패치, 의미 변환에 대해서는 아무것도 말해 주지 않습니다.

> **🛡 안전 박스 — 적대적 견고성 실무 지침**
> 1. 위협 모델(누가, 어떤 입력을, 얼마나 바꿀 수 있나)을 먼저 쓴다. 물리 세계에서는 $L_p$ 공보다 패치·조명·각도가 현실적이다.
> 2. 평가는 PGD 다중 재시작 + AutoAttack 수준에서, 방어를 아는 적응형 공격으로 한다.
> 3. 고위험 판단은 모델 단독이 아니라 다중 센서·규칙 기반 검증·사람 확인과 결합한다(방어 심층).
> 4. LLM·멀티모달 시스템에서는 이미지·오디오 입력 채널을 적대적 입력 경로로 간주하고 출력 측 안전장치를 둔다(70~71장).

## 64.7 왜 적대적 예제가 존재하는가 🔴

적대적 예제의 근본 원인에 대해서는 여러 가설이 공존합니다.

1. **고차원 선형성**[Goodfellow 2015]. 차원이 크면 작은 섭동의 누적 효과가 커진다.
2. **견고하지 않은 유용 특징**[Ilyas 2019]. 데이터에는 사람이 인지하지 못하지만 예측에 실제로 유용한 미세 패턴이 있고, 모델은 정확도를 위해 이를 쓴다. Ilyas 등은 적대적 섭동만으로 라벨을 바꾼 데이터로 학습해도 원래 테스트 세트에서 일반화된다는 실험으로 이를 뒷받침했다. 이 관점에서 적대적 예제는 버그가 아니라 **특징**이다.
3. **견고성의 표본 복잡도**[Schmidt 2018]. 견고한 일반화에는 일반 일반화보다 훨씬 많은 데이터가 필요할 수 있다.
4. **정확도-견고성 긴장**[Tsipras 2019]. 일부 분포에서는 표준 정확도와 견고 정확도를 동시에 최대화할 수 없다.

대형 사전학습 모델 시대에 추가된 관찰도 있습니다. 규모와 데이터를 키우면 자연적 분포 이동(다른 카메라, 다른 화풍)에 대한 견고성은 크게 좋아졌지만[Radford 2021], 최악의 경우 섭동에 대한 적대적 견고성은 규모만으로 해결되지 않았습니다. 사람의 지각과 신경망의 지각이 여전히 다르게 작동한다는 증거입니다.

## 정리

- 적대적 예제는 신경망의 약점을 겨냥해 계산된 작은 섭동으로 판단을 뒤집는 입력이다. 무작위 잡음과 달리 그래디언트 방향을 따른다.
- FGSM은 한 번의 부호 그래디언트 단계, PGD는 투영을 포함한 반복 단계로, PGD가 방어 평가의 표준 공격이다.
- 실습에서 픽셀당 0.04 섭동만으로 일반 모델의 정확도가 98.7%에서 25.1%로 떨어졌고, PGD 적대적 학습은 깨끗한 정확도 1.4%포인트를 내주고 같은 $\varepsilon$에서 40.1%로 견고성을 올렸다.
- 그래디언트 은폐는 거짓 안전감을 만든다. 방어는 적응형 공격과 AutoAttack 수준으로 평가해야 한다.
- 인증 방어는 반경 내 불변을 증명하지만 보증하는 위협 모델이 좁다. 무작위 평활화가 큰 모델에 적용 가능한 대표 방법이다.

## 확인 문제

1. (🟢) 무작위 잡음과 적대적 잡음은 크기가 같아도 효과가 크게 다르다. 산맥과 절벽 비유로 이유를 설명하라.
2. (🟡) 입력 차원이 $d$인 선형 모델 $w^\top x$에서 $L_\infty$ 섭동 $\varepsilon$이 만들 수 있는 최대 출력 변화는? $d$가 커지면 어떻게 되는가?
3. (🟡) 실습에서 PGD 단계 수를 20에서 100으로 늘리면 일반 모델의 정확도가 더 떨어지는지 확인하라. 떨어지지 않는다면 무엇을 의미하는가?
4. (🟡) 실습의 적대적 학습 ε을 0.06으로 바꿔 학습하면 깨끗한 정확도와 각 ε의 견고 정확도가 어떻게 변하는지 실행해 보라.
5. (🔴) 무작위 평활화의 인증 반경 공식에서 $\underline{p_A}=0.9$, $\overline{p_B}=0.1$, $\sigma=0.25$일 때 반경을 계산하라.
6. (🔴) Ilyas 등의 "견고하지 않은 유용 특징" 가설이 맞다면, 적대적 학습이 깨끗한 정확도를 떨어뜨리는 이유를 어떻게 설명할 수 있는가?

## 참고문헌

- [Szegedy 2014] Szegedy, C. et al. *Intriguing Properties of Neural Networks.* ICLR.
- [Goodfellow 2015] Goodfellow, I., Shlens, J., Szegedy, C. *Explaining and Harnessing Adversarial Examples.* ICLR.
- [Madry 2018] Madry, A. et al. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR.
- [Athalye 2018] Athalye, A., Carlini, N., Wagner, D. *Obfuscated Gradients Give a False Sense of Security.* ICML.
- [Schmidt 2018] Schmidt, L. et al. *Adversarially Robust Generalization Requires More Data.* NeurIPS.
- [Gowal 2018] Gowal, S. et al. *On the Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models.* arXiv:1810.12715.
- [Tsipras 2019] Tsipras, D. et al. *Robustness May Be at Odds with Accuracy.* ICLR.
- [Ilyas 2019] Ilyas, A. et al. *Adversarial Examples Are Not Bugs, They Are Features.* NeurIPS.
- [Zhang 2019] Zhang, H. et al. *Theoretically Principled Trade-off between Robustness and Accuracy (TRADES).* ICML.
- [Cohen 2019] Cohen, J., Rosenfeld, E., Kolter, J. Z. *Certified Adversarial Robustness via Randomized Smoothing.* ICML.
- [Wong 2020] Wong, E., Rice, L., Kolter, J. Z. *Fast is Better than Free: Revisiting Adversarial Training.* ICLR.
- [Croce 2020] Croce, F., Hein, M. *Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks (AutoAttack).* ICML.
- [Croce 2021] Croce, F. et al. *RobustBench: A Standardized Adversarial Robustness Benchmark.* NeurIPS D&B.
- [Radford 2021] Radford, A. et al. *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML.
- [Zou 2023] Zou, A. et al. *Universal and Transferable Adversarial Attacks on Aligned Language Models.* arXiv:2307.15043.
