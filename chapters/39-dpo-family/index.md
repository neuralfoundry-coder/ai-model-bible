# 39장. 직접 선호 최적화 — DPO, IPO, KTO, ORPO, SimPO {#ch39}

> **한 줄 요약** — 보상 모델을 따로 만들고 강화학습을 돌리는 대신, "좋은 답의 확률은 올리고 나쁜 답의 확률은 내린다"는 분류 문제 하나로 RLHF와 같은 목표를 푸는 방법과 그 가족들.
>
> 난이도: 🟢 39.1 · 🟡 39.2–39.6 · 🔴 39.7

## 39.1 심사위원 없이 기출문제로 공부하기 🟢

38장의 요리사는 심사위원(보상 모델)의 점수를 받으며 연습했습니다. 그런데 심사위원을 따로 훈련시키고, 매일 요리를 만들어 채점받는 과정은 손이 많이 갑니다. 만약 심사위원이 과거에 내린 판정 기록, "이 접시가 저 접시보다 낫다"는 기록이 이미 수만 건 쌓여 있다면 어떨까요?

요리사는 그 기록을 직접 공부할 수 있습니다. "이긴 접시처럼 만들 가능성은 높이고, 진 접시처럼 만들 가능성은 낮춘다." 단, 원래 자기 요리 스타일에서 너무 벗어나지 않도록 '평소의 나'와 비교하면서요. 심사위원도, 매일 밤의 연습 시합도 필요 없습니다.

2023년 스탠퍼드 연구진이 발표한 **직접 선호 최적화(Direct Preference Optimization, DPO)**[Rafailov 2023]가 바로 이 아이디어입니다. 논문의 부제는 *"Your Language Model is Secretly a Reward Model"*, 즉 언어 모델 자체가 이미 보상 모델이라는 것입니다. DPO는 수학적으로 RLHF와 같은 최적해를 겨냥하면서도 구현은 SFT만큼 단순해서, 발표 1년 만에 Zephyr, Tülu 2, Llama 3 등 수많은 오픈 모델의 정렬 단계에 쓰였습니다. 이 장에서는 DPO를 유도하고, 그 약점을 보완하려는 IPO·KTO·ORPO·SimPO 가족을 정리한 뒤, 실습에서 DPO가 **얼마나 쉽게 모델을 망가뜨릴 수 있는지**까지 직접 확인합니다.

## 39.2 DPO 유도: 다섯 줄이면 된다 🟡

![그림 39-1. DPO 유도의 다섯 단계. 분배 함수 Z(x)가 브래들리-테리 모델 안에서 상쇄되는 것이 핵심이다.](figures/01-dpo-derivation.svg)

**① 출발점.** 38장의 KL 정규화 RLHF 목적 함수입니다.

$$\max_{\pi}\ \mathbb{E}_{x,\ y\sim\pi}\big[r(x,y)\big] - \beta\,\mathbb{D}_{\text{KL}}\big(\pi(\cdot|x)\,\|\,\pi_{\text{ref}}(\cdot|x)\big)$$

**② 최적해.** 이 문제는 $\pi$에 대해 닫힌 해를 가집니다. 목적 함수를 정리하면 $-\beta\,\mathbb{D}_{\text{KL}}(\pi \,\|\, \pi_{\text{ref}}e^{r/\beta}/Z)$ 꼴이 되고(상수 제외), KL은 두 분포가 같을 때 0으로 최소이므로

$$\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y|x)\exp\!\Big(\frac{r(x,y)}{\beta}\Big),\qquad Z(x)=\sum_y \pi_{\text{ref}}(y|x)e^{r(x,y)/\beta}$$

38장 실습의 '장난감 RLHF'에서 경사 상승 결과가 이 식과 일치하는 것을 이미 확인했습니다. 문제는 $Z(x)$입니다. 가능한 모든 문장 $y$에 대한 합이라 계산할 수 없지요.

**③ 뒤집기.** 위 식을 보상에 대해 풀면, 보상을 정책으로 표현할 수 있습니다.

$$r(x,y) = \beta\log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta\log Z(x)$$

**④ 브래들리-테리에 대입.** 선호 확률은 보상의 **차이**에만 의존하고, 같은 프롬프트 $x$의 두 답에 대해 $\beta\log Z(x)$는 똑같으므로 깔끔하게 상쇄됩니다.

$$P(y_w \succ y_l|x) = \sigma\Big(\beta\log\frac{\pi^*(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta\log\frac{\pi^*(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\Big)$$

**⑤ 최대 우도.** $\pi^*$ 자리에 학습할 정책 $\pi_\theta$를 넣고 선호 데이터의 음의 로그 우도를 최소화하면 DPO 손실입니다.

$$\mathcal{L}_{\text{DPO}}(\theta) = -\,\mathbb{E}_{(x,y_w,y_l)}\Big[\log\sigma\Big(\underbrace{\beta\log\tfrac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)}}_{\hat r_w} - \underbrace{\beta\log\tfrac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}}_{\hat r_l}\Big)\Big]$$

$\hat r = \beta\log(\pi_\theta/\pi_{\text{ref}})$를 **암묵적 보상(implicit reward)**이라 부릅니다. 보상 모델이 정책 안에 '접혀' 들어간 것입니다. 구현은 정말 단순합니다. 선호 쌍마다 정책과 참조 모델로 두 답의 로그 확률(토큰 로그 확률의 합)을 네 번 계산하고, 위 식에 넣으면 끝입니다. 온라인 생성도, 가치 모델도, 보상 모델도 없습니다.

### 기울기가 말해 주는 것

DPO 손실의 기울기를 계산하면 직관이 더 분명해집니다.

$$\nabla_\theta\mathcal{L}_{\text{DPO}} = -\beta\,\mathbb{E}\Big[\underbrace{\sigma(\hat r_l - \hat r_w)}_{\text{틀린 정도}}\big(\nabla_\theta\log\pi_\theta(y_w|x) - \nabla_\theta\log\pi_\theta(y_l|x)\big)\Big]$$

좋은 답의 우도는 올리고 나쁜 답의 우도는 내리되, **암묵적 보상이 순서를 틀리게 매기고 있는 쌍일수록 크게** 갱신합니다. 이미 잘 구분하는 쌍은 가중치가 0에 가까워집니다. 이 가중치가 없는 단순한 '우도 차이 최대화'(unlikelihood류)는 쉽게 모델을 붕괴시킨다고 원 논문은 보고했습니다.

### β의 의미

$\beta$는 RLHF에서와 같은 KL 강도입니다. 작으면 참조 모델에서 멀리 갈 수 있고, 크면 가까이 머뭅니다. 실무 기본값은 0.1 안팎이며(TRL 기본값도 0.1), 데이터 잡음이 많으면 키우는 편이 안전합니다.

## 39.3 RLHF(PPO)와 DPO 비교 🟡

| 항목 | RLHF (PPO) | DPO |
|---|---|---|
| 필요한 모델 | 정책·참조·보상·가치 | 정책·참조 (참조 로그 확률은 미리 계산 가능) |
| 데이터 | 선호 쌍 + 온라인 생성 | 고정된 선호 쌍 (오프라인) |
| 구현 난이도 | 높음 (생성-학습 반복, 많은 하이퍼파라미터) | SFT 수준 |
| 탐색 | 정책이 새로운 답을 시도하며 배움 | 데이터에 있는 답만 봄 |
| 분포 이동 | 정책의 현재 출력에 대해 RM이 평가 | 데이터가 정책과 멀어질수록 신호가 약해짐 |
| 대표 사용처 | ChatGPT 초기, Llama 2-Chat | Zephyr, Tülu 2·3, Llama 3 등 다수 |

DPO가 PPO를 완전히 대체했느냐에 대해서는 논쟁이 있습니다. 여러 과제에서 잘 튜닝된 PPO가 DPO보다 낫다는 실증 연구[Xu 2024]도 있고, 오프라인 데이터만 쓰는 DPO의 약점을 줄이려고 **현재 정책으로 답을 새로 생성하고 판정해 DPO를 반복**하는 온라인/반복 DPO가 널리 쓰입니다. Llama 3[Dubey 2024]는 거절 샘플링 + SFT + DPO를 여러 라운드 반복했고, Tülu 3[Lambert 2024]는 온-정책 생성 답을 포함한 선호 데이터로 DPO를 한 뒤 검증 가능한 보상 RL(RLVR, 41장)을 더했습니다.

## 39.4 DPO의 약점과 가족들 🟡

![그림 39-2. 직접 선호 최적화 가족 지도. 짝지은 선호/단일 라벨, 참조 모델 사용 여부로 나눌 수 있다.](figures/02-family-map.svg)

### IPO — 과적합을 막는 제곱 손실

DPO는 브래들리-테리 가정 아래 선호 확률이 1에 가까운(결정적인) 쌍에서 암묵적 보상 차이를 **무한대로** 밀어붙이려 합니다. 그러면 KL 정규화가 사실상 무력해집니다. 딥마인드의 IPO[Azar 2023]는 시그모이드 대신 **목표 마진을 향한 제곱 오차**를 씁니다.

$$\mathcal{L}_{\text{IPO}} = \Big(\log\frac{\pi_\theta(y_w)\,\pi_{\text{ref}}(y_l)}{\pi_\theta(y_l)\,\pi_{\text{ref}}(y_w)} - \frac{1}{2\tau}\Big)^2$$

로그비 차이가 $1/2\tau$에 도달하면 더 이상 밀지 않으므로 과적합이 제한됩니다.

### KTO — 쌍이 없어도 된다

실제 서비스에서 얻기 쉬운 피드백은 쌍이 아니라 "👍/👎" 같은 **단일 라벨**입니다. KTO[Ethayarajh 2024]는 카너먼-트버스키의 전망 이론(prospect theory)에서 영감을 받아, 각 답의 암묵적 보상을 참조점(정책과 참조의 KL 추정치)과 비교해 좋은 답은 위로, 나쁜 답은 아래로 미는 손실을 제안했습니다. 손실 회피처럼 나쁜 답에 다른 가중치를 줄 수 있습니다. 쌍 데이터를 만들 필요가 없어 데이터 수집이 훨씬 쉽습니다.

### ORPO — SFT와 선호 학습을 한 번에, 참조 모델 없이

ORPO[Hong 2024]는 SFT 손실에 **오즈비(odds ratio)** 항을 더해, 별도의 SFT 단계와 참조 모델 없이 한 번에 학습합니다.

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w) - \lambda\log\sigma\Big(\log\frac{\text{odds}_\theta(y_w)}{\text{odds}_\theta(y_l)}\Big),\quad \text{odds}(y) = \frac{P(y)}{1-P(y)}$$

참조 모델을 메모리에 올리지 않아도 되므로 자원이 절약됩니다.

### SimPO — 길이로 정규화하고, 참조 모델을 버린다

DPO의 암묵적 보상은 토큰 로그 확률의 **합**이라 긴 답일수록 절댓값이 커지고, 이것이 **장황해지는 편향**과 연결된다는 지적이 있었습니다. 또 학습 때의 보상(참조 대비 로그비)과 생성 때 쓰는 기준(정책의 우도)이 다르다는 문제도 있습니다. SimPO[Meng 2024]는 보상을 **평균 로그 확률**로 바꾸고 참조 모델을 없앤 뒤, 목표 마진 $\gamma$를 둡니다.

$$\mathcal{L}_{\text{SimPO}} = -\log\sigma\Big(\frac{\beta}{|y_w|}\log\pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log\pi_\theta(y_l|x) - \gamma\Big)$$

### 한눈에 보기

| 방법 | 데이터 | 참조 모델 | 핵심 변경 | 기억할 점 |
|---|---|---|---|---|
| DPO [Rafailov 2023] | 쌍 | 필요 | RLHF 해를 분류 손실로 | 기본값. 과적합·장황함 주의 |
| IPO [Azar 2023] | 쌍 | 필요 | 제곱 손실, 목표 마진 | 결정적 선호에서 안정 |
| KTO [Ethayarajh 2024] | 단일 👍/👎 | 필요 | 전망 이론형 가치 함수 | 쌍 없이 학습 |
| ORPO [Hong 2024] | 쌍 | 불필요 | SFT + 오즈비 | 단일 단계 |
| SimPO [Meng 2024] | 쌍 | 불필요 | 길이 정규화 + 마진 | 길이 편향 완화 |
| CPO [Xu 2024b] | 쌍 | 불필요 | DPO에서 참조 제거 + NLL | 번역 등에서 제안 |

TRL에서는 `DPOTrainer`의 `loss_type` 하나로 `sigmoid`(DPO), `ipo`, `hinge`, `robust` 등 여러 변형을 바꿔 가며 실험할 수 있고, KTO·ORPO·CPO는 별도 트레이너로 제공됩니다(이 책에서 쓴 TRL 1.19 기준 `trl.experimental` 모듈).

## 39.5 실습: '짧게 답하기'를 DPO로 가르치기 💻

SmolLM2-135M-Instruct는 짧은 사실 질문에도 100토큰 가까이 장황하게 답합니다. 이 습관을 DPO로 고쳐 봅시다.

- **chosen**: 사람이 쓴 한 문장 정답 (예: "A spider has eight legs.")
- **rejected**: **학습 전 모델이 실제로 생성한 장황한 답** — 정책 자신의 출력을 음성 예시로 쓰는 것을 '온-정책(on-policy)' 데이터라고 하며, 오프라인 DPO의 분포 이동 문제를 줄이는 실무 요령입니다.
- 선호 쌍 30개, 3에폭(15스텝), β=0.1. 평가는 학습에 없는 질문 8개에 대한 greedy 응답의 평균 길이.

```python
row = {"prompt":   [{"role": "user", "content": q}],
       "chosen":   [{"role": "assistant", "content": short_answer}],
       "rejected": [{"role": "assistant", "content": gen(base, q)}]}   # 모델 자신의 장황한 답
cfg = DPOConfig(loss_type=["sigmoid"], beta=0.1, num_train_epochs=3, learning_rate=5e-6, ...)
DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok).train()  # 참조 모델은 자동 복사
```

학습률 5e-6으로 DPO와 IPO를, 그리고 학습률만 10배(5e-5)로 키운 DPO를 돌렸습니다. MPS에서의 실제 출력입니다(진행 표시줄 생략, 두 번 실행한 로그를 이어 붙임. 앞의 두 실행은 lr=5e-6, 헤더에 lr을 표시하기 전 버전의 출력이며, 이 두 실행의 예시 답 두 줄은 학습 전과 거의 같아 생략).

```text
=== 학습 전 ===
  [ref] Q: What is photosynthesis?
         A: 'Photosynthesis is a vital process that occurs in plants, algae, and some bacteria, where they convert light energy from the sun into chemical energy stored in g'
  [ref] Q: Why is the sky blue?
         A: 'The sky is blue because of a process called Rayleigh scattering. This is the scattering of light by tiny particles in the atmosphere, specifically nitrogen and '
  [ref] 처음 보는 질문 8개의 평균 응답 길이 96.6 토큰 (최대 120)
선호 쌍 30개. rejected 예시: 'At sea level, the boiling point of water is approximately 100°C (212°F). This is because the atmospheric pressure at sea'

=== loss_type=sigmoid ===
  step   5  loss 0.689  margin +0.01  acc 0.67  r_chosen +0.01  r_rejected -0.00
  step  10  loss 0.662  margin +0.06  acc 0.90  r_chosen +0.03  r_rejected -0.03
  step  15  loss 0.628  margin +0.14  acc 0.93  r_chosen +0.06  r_rejected -0.07
  [sigmoid] 처음 보는 질문 8개의 평균 응답 길이 88.1 토큰 (최대 120)

=== loss_type=ipo ===
  step   5  loss 24.892  margin -0.00  acc 0.60  r_chosen +0.01  r_rejected +0.01
  step  10  loss 24.464  margin +0.06  acc 0.93  r_chosen +0.05  r_rejected -0.01
  step  15  loss 23.821  margin +0.13  acc 1.00  r_chosen +0.10  r_rejected -0.03
  [ipo] 처음 보는 질문 8개의 평균 응답 길이 82.6 토큰 (최대 120)

=== loss_type=sigmoid, lr=5e-5 ===
  step   5  loss 0.450  margin +0.79  acc 0.93  r_chosen +0.13  r_rejected -0.66
  step  10  loss 0.094  margin +4.27  acc 0.97  r_chosen +0.14  r_rejected -4.13
  step  15  loss 0.060  margin +6.91  acc 1.00  r_chosen -0.15  r_rejected -7.05
  [sigmoid@5e-5] Q: What is photosynthesis?
         A: "Huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-huggin' a-"
  [sigmoid@5e-5] Q: Why is the sky blue?
         A: "Because it's a HUGGER than a HIGGER."
  [sigmoid@5e-5] 처음 보는 질문 8개의 평균 응답 길이 50.2 토큰 (최대 120)
```

### 결과 읽기

**로그의 지표부터.** TRL은 암묵적 보상 $\hat r_w$(`r_chosen`), $\hat r_l$(`r_rejected`), 그 차이(`margin`), 그리고 $\hat r_w > \hat r_l$인 비율(`acc`)을 기록합니다. 학습 데이터에서의 지표이므로 일반화를 뜻하지는 않습니다. 처음에는 정책 = 참조이므로 모든 값이 0, 손실은 $\log 2 \approx 0.693$에서 출발합니다(첫 로그 0.689).

**작은 학습률: 방향은 맞지만 효과는 작다.** lr=5e-6에서 DPO는 마진 +0.14, 평균 길이 96.6 → 88.1토큰, IPO는 82.6토큰으로 줄었습니다. 답 내용은 거의 그대로이고 조금 짧아졌을 뿐입니다. 30쌍 15스텝으로는 이 정도가 정직한 결과입니다. IPO의 손실 값(24 안팎)이 DPO와 전혀 다른 것은 손실의 모양이 달라서이며(TRL 기본 β=0.1이 IPO에서는 $\tau$이므로 목표 마진 $1/2\tau = 5$를 향한 제곱 오차) 숫자끼리 직접 비교하면 안 됩니다.

**큰 학습률: 지표는 완벽, 모델은 붕괴.** lr=5e-5에서는 마진이 +6.91, 정확도 1.00으로 학습 지표만 보면 대성공입니다. 평균 길이도 50토큰으로 줄었습니다. 그런데 실제 답은 "Huggin' a-huggin' …"의 무한 반복과 "HUGGER than a HIGGER" 같은 무의미한 문장입니다. 길이가 준 것은 짧고 정확하게 답해서가 아니라 **말을 잃어서**입니다.

로그에 그 징후가 이미 있었습니다. 마지막 스텝에서 **`r_chosen`이 −0.15로 음수**가 되었습니다. 즉 모델은 좋은 답의 확률도 참조보다 **낮췄고**, 나쁜 답의 확률을 훨씬 더 크게(−7.05) 낮춰서 마진을 벌었습니다. DPO 손실은 차이만 보기 때문에 이런 해도 '정답'입니다. 확률 질량은 chosen에도 rejected에도 가지 않고 엉뚱한 곳으로 흘러가 버렸습니다. 이 현상은 연구에서도 **우도 변위(likelihood displacement)**[Razin 2024]로 보고된, DPO의 대표적 실패 양상입니다. 특히 우리 데이터처럼 chosen(사람이 쓴 짧은 문장)과 rejected(모델 자신의 문장)의 스타일이 크게 다르면, 모델은 '자기 말투 전체'를 억누르는 쉬운 길을 택합니다.

**교훈**

1. DPO 지표(마진·정확도)는 **생성 품질의 대리 지표일 뿐**입니다. 반드시 생성 결과를 함께 보세요.
2. `r_chosen`이 음수로 내려가기 시작하면 위험 신호입니다. 학습률을 낮추거나, β를 키우거나, chosen에 SFT 손실을 섞는(RPO, ORPO류) 방법을 쓰세요. TRL에서는 `loss_type=["sigmoid", "sft"]`로 섞을 수 있습니다.
3. 작은 모델·작은 데이터에서 DPO 학습률은 SFT보다 **한 자릿수 작게**(1e-7 ~ 5e-6) 잡는 것이 일반적입니다.

> 🧪 **해 볼 것** — (1) `python dpo_trl.py "sigmoid@5e-5"` 대신 β를 0.5로 키워 붕괴가 늦춰지는지 보세요(코드의 `beta=` 수정). (2) chosen도 모델이 생성하게 하되(예: "한 문장으로 답하라"는 시스템 프롬프트를 붙여 생성), 학습 때는 그 시스템 프롬프트를 빼는 방식으로 스타일 차이를 줄여 보세요. 이것이 문맥 증류(context distillation)이며 40장의 원칙 학습에도 쓰입니다.

## 39.6 실무 레시피 🟡

| 항목 | 출발값 |
|---|---|
| 시작 모델 | 같은 분포로 SFT를 마친 모델 (참조 = 이 모델) |
| β | 0.1 (잡음 많으면 0.3~0.5) |
| 학습률 | 전체 미세조정 5e-7 ~ 5e-6, LoRA 5e-6 ~ 5e-5 |
| 에폭 | 1~2 (그 이상은 과적합 쉬움) |
| 데이터 | 온-정책 생성 답을 판정해 만든 쌍이 가장 효과적. chosen과 rejected의 길이 차이 점검 |
| 모니터링 | `rewards/chosen` 추이, 생성 길이, 별도 평가 세트(예: AlpacaEval 길이 보정 승률) |

**길이 편향 점검**은 필수입니다. 선호 데이터에서 chosen이 rejected보다 평균적으로 길면, DPO는 '길게 쓰기'를 배웁니다. 공개 리더보드의 일부 개선이 실제로는 길이 증가였다는 분석이 나오면서, AlpacaEval은 길이 보정 승률(length-controlled win rate)[Dubois 2024]을 도입했습니다.

## 39.7 연구자 노트: DPO는 정말 RLHF와 같은가 🔴

- **같은 최적해, 다른 최적화**: DPO와 RLHF는 같은 목적 함수의 같은 최적해를 겨냥하지만, 그것은 '모든 가능한 답에 대한 선호를 안다'는 이상적 가정에서입니다. 유한한 오프라인 데이터에서 DPO는 데이터에 없는 답의 확률을 통제하지 못해, 위 실습처럼 엉뚱한 답에 확률이 몰릴 수 있습니다[Xu 2024]. PPO는 정책이 실제로 생성한 답을 RM이 평가하므로 이 문제가 덜합니다(대신 RM 해킹이 있습니다).
- **토큰 수준 해석**: DPO의 암묵적 보상은 토큰별 로그비의 합이므로, 사실상 토큰 단위 보상(credit assignment)을 학습한다는 해석도 있습니다[Rafailov 2024].
- **온라인화**: Online DPO, 반복 DPO, Self-Rewarding(40장)처럼 현재 정책의 출력을 계속 판정해 쌍을 새로 만드는 방식이 오프라인 DPO의 한계를 줄입니다. 결국 "온-정책 데이터가 중요하다"는 RL의 교훈으로 되돌아오는 셈입니다.
- **추론 영역**: 수학·코드처럼 정답 확인이 가능한 영역에서는 DPO보다 GRPO 같은 온라인 RL이 더 큰 개선을 보여, 최근 추론 모델은 대부분 41장의 방식을 씁니다. DPO는 대화 스타일·안전·일반 선호 정렬에서 여전히 주력입니다.

> 🛡 **안전·보안 박스 — 선호 학습은 양날의 검**
>
> - **역방향 DPO**: DPO는 몇백 쌍만으로도 행동을 크게 바꿀 수 있습니다. 같은 이유로 chosen과 rejected를 뒤바꾼 데이터로 안전 정렬을 되돌리는 것도 쉽습니다. 오픈 웨이트 모델의 안전 장치가 '학습으로 지울 수 있는 층'이라는 점은 공개 정책을 결정할 때 고려할 요소입니다(52장, 66장).
> - **선호 데이터 중독**: 선호 쌍에 특정 트리거가 있을 때만 rejected를 선호하도록 소수 쌍을 심으면 백도어가 생길 수 있습니다(62장). 외부 선호 데이터셋은 출처와 무결성을 확인하세요.
> - **붕괴 감지**: 실습처럼 지표는 좋은데 모델이 무너지는 경우가 있으므로, 배포 전 자동 평가(유창성, 반복률, 안전 평가 세트)를 파이프라인에 넣어야 합니다(60장).

## 정리

- DPO는 RLHF 최적해 $\pi^* \propto \pi_{\text{ref}}e^{r/\beta}$를 뒤집어 보상을 $\beta\log(\pi/\pi_{\text{ref}})$로 표현하고, 브래들리-테리 손실에 넣어 $Z(x)$를 상쇄시킨 분류 손실이다.
- 보상 모델·가치 모델·온라인 생성이 필요 없어 구현이 단순하지만, 오프라인 데이터의 한계와 과적합·장황함 편향이 있다.
- IPO(제곱 손실), KTO(단일 라벨), ORPO(SFT+오즈비, 참조 없음), SimPO(길이 정규화, 참조 없음)가 각 약점을 보완한다.
- 실습: 작은 학습률에서는 응답이 조금 짧아졌고(96.6→88.1/82.6토큰), 10배 큰 학습률에서는 마진 +6.9·정확도 100%와 함께 모델이 붕괴했다. `r_chosen`이 음수가 되는 우도 변위가 경고 신호였다.

## 확인 문제

1. (🟢) 기출문제 비유에서 '평소의 나와 비교하며'는 DPO 식의 어느 부분인가?
2. (🟡) DPO 유도에서 $Z(x)$가 사라지는 이유를 한 문장으로 설명하라. 서로 다른 프롬프트의 답을 비교하는 쌍이라면 어떻게 되는가?
3. (🟡) 학습 시작 시 DPO 손실이 $\log 2$인 이유는?
4. (🟡) 실습의 lr=5e-5 실행에서 마진은 커졌는데 생성이 망가진 이유를 `r_chosen`, `r_rejected`의 부호로 설명하라.
5. (🟡) 서비스에서 👍/👎 피드백만 모인다면 어떤 방법을 쓰겠는가? 그 이유는?
6. (🔴) SimPO가 길이로 정규화한 평균 로그 확률을 쓰는 것이 장황함 편향을 어떻게 줄이는지, 그리고 이로 인해 생길 수 있는 반대 방향의 편향은 무엇인지 논하라.

## 참고문헌

- [Rafailov 2023] Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS.
- [Azar 2023] Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO).* AISTATS 2024.
- [Ethayarajh 2024] Ethayarajh et al. *KTO: Model Alignment as Prospect Theoretic Optimization.* ICML.
- [Hong 2024] Hong, Lee, Thorne. *ORPO: Monolithic Preference Optimization without Reference Model.* EMNLP.
- [Meng 2024] Meng, Xia, Chen. *SimPO: Simple Preference Optimization with a Reference-Free Reward.* NeurIPS.
- [Xu 2024] Xu et al. *Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study.* ICML.
- [Xu 2024b] Xu et al. *Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation.* ICML.
- [Razin 2024] Razin et al. *Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization.* ICLR 2025.
- [Rafailov 2024] Rafailov et al. *From r to Q*: Your Language Model is Secretly a Q-Function.* COLM.
- [Dubois 2024] Dubois et al. *Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators.* arXiv:2404.04475.
- [Dubey 2024] Llama Team. *The Llama 3 Herd of Models.* arXiv:2407.21783.
- [Lambert 2024] Lambert et al. *Tülu 3: Pushing Frontiers in Open Language Model Post-Training.* arXiv:2411.15124.
