# 39장. 직접 선호 최적화 — DPO, IPO, KTO, ORPO, SimPO {#ch39}

> **한 줄 요약** — 보상 모델을 따로 만들고 강화학습을 돌리는 대신, "좋은 답의 확률은 올리고 나쁜 답의 확률은 내린다"는 분류 문제 하나로 RLHF와 같은 목표를 푸는 방법과 그 가족들.
>
> 난이도: 🟢 39.1 · 🟡 39.2–39.9 · 🔴 39.10

## 39.1 심사위원 없이 기출문제로 공부하기 🟢

38장의 요리사는 심사위원(보상 모델)의 점수를 받으며 연습했습니다. 그런데 심사위원을 따로 훈련시키고, 매일 요리를 만들어 채점받는 과정은 손이 많이 갑니다. 만약 심사위원이 과거에 내린 판정 기록, "이 접시가 저 접시보다 낫다"는 기록이 이미 수만 건 쌓여 있다면 어떨까요?

요리사는 그 기록을 직접 공부할 수 있습니다. "이긴 접시처럼 만들 가능성은 높이고, 진 접시처럼 만들 가능성은 낮춘다." 단, 원래 자기 요리 스타일에서 너무 벗어나지 않도록 '평소의 나'와 비교하면서요. 심사위원도, 매일 밤의 연습 시합도 필요 없습니다.

2023년 스탠퍼드 연구진이 발표한 **직접 선호 최적화(Direct Preference Optimization, DPO)**[Rafailov 2023]가 바로 이 아이디어입니다. 논문의 부제는 *"Your Language Model is Secretly a Reward Model"*, 즉 언어 모델 자체가 이미 보상 모델이라는 것입니다. DPO는 수학적으로 RLHF와 같은 최적해를 겨냥하면서도 구현은 SFT만큼 단순해서, 발표 1년 만에 Zephyr, Tülu 2, Llama 3 등 수많은 오픈 모델의 정렬 단계에 쓰였습니다. 이 장에서는 DPO를 유도하고, 그 약점을 보완하려는 IPO·KTO·ORPO·SimPO 가족을 정리한 뒤, 실습에서 DPO가 **얼마나 쉽게 모델을 망가뜨릴 수 있는지**까지 직접 확인합니다.

### 비유 하나 더: 오답 노트 🟢

시험 공부를 잘하는 학생은 오답 노트를 씁니다. 틀린 문제 옆에 정답 풀이를 나란히 적고, "내가 왜 이쪽을 골랐고, 왜 저쪽이 맞는가"를 비교합니다. 맞힌 문제는 다시 볼 필요가 별로 없지요. DPO가 바로 이렇게 공부합니다. 선호 쌍 하나는 '정답 풀이(chosen)'와 '내 오답(rejected)'이 나란히 적힌 오답 노트 한 줄이고, 39.2에서 보듯 DPO는 **이미 잘 구분하는 쌍은 거의 무시하고, 헷갈리는 쌍에 집중**합니다.

다만 오답 노트에도 함정이 있습니다. 오답만 열심히 지우다 보면 정답까지 같이 흐려질 수 있습니다. "이렇게 쓰면 안 된다"는 것만 배우고 "이렇게 써야 한다"는 감각을 잃는 것이지요. 39.5의 실습과 39.6의 장난감 실험이 이 현상을 숫자로 보여 줍니다.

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

### 풀이 예제 39-1: DPO 손실을 숫자로

선호 쌍 하나에 대해 정책과 참조 모델의 시퀀스 로그 확률(토큰 로그 확률의 합)이 다음과 같다고 합시다. $\beta=0.1$.

| | 정책 $\log\pi_\theta$ | 참조 $\log\pi_\text{ref}$ |
|---|---|---|
| chosen $y_w$ | −12.0 | −14.0 |
| rejected $y_l$ | −20.0 | −19.0 |

1. 암묵적 보상: $\hat r_w = 0.1\times(-12.0+14.0) = +0.20$, $\hat r_l = 0.1\times(-20.0+19.0) = -0.10$
2. 마진: $\hat r_w - \hat r_l = 0.30$
3. 손실: $-\log\sigma(0.30) = -\log 0.5744 = 0.554$
4. 기울기 가중치: $\sigma(\hat r_l - \hat r_w) = \sigma(-0.30) = 0.426$

정책은 참조보다 chosen을 $e^{2}\approx7.4$배 더 그럴듯하게, rejected를 $e^{-1}\approx0.37$배로 덜 그럴듯하게 보고 있습니다. 방향은 맞지만 $\beta$가 곱해져 마진은 0.3에 불과하므로 아직 가중치 0.43으로 꽤 강하게 학습합니다. 시작점(정책=참조)이었다면 마진 0, 손실 $\log2=0.693$, 가중치 0.5였을 것입니다. `code/dpo_toy.py` (1)의 출력입니다.

```text
(1) DPO 손실 손계산
  r̂_w=+0.20 r̂_l=-0.10 마진=+0.30 손실=0.5544 가중치σ(-m)=0.4256
```

눈여겨볼 점은 **참조 모델의 값이 꼭 필요하다**는 것입니다. 정책만 보면 chosen(−12)이 rejected(−20)보다 이미 훨씬 그럴듯하지만, DPO는 그 절댓값이 아니라 '참조에서 얼마나 움직였나'를 봅니다. chosen이 원래 짧거나 흔한 문장이라 참조에서도 확률이 높았다면, 그 차이는 학습 신호가 되지 않습니다. 실무에서는 참조 로그 확률을 학습 전에 한 번 계산해 저장해 두면(TRL의 `precompute_ref_log_probs`) 학습 중 참조 모델을 메모리에 올리지 않아도 됩니다.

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

### 풀이 예제 39-2: 결정적 선호에서 DPO는 멈추지 않는다

39.4의 IPO 동기를 직접 확인해 봅시다. 답이 두 개뿐인 정책에서, 같은 쌍을 항상 "$y_w$가 낫다"고 학습시킵니다(선호 확률 1). 참조는 50:50, $\beta=\tau=0.1$입니다(`dpo_toy.py` (2), 로그비 차는 해당 스텝 갱신 직전 값).

```text
(2) 결정적 선호(같은 쌍을 항상 w>l): 정책 로짓 2개, 참조는 균등. IPO 목표 로그비차 1/(2τ)=5 (τ=0.1)
  dpo step    0  로그비차   0.00  π(y_w)=0.5250  KL(π||ref)=0.001
  dpo step  100  로그비차   7.94  π(y_w)=0.9997  KL(π||ref)=0.690
  dpo step  500  로그비차  21.79  π(y_w)=1.0000  KL(π||ref)=0.693
  dpo step 2000  로그비차  36.22  π(y_w)=1.0000  KL(π||ref)=0.693
  ipo step    0  로그비차   0.00  π(y_w)=0.5987  KL(π||ref)=0.020
  ipo step  100  로그비차   5.00  π(y_w)=0.9933  KL(π||ref)=0.653
  ipo step  500  로그비차   5.00  π(y_w)=0.9933  KL(π||ref)=0.653
  ipo step 2000  로그비차   5.00  π(y_w)=0.9933  KL(π||ref)=0.653
```

DPO는 2,000스텝이 지나도 로그비 차이를 7.9 → 21.8 → 36.2로 계속 키웁니다. $\pi(y_w)$는 이미 1.0000인데도요. 시그모이드 손실은 마진이 아무리 커도 기울기가 정확히 0이 되지 않으므로, 데이터가 "100% 확실"하다고 말하면 끝까지 밀어붙입니다. 실제 언어 모델에서는 이 밀어붙임이 39.5 실습의 붕괴처럼 엉뚱한 곳으로 새어 나갑니다. 반면 IPO는 로그비 차이 $1/(2\tau)=5$에 정확히 멈추고 $\pi(y_w)=0.9933$에서 머뭅니다. "아무리 확실해도 이 이상은 밀지 않는다"는 상한이 KL 정규화의 역할을 되살린 것입니다. 실제 선호 데이터에는 한 쌍이 한 번만 등장하므로 '결정적'이기 쉽고, 이것이 IPO 논문이 지적한 DPO 과적합의 핵심입니다.

![그림 39-3. 마진 h에 따른 손실 모양. DPO(파랑)는 h가 커져도 기울기가 남고, IPO(주황)는 목표 마진에서 최소가 되며, 힌지(보라)는 일정 마진 이상에서 기울기가 0이 된다.](figures/03-loss-shapes.svg)

### KTO — 쌍이 없어도 된다

실제 서비스에서 얻기 쉬운 피드백은 쌍이 아니라 "👍/👎" 같은 **단일 라벨**입니다. KTO[Ethayarajh 2024]는 카너먼-트버스키의 전망 이론(prospect theory)에서 영감을 받아, 각 답의 암묵적 보상을 참조점(정책과 참조의 KL 추정치)과 비교해 좋은 답은 위로, 나쁜 답은 아래로 미는 손실을 제안했습니다. 손실 회피처럼 나쁜 답에 다른 가중치를 줄 수 있습니다. 쌍 데이터를 만들 필요가 없어 데이터 수집이 훨씬 쉽습니다.

### ORPO — SFT와 선호 학습을 한 번에, 참조 모델 없이

ORPO[Hong 2024]는 SFT 손실에 **오즈비(odds ratio)** 항을 더해, 별도의 SFT 단계와 참조 모델 없이 한 번에 학습합니다.

$$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w) - \lambda\log\sigma\Big(\log\frac{\text{odds}_\theta(y_w)}{\text{odds}_\theta(y_l)}\Big),\quad \text{odds}(y) = \frac{P(y)}{1-P(y)}$$

참조 모델을 메모리에 올리지 않아도 되므로 자원이 절약됩니다.

**KTO를 숫자로.** KTO의 가치 함수는 답 하나의 로그비 $\rho = \log(\pi_\theta(y|x)/\pi_\text{ref}(y|x))$를 **참조점** $z_0$(정책과 참조 사이 KL의 배치 추정치)와 비교합니다. 바람직한 답은 $v = \lambda_D\,\sigma(\beta(\rho - z_0))$, 바람직하지 않은 답은 $v = \lambda_U\,\sigma(\beta(z_0 - \rho))$이고, 손실은 $\lambda - v$입니다. $\beta=0.1$, $z_0=2.0$, $\lambda_D=\lambda_U=1$로 네 경우를 계산해 봅시다.

| 라벨 | 로그비 $\rho$ | 인자 | $v$ | 손실 $1-v$ |
|---|---|---|---|---|
| 👍 | 8.0 | $0.1\times(8-2)=0.6$ | 0.646 | 0.354 |
| 👍 | 2.0 | $0$ | 0.500 | 0.500 |
| 👎 | 3.0 | $0.1\times(2-3)=-0.1$ | 0.475 | 0.525 |
| 👎 | −6.0 | $0.1\times(2+6)=0.8$ | 0.690 | 0.310 |

👍 답은 '평균적인 이동량'($z_0$)보다 더 많이 올라가야 점수를 얻고, 👎 답은 그보다 덜 올라가거나 내려가야 합니다. 참조점이 있기 때문에 쌍이 없어도 "다른 답들에 비해 얼마나"라는 비교가 생깁니다. $\lambda_D$와 $\lambda_U$를 다르게 주면 손실 회피(나쁜 답을 더 강하게 피하기)를 표현할 수 있고, 👍와 👎의 개수가 불균형할 때 이 비율로 보정합니다.

**ORPO를 숫자로.** ORPO의 오즈는 길이로 정규화한 평균 토큰 확률 $P$로 계산합니다. chosen의 $P=0.30$, rejected의 $P=0.20$이면 오즈는 $0.30/0.70=0.429$, $0.20/0.80=0.250$, 로그 오즈비 $\ln(0.429/0.250)=0.539$, 선호 항 손실 $-\log\sigma(0.539)=0.460$입니다. 로그 확률비($\ln(0.30/0.20)=0.405$)보다 로그 오즈비가 더 크다는 점에 주목하세요. 확률이 1에 가까워질수록 오즈는 급격히 커지므로, 오즈비는 이미 높은 chosen 확률을 더 높이는 쪽을 크게 쳐 줍니다. 두 확률이 비슷한($0.30$ vs $0.29$) 경우 로그 오즈비는 0.048, 손실 0.669로 강한 학습 신호를 받습니다. SFT 항이 chosen의 우도를 붙잡고 있으므로, 39.6에서 본 우도 변위가 구조적으로 덜 일어납니다.

### SimPO — 길이로 정규화하고, 참조 모델을 버린다

DPO의 암묵적 보상은 토큰 로그 확률의 **합**이라 긴 답일수록 절댓값이 커지고, 이것이 **장황해지는 편향**과 연결된다는 지적이 있었습니다. 또 학습 때의 보상(참조 대비 로그비)과 생성 때 쓰는 기준(정책의 우도)이 다르다는 문제도 있습니다. SimPO[Meng 2024]는 보상을 **평균 로그 확률**로 바꾸고 참조 모델을 없앤 뒤, 목표 마진 $\gamma$를 둡니다.

$$\mathcal{L}_{\text{SimPO}} = -\log\sigma\Big(\frac{\beta}{|y_w|}\log\pi_\theta(y_w|x) - \frac{\beta}{|y_l|}\log\pi_\theta(y_l|x) - \gamma\Big)$$

### 풀이 예제 39-3: 합과 평균 — SimPO가 길이를 다루는 방식

SimPO의 동기를 숫자로 봅시다. 30토큰짜리 좋은 답의 로그 확률 합이 −30, 10토큰짜리 나쁜 답이 −12라 하면,

- **합으로 보면** chosen이 18만큼 "덜 그럴듯"합니다. 긴 답은 곱해지는 확률이 많아 합이 작아지기 마련이지요. 참조 모델 없이 합을 그대로 보상으로 쓰면 긴 좋은 답이 불리해집니다. (DPO는 참조 대비 로그비를 쓰므로 이 효과가 상당 부분 상쇄되지만, 정책이 참조에서 멀어질수록 길이에 비례해 로그비가 커져 길이 편향의 통로가 됩니다.)
- **평균으로 보면** chosen −1.00 > rejected −1.20으로, 토큰당으로는 좋은 답이 더 그럴듯합니다.

![그림 39-4. 합과 평균. 길이가 다른 두 답을 비교할 때 평균 로그 확률은 길이의 영향을 덜 받는다.](figures/06-simpo-length.svg)

SimPO($\beta=2.0$, $\gamma=0.5$)의 시그모이드 인자는 $2.0\times(-1.00+1.20) - 0.5 = -0.10$이라 손실 0.744로, 아직 목표 마진에 못 미쳐 학습 신호가 남습니다. 반대로 짧은 좋은 답(6토큰, −6)과 긴 나쁜 답(12토큰, −24)이면 평균 차이 +1.00, 인자 +1.50, 손실 0.201로 이미 잘 구분된 쌍입니다. (`dpo_toy.py` (4)의 출력과 같습니다.) 평균을 쓰면 '길게 써서 점수 벌기'와 '짧게 써서 점수 벌기'가 모두 어려워집니다. 다만 평균은 길이 정보를 아예 지우므로, 정말로 긴 답이 필요한 과제(상세한 설명)에서 그 필요를 배우는 것도 어렵게 만든다는 점이 확인 문제 6의 논점입니다.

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

> 🧪 **해 볼 것** — (1) β를 0.5로 키우거나 SFT 항을 섞어 붕괴가 막히는지 보세요(`python dpo_trl.py "sigmoid@5e-5@0.5" "sigmoid+sft@5e-5"`, 결과는 바로 아래). (2) chosen도 모델이 생성하게 하되(예: "한 문장으로 답하라"는 시스템 프롬프트를 붙여 생성), 학습 때는 그 시스템 프롬프트를 빼는 방식으로 스타일 차이를 줄여 보세요. 이것이 문맥 증류(context distillation)이며 40장의 원칙 학습에도 쓰입니다.

### 해 본 것: β를 키우거나 SFT 항을 섞으면

위의 교훈 2를 실제로 확인했습니다. 코드는 실행 인자를 `손실[+손실]@학습률[@β]` 꼴로 받도록 고쳤습니다(그래서 아래 헤더에는 β가 함께 찍힙니다). 붕괴했던 lr=5e-5를 그대로 두고 ① β만 0.5로 키운 실행과 ② β=0.1에 SFT 손실을 섞은 실행(`sigmoid+sft`)입니다. MPS에서의 실제 출력입니다.

```text
=== loss_type=sigmoid, lr=5e-5, β=0.5 ===
  step   5  loss 0.256  margin +3.71  acc 0.93  r_chosen +0.70  r_rejected -3.01
  step  10  loss 0.026  margin +15.50  acc 1.00  r_chosen +1.28  r_rejected -14.22
  step  15  loss 0.009  margin +21.34  acc 1.00  r_chosen +1.20  r_rejected -20.14
  [sigmoid@5e-5@0.5] Q: What is photosynthesis?
         A: 'Photosynthesis is like a big green plant.'
  [sigmoid@5e-5@0.5] Q: Why is the sky blue?
         A: 'Because the sun is shining and the sky is blue.'
  [sigmoid@5e-5@0.5] 처음 보는 질문 8개의 평균 응답 길이 37.4 토큰 (최대 120)

=== loss_type=sigmoid+sft, lr=5e-5, β=0.1 ===
  step   5  loss 1.677  margin +0.75  acc 0.93  r_chosen +0.23  r_rejected -0.52
  step  10  loss 0.740  margin +2.81  acc 1.00  r_chosen +0.79  r_rejected -2.02
  step  15  loss 0.415  margin +3.84  acc 1.00  r_chosen +1.04  r_rejected -2.81
  [sigmoid+sft@5e-5] Q: What is photosynthesis?
         A: 'Photosynthesis is the process by which plants, algae, and some bacteria convert light energy into chemical energy.'
  [sigmoid+sft@5e-5] Q: Why is the sky blue?
         A: "The sky is blue because of a process called Rayleigh scattering. When sunlight passes through Earth's atmosphere, it encounters tiny particles like nitrogen and"
  [sigmoid+sft@5e-5] 처음 보는 질문 8개의 평균 응답 길이 19.4 토큰 (최대 120)
```

- **β=0.5**: `r_chosen`이 끝까지 양수(+1.20)로 유지되었고, 말을 잃는 붕괴는 사라졌습니다. 평균 길이도 37.4토큰으로 줄었습니다. 그러나 "광합성은 커다란 초록 식물 같은 것"처럼 **짧지만 내용이 빈** 답이 나왔습니다. 마진이 +21.3까지 벌어진 것을 보면, 큰 β에서도 학습률이 크면 여전히 rejected를 세게 밀어내고 있습니다. 덜 망가졌을 뿐 원하는 결과는 아닙니다.
- **SFT 항 추가**: 평균 길이가 19.4토큰으로 가장 짧아졌는데도, 광합성 답은 정확한 한 문장 정의입니다. `r_chosen`이 +1.04로 확실히 올라갔고 마진(+3.84)은 β=0.5 실행보다 훨씬 작습니다. chosen을 직접 학습하는 SFT 항이 '좋은 답 쪽으로 가는 길'을 알려 주었기 때문에, 나쁜 답을 무리하게 밀어낼 필요가 없었던 것입니다. 39.6의 장난감 실험과 같은 결론이며, Llama 3가 DPO에 NLL 항을 더한 이유이기도 합니다. 다만 하늘 질문의 답은 여전히 길었습니다(120토큰 제한에서 잘림). 30쌍으로는 모든 질문의 습관을 고치지 못합니다.

같은 학습률에서 손실 설계 하나로 결과가 '붕괴 → 빈약 → 정확하고 짧음'으로 바뀌었습니다. 그리고 세 실행 모두 학습 지표(정확도 1.00)는 똑같이 완벽했다는 점을 다시 한번 강조해 둡니다.

## 39.6 우도 변위를 손바닥 위에서 재현하기 💻

39.5에서 `r_chosen`이 음수가 되며 모델이 무너졌습니다. 왜 '좋은 답을 올리고 나쁜 답을 내리라'는 손실이 좋은 답까지 내리게 될까요? 답은 **좋은 답과 나쁜 답이 표현을 공유한다**는 데 있습니다. `dpo_toy.py` (3)은 이를 가장 작은 모델로 보여 줍니다.

- 후보 답 5개가 2차원 특징 벡터 $e_i$를 가지고, 정책의 로짓은 $e_i\cdot\theta$입니다. 언어 모델에서 비슷한 문장은 비슷한 은닉 표현을 공유하는 것을 흉내 낸 것입니다.
- chosen $e_0=(1, 0.15)$와 rejected $e_1=(1, -0.15)$는 **거의 같은 방향**입니다. 같은 질문에 대한 비슷한 두 답이지요. 나머지 셋은 엉뚱한 답입니다. 엉뚱한 답 A는 $(0, 1)$입니다.
- 참조 정책 $\theta_0=(1.5, 0)$에서 출발해 DPO($\beta=0.1$)로 300스텝 학습하고, 같은 설정에 chosen의 SFT 손실(음의 로그 우도)을 더한 버전과 비교합니다.

```text
(3) 우도 변위: 답 5개가 2차원 특징을 공유하는 정책 logit_i = e_i·θ
  참조 확률: 0.401 0.401 0.089 0.020 0.089
  DPO                step   0  π=[0.401 0.400 0.090 0.020 0.089]  r_chosen +0.000  마진 +0.000
  DPO                step  50  π=[0.418 0.373 0.129 0.020 0.060]  r_chosen +0.004  마진 +0.011
  DPO                step 300  π=[0.329 0.169 0.484 0.012 0.006]  r_chosen -0.020  마진 +0.066
  DPO+SFT(RPO, α=1)  step   0  π=[0.415 0.405 0.089 0.016 0.075]  r_chosen +0.003  마진 +0.000
  DPO+SFT(RPO, α=1)  step  50  π=[0.607 0.327 0.065 0.000 0.001]  r_chosen +0.041  마진 +0.061
  DPO+SFT(RPO, α=1)  step 300  π=[0.858 0.115 0.027 0.000 0.000]  r_chosen +0.076  마진 +0.201
```

![그림 39-5. 우도 변위. DPO만 쓰면 chosen과 rejected가 함께 내려가고 확률이 엉뚱한 답 A로 몰린다. SFT 항을 더하면 확률이 chosen으로 모인다(장난감 실행 결과).](figures/04-displacement.svg)

DPO만 쓴 경우, 마진은 꾸준히 커졌습니다(+0.066). 그런데 확률을 보면 chosen은 0.401 → 0.329로 **떨어졌고**, rejected는 0.169로 더 크게 떨어졌으며, 늘어난 확률은 엉뚱한 답 A(0.089 → 0.484)로 갔습니다. `r_chosen`이 −0.020으로 음수가 된 것도 39.5 실습과 똑같은 신호입니다.

이유는 기울기의 방향에 있습니다. DPO 손실을 줄이는 방향은 $\nabla(\log\pi_w - \log\pi_l) = e_w - e_l = (0, 0.3)$, 즉 **두 답의 차이 방향**입니다. 두 답이 비슷할수록 이 차이 벡터는 두 답 자체와 거의 직교하고, 오히려 그 방향을 가장 잘 대표하는 다른 답(A)의 로짓을 크게 올립니다. 실제 언어 모델에서는 이 '다른 답'이 반복·무의미한 문장일 수도 있습니다. [Razin 2024]는 chosen과 rejected의 은닉 표현이 비슷한 쌍일수록 우도 변위가 심하다는 것을 이론과 실험으로 보이고, 그런 쌍을 걸러 내는 방법을 제안했습니다.

SFT 항을 더하자(이를 RPO 또는 'DPO + NLL'이라 부릅니다) chosen이 0.858로 올라가고 엉뚱한 답은 0.027로 줄었습니다. chosen의 우도를 직접 붙잡아 두는 닻 역할입니다. 39.7에서 보듯 Llama 3도 DPO에 이 항을 더했습니다.

## 39.7 산업 사례와 반복 DPO 🟡

> 📋 **사례 연구 — Zephyr: 사람 라벨 없이 DPO로 만든 7B 챗봇**
>
> 2023년 10월 Hugging Face 연구진의 Zephyr-7B-β는 DPO가 실전에서 통한다는 것을 보여 준 초기 사례입니다[Tunstall 2023]. Mistral 7B를 UltraChat 대화(강한 모델이 생성)로 SFT한 뒤, **UltraFeedback**의 AI 판정 선호 데이터(GPT-4가 여러 모델의 답을 채점해 만든 데이터)로 DPO를 했습니다. 사람 라벨링이나 강화학습 없이 '증류된 SFT + 증류된 DPO(dDPO)'만으로, 모델 카드 기준 MT-Bench 7.34점을 기록해 공개 당시 7B 채팅 모델 중 최상위권이었습니다. 저자들은 DPO 단계에서 학습 손실이 계속 내려가며 과적합 징후를 보였지만 오히려 MT-Bench 점수는 올랐다는 관찰도 보고했는데, 이는 **DPO의 학습 지표와 생성 품질이 따로 놀 수 있다**는 39.5의 교훈과 같은 맥락입니다. 동시에 모델 카드는 안전 정렬을 따로 하지 않아 문제가 되는 출력을 낼 수 있다고 명시했습니다.

> 📋 **사례 연구 — Llama 3의 DPO 세부**
>
> Llama 3 보고서는 각 사후학습 라운드에서 거절 샘플링 SFT 다음에 DPO를 썼으며, 몇 가지 수정을 밝혔습니다[Dubey 2024]. 첫째, chosen과 rejected 모두에 등장하는 헤더·종료 토큰 같은 **서식 토큰을 손실에서 가렸습니다**. 두 답에 공통된 토큰이 손실에 섞이면 상충하는 신호(같은 토큰을 올리면서 내리기)가 생겨, 꼬리 반복이나 종료 토큰을 갑자기 내놓는 문제가 생긴다고 설명했습니다. 둘째, chosen에 **음의 로그 우도(NLL) 손실을 계수 0.2로 더해** 학습을 안정시켰습니다. 39.6의 장난감 실험에서 본 SFT 닻과 같은 아이디어입니다. 또 선호 데이터는 최신 라운드의 모델로 생성한 답 위주로 구성했습니다.

Tülu 3는 길이로 정규화한 DPO 변형을 썼고, 선호 데이터에 **현재 SFT 모델이 생성한 답**(온-정책)과 다른 여러 모델의 답을 섞어 심판 모델로 판정했습니다[Lambert 2024]. 이 사례들의 공통점은 '공개 선호 데이터셋을 한 번 학습'하는 순수 오프라인 DPO가 아니라, **현재 모델의 출력으로 쌍을 다시 만들어 반복하는** 방식이라는 것입니다.

![그림 39-6. 반복(온라인) DPO의 고리. 현재 정책으로 답을 생성하고, 판정해 쌍을 만들고, DPO로 학습한 뒤 다시 돈다.](figures/05-iterative-dpo.svg)

반복 DPO의 각 라운드에서 참조 모델을 무엇으로 둘지는 선택 사항입니다. 매 라운드의 시작 정책을 새 참조로 삼으면 정책이 라운드마다 조금씩 멀리 갈 수 있고, 처음 SFT 모델을 계속 참조로 두면 전체 이동 거리가 제한됩니다. 생성 → 판정 → 학습을 배치 단위로 아주 자주 돌리면 온라인 DPO가 되고, 이는 38장의 PPO·GRPO와 점점 비슷해집니다. 결국 선호 최적화의 여러 방법은 **'데이터를 누가, 언제 만드는가'**와 **'손실을 어떤 모양으로 주는가'**라는 두 축 위의 점들이라고 볼 수 있습니다.

## 39.8 실무 레시피 🟡

| 항목 | 출발값 |
|---|---|
| 시작 모델 | 같은 분포로 SFT를 마친 모델 (참조 = 이 모델) |
| β | 0.1 (잡음 많으면 0.3~0.5) |
| 학습률 | 전체 미세조정 5e-7 ~ 5e-6, LoRA 5e-6 ~ 5e-5 |
| 에폭 | 1~2 (그 이상은 과적합 쉬움) |
| 데이터 | 온-정책 생성 답을 판정해 만든 쌍이 가장 효과적. chosen과 rejected의 길이 차이 점검 |
| 모니터링 | `rewards/chosen` 추이, 생성 길이, 별도 평가 세트(예: AlpacaEval 길이 보정 승률) |

### 선호 쌍은 어떻게 만드나

DPO의 성패는 손실 함수보다 **쌍의 질**에 달려 있는 경우가 많습니다. 실무에서 쓰이는 방법을 정리하면 다음과 같습니다.

1. **여러 모델의 답 + 심판**: 같은 프롬프트에 여러 모델(또는 같은 모델의 여러 샘플)로 답을 만들고, 심판(사람, RM, 강한 LLM)이 점수를 매긴 뒤 최고점을 chosen, 최저점(또는 무작위 하나)을 rejected로 삼습니다. UltraFeedback[Cui 2023]은 약 6.4만 개 프롬프트마다 여러 모델의 답 4개를 모으고 GPT-4가 지시 준수·진실성·정직성·도움됨의 측면에서 채점한 데이터로, Zephyr를 비롯한 많은 DPO 모델의 재료가 되었습니다.
2. **온-정책 쌍**: 학습할 모델 자신의 답을 여러 개 뽑아 판정합니다. 정책과 데이터의 분포가 가까워 39.3에서 말한 분포 이동 문제가 줄어듭니다.
3. **수정 쌍**: 모델의 답을 사람이나 강한 모델이 고친 버전을 chosen으로 둡니다. 두 답이 대부분 같고 문제 부분만 다르므로 신호가 정확하지만, 39.6에서 본 것처럼 **너무 비슷한 쌍은 우도 변위를 키울 수 있어** SFT 항을 함께 쓰는 편이 안전합니다.
4. **규칙 기반 쌍**: 정답이 확인 가능한 과제(수학, 코드)에서는 맞은 답을 chosen, 틀린 답을 rejected로 자동 구성합니다.

어떤 방법이든 점검할 것은 같습니다. ① chosen과 rejected의 **길이 분포**가 체계적으로 다르지 않은가, ② chosen이 실제로 좋은가(심판의 오류율), ③ 특정 말투나 서식이 chosen에만 몰려 있지 않은가(38장의 말투 편향 실험), ④ 벤치마크 문제와 겹치지 않는가.

**길이 편향 점검**은 필수입니다. 선호 데이터에서 chosen이 rejected보다 평균적으로 길면, DPO는 '길게 쓰기'를 배웁니다. 공개 리더보드의 일부 개선이 실제로는 길이 증가였다는 분석이 나오면서, AlpacaEval은 길이 보정 승률(length-controlled win rate)[Dubois 2024]을 도입했습니다.

## 39.9 흔한 실수와 FAQ 🟡

- **"DPO 전에 SFT를 꼭 해야 하나요?"** 대부분의 경우 그렇습니다. 참조 모델이 선호 데이터의 답들과 너무 다른 분포에 있으면 로그비가 극단적인 값이 되어 학습이 불안정해집니다. 선호 데이터의 chosen으로 먼저 SFT하는 것이 원 논문의 권고이기도 합니다. ORPO는 이 두 단계를 하나로 합친 방법입니다.
- **"정확도가 1.0인데 모델이 이상해요."** 39.5와 39.6의 우도 변위입니다. `rewards/chosen`의 부호, 생성 길이, 반복률을 함께 보세요.
- **"chosen과 rejected가 거의 같은 쌍이 많아요."** 서식 토큰처럼 공통된 부분은 손실에서 가리는 것이 좋고(Llama 3), 표현이 지나치게 비슷한 쌍은 우도 변위를 키우므로 걸러 내거나 SFT 항을 더하세요.
- **"응답이 점점 길어져요."** chosen이 rejected보다 체계적으로 긴 데이터인지 먼저 확인하세요. 길이를 맞춘 쌍을 고르거나, 길이 정규화 변형(SimPO, 길이 정규화 DPO)을 쓰거나, 길이 차이에 대한 패널티를 넣는 방법이 있습니다.
- **"β를 키웠는데 아무 변화가 없어요."** β는 KL 강도이므로 키우면 참조에서 덜 움직입니다. 변화가 너무 작다면 β를 줄이거나 학습률을 올리되, 둘 다 붕괴 위험과 맞바꾸는 손잡이임을 기억하세요.
- **"LoRA로 DPO를 해도 되나요?"** 됩니다. 참조 모델을 '어댑터를 끈 정책'으로 쓰면 참조 모델을 따로 올릴 필요도 없습니다(TRL이 PEFT 모델에서 자동으로 이렇게 합니다). 학습률은 37장처럼 전체 미세조정보다 크게 잡습니다.
- **"KTO와 DPO 중 무엇을 쓸까요?"** 쌍 데이터가 있으면 DPO 계열이 출발점이고, 👍/👎 단일 피드백만 있거나 좋은 예와 나쁜 예의 수가 크게 불균형하면 KTO가 자연스럽습니다.

## 39.10 연구자 노트: DPO는 정말 RLHF와 같은가 🔴

- **같은 최적해, 다른 최적화**: DPO와 RLHF는 같은 목적 함수의 같은 최적해를 겨냥하지만, 그것은 '모든 가능한 답에 대한 선호를 안다'는 이상적 가정에서입니다. 유한한 오프라인 데이터에서 DPO는 데이터에 없는 답의 확률을 통제하지 못해, 위 실습처럼 엉뚱한 답에 확률이 몰릴 수 있습니다[Xu 2024]. PPO는 정책이 실제로 생성한 답을 RM이 평가하므로 이 문제가 덜합니다(대신 RM 해킹이 있습니다).
- **토큰 수준 해석**: DPO의 암묵적 보상은 토큰별 로그비의 합이므로, 사실상 토큰 단위 보상(credit assignment)을 학습한다는 해석도 있습니다[Rafailov 2024].
- **온라인화**: Online DPO, 반복 DPO, Self-Rewarding(40장)처럼 현재 정책의 출력을 계속 판정해 쌍을 새로 만드는 방식이 오프라인 DPO의 한계를 줄입니다. 결국 "온-정책 데이터가 중요하다"는 RL의 교훈으로 되돌아오는 셈입니다.
- **자기 대국과 자기 보상**: SPIN[Chen 2024]은 사람이 쓴 SFT 답을 chosen, 현재 모델이 생성한 답을 rejected로 삼아 DPO와 비슷한 손실로 반복 학습하는 '자기 대국(self-play)' 방식을 제안했습니다. 39.5 실습에서 rejected로 모델 자신의 답을 쓴 것과 같은 발상입니다. Self-Rewarding[Yuan 2024]은 판정까지 모델 자신이 하게 해 반복 DPO의 고리를 사람 없이 돌립니다(40장).
- **추론 과정에 DPO를**: 수학 풀이 전체가 아니라 **첫 번째로 틀린 단계**를 chosen/rejected로 비교하는 단계 수준 DPO(Step-DPO 등)가 제안되었습니다. 긴 풀이 전체를 하나의 쌍으로 비교하면 어느 단계가 문제였는지 신호가 희석되기 때문입니다. 다만 2025년 이후 추론 모델의 주류는 검증 가능한 보상을 쓰는 온라인 RL(41장)입니다.
- **멀티모달로의 확장**: 이미지에 없는 내용을 지어내는 환각을 줄이기 위해, 비전-언어 모델에도 '환각이 있는 답 vs 고친 답' 쌍으로 DPO를 적용하는 연구가 이어졌습니다(55장).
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
- 결정적 선호에서 DPO는 로그비 차이를 끝없이 키우고(장난감에서 2,000스텝 후 36.2), IPO는 목표 마진 5에서 멈췄다.
- chosen과 rejected가 비슷하면 DPO는 둘 다 낮추고 확률을 엉뚱한 답으로 보낸다(우도 변위). chosen에 SFT 항을 더하면 막을 수 있다.
- 실무 사례(Zephyr, Llama 3, Tülu 3)는 순수 오프라인 DPO가 아니라 현재 모델의 출력으로 쌍을 다시 만드는 반복 DPO를 쓴다.
- 실습: 작은 학습률에서는 응답이 조금 짧아졌고(96.6→88.1/82.6토큰), 10배 큰 학습률에서는 마진 +6.9·정확도 100%와 함께 모델이 붕괴했다. `r_chosen`이 음수가 되는 우도 변위가 경고 신호였다.

## 확인 문제

1. (🟢) 기출문제 비유에서 '평소의 나와 비교하며'는 DPO 식의 어느 부분인가?
2. (🟡) DPO 유도에서 $Z(x)$가 사라지는 이유를 한 문장으로 설명하라. 서로 다른 프롬프트의 답을 비교하는 쌍이라면 어떻게 되는가?
3. (🟡) 학습 시작 시 DPO 손실이 $\log 2$인 이유는?
4. (🟡) 실습의 lr=5e-5 실행에서 마진은 커졌는데 생성이 망가진 이유를 `r_chosen`, `r_rejected`의 부호로 설명하라.
5. (🟡) 서비스에서 👍/👎 피드백만 모인다면 어떤 방법을 쓰겠는가? 그 이유는?
6. (🔴) SimPO가 길이로 정규화한 평균 로그 확률을 쓰는 것이 장황함 편향을 어떻게 줄이는지, 그리고 이로 인해 생길 수 있는 반대 방향의 편향은 무엇인지 논하라.
7. (🟡) 풀이 예제 39-1에서 $\beta$를 0.5로 바꾸면 마진, 손실, 기울기 가중치는 각각 얼마인가?
8. (🟡) 풀이 예제 39-2에서 IPO의 $\tau$를 0.05로 줄이면 정책은 어디에서 멈추는가? $\pi(y_w)$를 계산하라.
9. (🔴) 39.6의 장난감에서 rejected의 특징을 $e_1=(-1, 0)$(chosen과 정반대)으로 바꾸면 우도 변위가 일어날까? 기울기 방향으로 예측하라.

### 풀이

1. 참조 모델 $\pi_\text{ref}$와의 로그비 $\log(\pi_\theta/\pi_\text{ref})$입니다. 정책의 확률 그 자체가 아니라 '평소의 나(참조)'보다 얼마나 더/덜 그럴듯하게 보느냐를 보상으로 씁니다.
2. 같은 프롬프트 $x$의 두 답에 대해 $\beta\log Z(x)$가 똑같이 더해지므로 보상의 차이에서 상쇄됩니다. 프롬프트가 다르면 $Z(x)\neq Z(x')$이라 상쇄되지 않아 DPO의 유도가 성립하지 않습니다.
3. 시작 시 $\pi_\theta=\pi_\text{ref}$이므로 두 암묵적 보상이 모두 0, 마진 0, $-\log\sigma(0) = \log 2 \approx 0.693$입니다.
4. 마지막 스텝에서 `r_chosen` = −0.15, `r_rejected` = −7.05로 **둘 다 음수**입니다. 모델은 좋은 답의 확률도 참조보다 낮췄고, 나쁜 답을 훨씬 더 낮춰 마진을 벌었습니다. 빠져나간 확률 질량이 데이터에 없는 엉뚱한 출력(반복, 무의미한 문장)으로 갔습니다(우도 변위).
5. KTO처럼 단일 라벨을 직접 쓰는 방법이 자연스럽습니다. 쌍을 억지로 만들면(같은 프롬프트에 👍와 👎가 모두 있는 경우만 사용) 데이터 대부분을 버리게 됩니다.
6. 합 대신 평균을 쓰면 토큰 수가 늘어날수록 보상이 커지거나 작아지는 효과가 사라져, '길게 써서 점수 벌기'가 어려워집니다. 대신 길이 정보가 사라지므로, 실제로 긴 답이 더 좋은 과제(자세한 설명, 긴 코드)에서도 길이를 늘리는 동기를 주지 못하고, 짧은 답에 대한 상대적 선호나 지나치게 짧은 답으로의 편향이 생길 수 있습니다. 또 평균 로그 확률이 높은 '뻔하고 무난한' 표현을 선호하는 경향이 강해질 수 있습니다.
7. $\hat r_w = 0.5\times2 = 1.0$, $\hat r_l = 0.5\times(-1) = -0.5$, 마진 1.5. 손실 $-\log\sigma(1.5) = 0.201$, 가중치 $\sigma(-1.5) = 0.182$. β가 크면 같은 로그비도 더 큰 마진으로 평가되어 학습 신호가 빨리 줄어듭니다(참조에서 덜 움직임).
8. 목표 로그비 차이 $1/(2\times0.05) = 10$에서 멈춥니다. 참조가 50:50이므로 $\log(\pi_w/\pi_l) = 10$, $\pi_w = e^{10}/(1+e^{10}) \approx 0.99995$입니다. $\tau$가 작을수록 더 결정적인 정책을 허용합니다.
9. 차이 벡터 $e_w - e_l = (2, 0.15)$는 chosen 방향 $(1, 0.15)$와 거의 평행합니다. 이 방향으로 $\theta$가 움직이면 chosen의 로짓이 가장 크게 오르므로 우도 변위는 거의 일어나지 않습니다. 우도 변위는 **chosen과 rejected가 비슷할 때** 문제가 됩니다. 코드를 고쳐 확인해 보세요.

## 더 읽을거리

- Rafailov et al. 2023 — DPO 원 논문. 유도(부록 A)와 기울기 분석이 짧고 명료하다.
- Azar et al. 2023 — IPO. DPO와 RLHF를 하나의 틀(ΨPO)로 묶고 결정적 선호에서의 과적합을 분석한다.
- Razin et al. 2024 — 우도 변위의 원인과 데이터 필터링 처방.
- Tunstall et al. 2023 — Zephyr. 증류 SFT + 증류 DPO 레시피의 원형.
- Hugging Face TRL 문서의 DPOTrainer 항목 — `loss_type` 목록과 각 손실의 출처, 참조 로그 확률 사전 계산 옵션.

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
- [Tunstall 2023] Tunstall et al. *Zephyr: Direct Distillation of LM Alignment.* arXiv:2310.16944 (COLM 2024).
- [Chen 2024] Chen et al. *Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models (SPIN).* ICML 2024.
- [Yuan 2024] Yuan et al. *Self-Rewarding Language Models.* ICML 2024.
- [Cui 2023] Cui et al. *UltraFeedback: Boosting Language Models with Scaled AI Feedback.* ICML 2024.
