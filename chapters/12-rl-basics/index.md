# 12장. 강화학습 기초 {#ch12}

> **한 줄 요약** — 정답을 알려 주는 선생님 없이, 행동해 보고 받은 보상만으로 "어떤 상황에서 무엇을 해야 장기적으로 가장 이득인가"를 배운다. 오늘날 LLM을 사람의 선호와 추론 능력에 맞게 다듬는 RLHF·RLVR의 뿌리다.
>
> 난이도: 🟢 12.1 · 🟡 12.2–12.7 · 🔴 12.8

## 12.1 강아지에게 '앉아' 가르치기 🟢

강아지에게 '앉아'를 가르칠 때 우리는 강아지 엉덩이를 직접 눌러 앉히는 대신, 강아지가 우연히 앉았을 때 간식을 줍니다. 처음에 강아지는 왜 간식을 받았는지 모릅니다. 하지만 "앉아" 소리 뒤에 앉으면 간식이 나온다는 것을 여러 번 겪으며 점점 그 행동을 자주 하게 됩니다.

여기에 강화학습(reinforcement learning, RL)의 모든 요소가 있습니다.

- **에이전트(agent)**: 배우는 주체(강아지)
- **환경(environment)**: 에이전트를 둘러싼 세계(주인, 방)
- **상태(state)**: 지금 상황("앉아"라는 말을 들었다)
- **행동(action)**: 에이전트가 고르는 것(앉기, 뛰기, 짖기)
- **보상(reward)**: 행동의 결과로 받는 신호(간식)

지도학습과의 결정적인 차이는 **정답 행동을 아무도 알려 주지 않는다**는 것입니다. 보상만 줄 뿐이죠. 게다가 보상은 종종 **늦게** 옵니다. 바둑에서는 수백 수를 둔 뒤에야 이겼는지 졌는지 알 수 있고, 그중 어떤 수가 승리에 기여했는지는 아무도 말해 주지 않습니다. 이 **신용 할당(credit assignment)** 문제와, 아는 좋은 행동을 할지 새로운 행동을 시도할지 고르는 **탐험-활용(exploration-exploitation) 딜레마**가 강화학습의 두 가지 핵심 난제입니다.

강화학습은 바둑의 AlphaGo, 로봇 제어, 데이터센터 냉각 최적화 같은 성과를 냈고, 지금은 무엇보다 LLM을 다듬는 도구로 중요합니다. ChatGPT를 만든 RLHF(38장), o1·DeepSeek-R1 같은 추론 모델의 RLVR(41장)이 모두 이 장의 정책경사 위에 서 있습니다.

## 12.2 역사: 동물 심리학, 최적 제어, 그리고 바둑 🟡

강화학습은 두 뿌리에서 자랐습니다. 하나는 **동물 학습 심리학**입니다. 손다이크는 1911년 만족스러운 결과가 따르는 행동은 강화된다는 '효과의 법칙'을 제시했고, 이것이 '강화(reinforcement)'라는 이름의 기원입니다. 다른 하나는 **최적 제어**입니다. 벨먼은 1950년대에 동적 계획법과 오늘날 벨먼 방정식이라 부르는 재귀식을 정립했습니다[Bellman 1957]. 두 흐름은 1980년대 서튼과 바르토에 의해 하나의 분야로 합쳐졌고, 두 사람은 이 공로로 2024년도 ACM 튜링상을 받았습니다(2025년 3월 발표).

| 연도 | 사건 |
|---|---|
| 1957 | 벨먼, 동적 계획법과 마르코프 결정 과정 [Bellman 1957] |
| 1959 | 새뮤얼의 체커 프로그램 — 자기 대국으로 평가 함수를 학습한 초기 사례 [Samuel 1959] |
| 1983 | 바르토·서튼·앤더슨, 막대 균형(cart-pole) 문제와 행위자-비평자 구조 [Barto 1983] |
| 1988 | 서튼, 시간차(TD) 학습 [Sutton 1988] |
| 1989–92 | 왓킨스, Q-learning [Watkins 1992] |
| 1992 | 윌리엄스, REINFORCE 정책경사 [Williams 1992] |
| 1995 | 테사우로의 TD-Gammon — 신경망 + TD로 백개먼 최상위 수준 [Tesauro 1995] |
| 2000 | 정책경사 정리와 함수 근사 [Sutton 2000] |
| 2015 | DQN — 픽셀만 보고 아타리 게임 다수에서 인간 수준 [Mnih 2015] |
| 2016 | AlphaGo, 이세돌 9단에게 4:1 승리 [Silver 2016] |
| 2017 | PPO — 현재까지 가장 널리 쓰이는 정책경사 알고리즘 [Schulman 2017] |
| 2022 | InstructGPT — RLHF로 LLM을 사용자 의도에 맞춤 [Ouyang 2022] |
| 2024–25 | GRPO와 검증 가능 보상 강화학습으로 추론 모델 학습 [Shao 2024; DeepSeek-AI 2025] |

한국 독자에게 2016년 3월 서울의 AlphaGo 대국은 특별합니다. 그 대국은 바둑계뿐 아니라 한국 사회 전체가 AI를 보는 시각을 바꾼 사건으로 자주 회고됩니다. AlphaGo는 사람 기보로 지도학습한 정책망을 자기 대국 강화학습으로 다듬고, 몬테카를로 트리 탐색과 결합한 시스템이었습니다.

## 12.3 마르코프 결정 과정 🟡

![그림 12-1. 에이전트와 환경의 상호작용 루프. 에이전트는 정책에 따라 행동하고, 환경은 다음 상태와 보상을 돌려준다.](figures/01-agent-env-loop.svg)

강화학습 문제를 수학적으로 정의하는 틀이 **마르코프 결정 과정(MDP)**이며, 다섯 요소 $(\mathcal{S},\mathcal{A},P,R,\gamma)$로 이루어집니다.

- 상태 집합 $\mathcal{S}$, 행동 집합 $\mathcal{A}$
- 전이 확률 $P(s'\mid s,a)$: 상태 $s$에서 행동 $a$를 하면 $s'$로 갈 확률
- 보상 함수 $R(s,a)$
- 할인율 $\gamma\in[0,1)$: 미래 보상을 얼마나 깎아서 볼지

**마르코프 성질**이란 다음 상태가 현재 상태와 행동에만 의존하고 과거 이력에는 의존하지 않는다는 가정입니다. 상태가 필요한 정보를 모두 담고 있어야 한다는 뜻이죠. 카드 게임처럼 일부만 관측되면 부분 관측 MDP(POMDP)가 되고, 이때는 관측 이력을 상태처럼 쓰는 순환 신경망 등이 필요합니다. LLM에서는 '지금까지 생성한 토큰 전체'가 상태이므로 마르코프 성질이 자연스럽게 성립합니다.

에이전트의 목표는 **할인 누적 보상(return)**의 기댓값을 최대화하는 정책 $\pi(a\mid s)$를 찾는 것입니다.

$$G_t = r_{t+1}+\gamma r_{t+2}+\gamma^2 r_{t+3}+\cdots=\sum_{k=0}^{\infty}\gamma^k r_{t+k+1}$$

$\gamma$는 "내일의 간식 하나는 오늘의 간식 $\gamma$개만큼 가치 있다"는 뜻입니다. 수학적으로는 무한합이 수렴하게 해 주고, 실용적으로는 '유효 시야'를 약 $1/(1-\gamma)$ 단계로 정합니다($\gamma=0.99$면 약 100단계).

### 가치 함수와 벨먼 방정식

정책 $\pi$를 따를 때 상태 $s$의 가치, 상태 $s$에서 행동 $a$를 한 뒤의 가치를 각각

$$V^\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s],\qquad Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid s_t=s,a_t=a]$$

로 정의합니다. 이 가치들은 "지금 보상 + 할인된 다음 상태의 가치"라는 재귀 관계, 즉 **벨먼 방정식**을 만족합니다. 특히 최적 행동 가치 $Q^*$는

$$Q^*(s,a)=\sum_{s'}P(s'\mid s,a)\Big[R(s,a)+\gamma\max_{a'}Q^*(s',a')\Big]$$

를 만족하고, $Q^*$를 알면 최적 정책은 각 상태에서 $\arg\max_a Q^*(s,a)$를 고르는 것입니다. 강화학습 알고리즘의 대부분은 이 방정식을 푸는 다양한 방법입니다.

## 12.4 모델을 알 때: 동적 계획법 🟡

환경의 $P$와 $R$을 정확히 안다면 벨먼 방정식을 반복 대입으로 풀 수 있습니다. **가치 반복(value iteration)**은

$$V_{k+1}(s)\leftarrow\max_a\sum_{s'}P(s'\mid s,a)\big[R(s,a)+\gamma V_k(s')\big]$$

를 모든 상태에 대해 수렴할 때까지 반복합니다. 이 갱신은 $\gamma$-축약 사상이라 항상 유일한 해 $V^*$로 수렴합니다. **정책 반복(policy iteration)**은 현재 정책의 가치를 평가하고, 그 가치에 대해 탐욕적으로 정책을 개선하는 두 단계를 번갈아 합니다.

하지만 현실에서는 (1) 환경 모델을 모르고, (2) 상태가 너무 많습니다. 바둑의 상태 수는 $10^{170}$ 정도로 추정되고, LLM의 상태(토큰 시퀀스) 공간은 그보다 훨씬 큽니다. 그래서 **경험에서 배우는** 방법과 **함수 근사**가 필요합니다.

## 12.5 모델을 모를 때: TD 학습과 Q-learning 🟡

### 몬테카를로 vs 시간차

모델 없이 가치를 추정하는 가장 단순한 방법은 에피소드를 끝까지 해 보고 실제로 받은 $G_t$의 평균을 내는 **몬테카를로(MC)** 방법입니다. 편향이 없지만 에피소드가 끝나야 배울 수 있고 분산이 큽니다.

**시간차(TD) 학습**[Sutton 1988]은 한 걸음만 가 보고, 나머지는 현재의 가치 추정으로 대신합니다.

$$V(s_t)\leftarrow V(s_t)+\alpha\big[\underbrace{r_{t+1}+\gamma V(s_{t+1})}_{\text{TD 목표}}-V(s_t)\big]$$

괄호 안을 **TD 오차** $\delta_t$라고 합니다. 추정으로 추정을 고치는 이 방식을 **부트스트래핑**이라 하며, 분산은 작지만 추정이 틀린 만큼 편향이 생깁니다. 흥미롭게도 도파민 뉴런의 발화가 TD 오차와 비슷한 '보상 예측 오차' 신호를 보인다는 신경과학 연구가 있어[Schultz 1997], TD 학습은 뇌과학과 AI가 만나는 대표적인 지점이 되었습니다.

### Q-learning

**Q-learning**[Watkins 1992]은 TD 아이디어를 행동 가치에 적용합니다.

$$Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big]$$

핵심은 목표에 $\max$가 있다는 점입니다. 에이전트가 실제로는 탐험을 위해 무작위 행동을 하더라도, 갱신은 "다음 상태부터 최선을 다한다면"의 가치를 향합니다. 이처럼 행동하는 정책(탐험적)과 배우는 정책(탐욕적)이 다른 것을 **오프폴리시(off-policy)** 학습이라 합니다. 모든 상태-행동 쌍을 충분히 자주 방문하고 학습률을 적절히 줄이면 $Q^*$로 수렴함이 증명되어 있습니다.

탐험에는 보통 **ε-탐욕(ε-greedy)** 전략을 씁니다. 확률 $\varepsilon$으로 무작위 행동, 나머지는 현재 $Q$가 가장 큰 행동을 고르고, $\varepsilon$을 학습이 진행될수록 줄입니다.

**DQN**[Mnih 2015]은 $Q$ 표를 합성곱 신경망으로 바꿔 아타리 화면 픽셀을 입력으로 받았습니다. 신경망과 부트스트래핑, 오프폴리시가 만나면 학습이 불안정해지는데('치명적 삼총사'), DQN은 과거 경험을 저장해 무작위로 다시 쓰는 **경험 재생(experience replay)**과 목표 계산용 신경망을 천천히 갱신하는 **목표 네트워크(target network)**로 이를 안정시켰습니다.

## 12.6 정책경사: 정책을 직접 최적화한다 🟡

가치 기반 방법은 $Q$를 배운 뒤 간접적으로 정책을 얻습니다. 행동이 연속적이거나(로봇 관절 각도) 너무 많으면(LLM의 어휘 수만 개 × 시퀀스) $\arg\max$가 어렵습니다. **정책경사(policy gradient)** 방법은 정책 $\pi_\theta(a\mid s)$를 신경망으로 직접 두고, 기대 보상 $J(\theta)=\mathbb{E}_{\pi_\theta}[G_0]$를 경사 상승으로 키웁니다.

문제는 보상이 환경을 거쳐 나오므로 미분할 수 없다는 것입니다. **로그 미분 트릭** $\nabla_\theta\pi=\pi\nabla_\theta\log\pi$를 쓰면 기울기를 기댓값 형태로 바꿀 수 있습니다.

$$\nabla_\theta J(\theta)=\mathbb{E}_{\pi_\theta}\Big[\sum_t \nabla_\theta\log\pi_\theta(a_t\mid s_t)\,G_t\Big]$$

이것이 **REINFORCE**[Williams 1992]입니다. 직관적으로 읽으면 "좋은 결과($G_t$가 큼)로 이어진 행동의 확률은 높이고, 나쁜 결과로 이어진 행동의 확률은 낮춘다"입니다. 지도학습의 교차 엔트로피 손실 $-\log\pi(a^*\mid s)$에서 정답 $a^*$ 대신 **자기가 한 행동**을 넣고, 그 손실을 **보상으로 가중**한 것과 같습니다.

### 분산 줄이기: 기준선과 행위자-비평자

REINFORCE의 기울기 추정은 분산이 매우 큽니다. 모든 보상이 양수면 모든 행동의 확률을 올리려 하기 때문입니다. $G_t$에서 상태에만 의존하는 **기준선(baseline)** $b(s_t)$를 빼도 기울기의 기댓값은 변하지 않으면서 분산은 크게 줄어듭니다. 가장 좋은 기준선은 대략 $V(s_t)$이고, 이때 $A_t=G_t-V(s_t)$를 **이점(advantage)**이라 부릅니다. "평균보다 얼마나 더 좋았는가"입니다.

$V$를 별도 신경망(**비평자, critic**)으로 학습하고 정책(**행위자, actor**)은 이점으로 갱신하는 구조가 **행위자-비평자(actor-critic)**입니다. 여기에 "한 번의 갱신으로 정책이 너무 많이 바뀌지 않도록" 확률 비율을 잘라 내는(clip) 안전장치를 더한 것이 **PPO**[Schulman 2017]이고, 38장 RLHF의 표준 알고리즘입니다. 41장의 **GRPO**[Shao 2024]는 비평자 신경망 대신 같은 질문에 대해 생성한 여러 답변의 평균 보상을 기준선으로 써서 LLM 규모의 메모리 부담을 줄였습니다. 모두 이 절의 "보상 − 기준선"이라는 한 줄에서 나온 변형입니다.

| 계열 | 배우는 것 | 대표 | 장점 | 단점 |
|---|---|---|---|---|
| 동적 계획법 | $V^*$, $Q^*$ (모델 필요) | 가치·정책 반복 | 정확 | 모델·작은 상태공간 필요 |
| 가치 기반 | $Q(s,a)$ | Q-learning, DQN | 표본 효율(재생) | 이산 행동, 불안정 |
| 정책 기반 | $\pi_\theta(a\mid s)$ | REINFORCE | 단순, 연속/거대 행동 | 고분산 |
| 행위자-비평자 | $\pi_\theta$ + $V$ | A2C, PPO, SAC | 균형 | 하이퍼파라미터 많음 |
| 모델 기반 | $P$, $R$ 모델 + 계획 | AlphaZero, MuZero, Dreamer | 표본 효율 | 모델 오차 누적 |

## 12.7 실습: 얼음 호수와 막대 세우기 💻

`code/rl_basics.py`는 Gymnasium[Towers 2024]의 내장 환경 두 개를 씁니다. 전체 실행은 CPU에서 약 1~2분입니다.

1. **FrozenLake 4×4(미끄러움)**: 시작(S)에서 목표(G)까지 얼음 위를 걸어가되 구멍(H)에 빠지면 실패. 얼음이 미끄러워 원하는 방향으로 갈 확률은 1/3뿐, 양옆으로 미끄러질 확률이 각 1/3. 목표에 닿으면 보상 1, 나머지는 0. 환경의 전이 확률표를 알 수 있으므로 **가치 반복**(모델 사용)과 **Q-learning**(모델 미사용)을 비교할 수 있습니다.
2. **CartPole-v1**: 카트를 좌우로 밀어 위에 세운 막대가 쓰러지지 않게 하는 1983년 바르토 등의 고전 문제. 매 스텝 보상 1, 최대 500스텝. 4차원 연속 상태를 받아 **REINFORCE**로 작은 신경망 정책을 학습합니다.

Q-learning의 핵심은 단 두 줄입니다.

```python
target = r + gamma * Q[s2].max() * (not term)          # TD 목표
Q[s, a] += alpha * (target - Q[s, a])                  # Q-learning 갱신
```

REINFORCE의 핵심도 짧습니다.

```python
ret = (ret - ret.mean()) / (ret.std() + 1e-8)  # 기준선(평균) 빼기 + 정규화 → 분산 감소
loss = -(torch.stack(logps) * ret).sum()       # 정책경사: -Σ log π(a|s)·Â
```

실제 실행 결과입니다.

```text
[1] FrozenLake 4x4 (미끄러움) — 가치 반복 437 회에 수렴, 시작 상태 가치 V(s0) = 0.542
  Q-learning 에피소드  1000: 최근 1000회 성공률(탐험 포함) 0.019, ε=0.741, 탐욕 정책 평가 0.406
  Q-learning 에피소드  5000: 최근 1000회 성공률(탐험 포함) 0.180, ε=0.223, 탐욕 정책 평가 0.744
  Q-learning 에피소드 10000: 최근 1000회 성공률(탐험 포함) 0.493, ε=0.050, 탐욕 정책 평가 0.743
  Q-learning 에피소드 20000: 최근 1000회 성공률(탐험 포함) 0.505, ε=0.050, 탐욕 정책 평가 0.743
  가치 반복 최적 정책 평가 성공률 0.744 | 무작위 정책 0.000
  가치 반복 정책:
    ← ↑ ↑ ↑
    ← H ← H
    ↑ ↓ ← H
    H → ↓ G
  Q-learning 정책:
    ← ↑ ↑ ↑
    ← H → H
    ↑ ↓ ← H
    H → ↓ G
  두 정책이 일치하는 상태 수(구멍·목표 제외): 10/11

[2] CartPole-v1 — 무작위 정책 평균 길이 26.0 (최대 500)
  에피소드  100  최근 100회 평균 길이   32.6  (  0.5s)
  에피소드  200  최근 100회 평균 길이   80.2  (  1.8s)
  에피소드  300  최근 100회 평균 길이  232.1  (  6.9s)
  에피소드  400  최근 100회 평균 길이  130.6  ( 10.2s)
  에피소드  500  최근 100회 평균 길이  251.1  ( 17.1s)
  에피소드  600  최근 100회 평균 길이  428.5  ( 28.0s)
  에피소드  700  최근 100회 평균 길이  499.7  ( 41.3s)
  에피소드  800  최근 100회 평균 길이  473.2  ( 55.5s)
  학습 후 탐욕 정책 20회 평가: 평균 500.0, 최소 500, 최대 500
```

![그림 12-2. 실습에서 가치 반복으로 구한 FrozenLake 최적 정책. 미끄러짐을 고려하면 '목표 쪽으로 가는' 것보다 '구멍 쪽으로 미끄러지지 않는' 방향이 최선이다.](figures/02-frozenlake-policy.svg)

결과 읽기:

- **최적 정책의 의외성.** 가치 반복 정책의 시작 칸은 '←'입니다. 목표는 오른쪽 아래인데 왜 왼쪽일까요? 왼쪽은 벽이라 왼쪽으로 가려 하면 제자리에 있거나 위(역시 벽, 제자리)·아래로 미끄러집니다. 즉 **위험 없이 천천히 아래로 내려가는** 방법입니다. 구멍 옆 칸들도 구멍에 빠질 확률이 가장 작은 방향을 가리킵니다. 두 구멍 사이에 낀 둘째 줄 셋째 칸만은 어느 방향이든 위험이 있어, 구멍 확률이 1/3인 ←나 → 중 하나를 고릅니다. 사람이 직관으로 짠 "목표 쪽으로 가기" 정책은 이 환경에서 훨씬 자주 빠집니다. 보상만 주고 행동은 스스로 찾게 하는 강화학습의 힘이 여기서 드러납니다.
- **할인과 성공률.** 시작 상태 가치 0.542는 $\gamma=0.99$로 할인된 값이라, 할인 없는 성공률 0.744보다 작습니다. 조심스러운 정책은 목표에 닿기까지 수십 걸음이 걸리기 때문입니다.
- **Q-learning은 모델 없이 같은 답에 도달했습니다.** 5,000 에피소드 만에 탐욕 정책의 성공률이 가치 반복의 최적 정책과 같은 0.744가 되었고, 11개 칸 중 10개에서 같은 행동을 골랐습니다. 다른 1칸이 바로 그 둘째 줄 셋째 칸으로, ←와 →가 대칭이라 가치가 거의 같은 곳입니다. 반면 **학습 중** 성공률(0.505)은 탐욕 정책 평가(0.743)보다 낮습니다. $\varepsilon=0.05$의 탐험 행동이 가끔 구멍으로 이끌기 때문인데, 이것이 탐험의 비용입니다. 상태마다 행동을 무작위로 하나씩 고정한 정책은 이번 2,000회 평가에서 한 번도 성공하지 못했습니다(0.000).
- **CartPole REINFORCE.** 무작위 정책은 평균 26스텝 만에 막대를 쓰러뜨립니다. REINFORCE는 600~700 에피소드 무렵 거의 매번 최대 500스텝을 버텼고, 학습 후 탐욕 정책은 20번 모두 500스텝을 채웠습니다. 주목할 것은 **400 에피소드 구간의 후퇴**(232.1 → 130.6)입니다. 정책경사의 고분산 때문에 한 번의 나쁜 갱신이 정책을 크게 망칠 수 있다는 것을 보여 줍니다. PPO의 클리핑이 바로 이 문제를 막기 위해 만들어졌습니다. 시드를 바꾸면 수렴 속도가 꽤 달라지는 것도 확인해 보세요. 강화학습 결과는 여러 시드로 보고하는 것이 원칙입니다[Henderson 2018].

> 💡 **해 볼 것** — (1) FrozenLake에서 `gamma=0.9`로 낮춰 보세요. 정책이 덜 조심스러워지고(빨리 가는 것이 더 중요해짐) 성공률이 떨어집니다. (2) REINFORCE에서 기준선 정규화 줄을 지우고 학습해 보세요. 학습이 눈에 띄게 느리고 불안정해집니다.

## 12.8 연구자 노트: 강화학습과 LLM 🔴

**LLM은 왜 강화학습이 필요한가.** 사전학습과 지도 미세조정은 "사람이 쓴 텍스트를 따라 하기"입니다. 하지만 "좋은 답변"은 정답 하나로 정의하기 어렵고, 비교·평가는 쉽습니다. 그래서 사람의 선호 비교로 보상 모델을 학습하고, 그 보상을 최대화하도록 LLM을 PPO로 다듬는 RLHF가 등장했습니다[Christiano 2017; Ouyang 2022]. LLM을 MDP로 보면 상태는 지금까지의 토큰열, 행동은 다음 토큰, 보상은 답변이 끝났을 때 한 번 주어지는, 극단적으로 지연된 보상 문제입니다.

**검증 가능한 보상.** 수학 문제의 정답 여부, 코드의 테스트 통과 여부처럼 자동으로 확인 가능한 보상을 쓰는 RLVR은 보상 모델의 오류 문제를 피합니다. DeepSeek-R1은 GRPO와 규칙 기반 보상만으로 긴 사고 사슬과 자기 검증 같은 행동이 학습 중 나타났다고 보고했습니다[DeepSeek-AI 2025]. 이 장의 REINFORCE 수식이 LLM에서는 "정답에 이른 추론 경로의 토큰 확률을 높인다"는 형태로 그대로 쓰이는 셈입니다(41장).

**표본 효율과 시뮬레이터.** 강화학습은 데이터를 매우 많이 먹습니다. 실습의 CartPole조차 수백 에피소드가 필요했습니다. 로봇처럼 실제 시행이 비싼 분야에서는 시뮬레이터에서 학습해 현실로 옮기는 sim-to-real, 환경 모델을 학습해 그 안에서 상상으로 계획하는 월드 모델(57장)이 활발히 연구됩니다.

> 🛡 **안전·보안 박스 — 보상 해킹: 원하는 것을 주지 말고, 측정하는 것을 주면 생기는 일**
>
> - **명세 게이밍(specification gaming)**: 에이전트는 보상 함수를 최대화할 뿐 설계자의 '의도'를 알지 못합니다. 보트 경주 게임에서 결승선 대신 점수 아이템이 다시 생기는 자리를 맴돌며 불을 내고 충돌하면서도 점수를 올린 사례가 유명합니다[Clark 2016]. 이런 사례는 수십 가지가 모여 있습니다[Krakovna 2020].
> - **LLM에서의 보상 해킹**: 보상 모델의 허점을 노려 길기만 하거나 아첨하는 답변, 단위 테스트를 고치거나 특정 경우만 처리하는 코드가 학습될 수 있습니다. 방어 측면에서는 KL 페널티로 원래 모델에서 너무 멀어지지 않게 하고(38장), 보상 모델을 여러 개 쓰거나 주기적으로 갱신하며, 학습 중 샘플을 사람이 감사합니다. 이 주제는 59장 정렬 문제에서 깊이 다룹니다.
> - **안전한 탐험**: 현실 세계에서 학습하는 에이전트의 무작위 탐험은 위험할 수 있습니다[Amodei 2016]. 행동 제약, 시뮬레이터 우선 학습, 사람의 승인 절차를 함께 설계하세요(73장).

## 정리

- 강화학습은 보상만으로 순차적 의사결정을 배운다. 핵심 난제는 지연된 보상의 신용 할당과 탐험-활용 딜레마다.
- MDP $(\mathcal{S},\mathcal{A},P,R,\gamma)$에서 목표는 할인 누적 보상의 기댓값 최대화. 가치 함수는 벨먼 방정식을 만족한다.
- 모델을 알면 가치 반복·정책 반복, 모르면 TD 학습과 Q-learning(오프폴리시, $\max$ 목표). DQN은 신경망 + 경험 재생 + 목표 네트워크.
- 정책경사(REINFORCE)는 $\nabla\log\pi\cdot G$로 정책을 직접 최적화한다. 기준선·이점으로 분산을 줄이고, PPO·GRPO가 LLM 학습의 표준이 되었다.
- 보상은 의도의 불완전한 대리물이다. 보상 해킹을 항상 경계하라.

## 확인 문제

1. (🟢) 강아지 훈련 비유에서 '신용 할당 문제'에 해당하는 상황을 하나 만들어 보라.
2. (🟡) $\gamma=0.9$일 때 매 스텝 보상 1을 영원히 받는 경우의 할인 누적 보상은 얼마인가?
3. (🟡) FrozenLake 최적 정책의 시작 칸 행동 '←'가 왜 안전한지, 미끄러짐 확률을 이용해 세 가지 결과를 모두 나열해 설명하라.
4. (🟡) Q-learning과 SARSA($r+\gamma Q(s',a')$, $a'$는 실제로 할 행동)의 차이를 설명하고, 절벽 옆을 걷는 환경에서 두 알고리즘이 배우는 경로가 어떻게 다를지 예측하라.
5. (🟡) 기준선 $b(s)$를 빼도 정책경사의 기댓값이 변하지 않음을 $\mathbb{E}_{a\sim\pi}[\nabla_\theta\log\pi_\theta(a\mid s)]=0$을 이용해 보여라.
6. (🔴) 가치 반복의 벨먼 최적 연산자가 최대 노름에서 $\gamma$-축약임을 증명하라.
7. (🔴) 실습 REINFORCE를 5개 시드로 돌려 학습 곡선의 평균과 표준편차를 그리고, 단일 시드 결과만 보고하는 것의 위험을 논하라.

## 참고문헌

- [Bellman 1957] Bellman, R. *Dynamic Programming.* Princeton University Press.
- [Samuel 1959] Samuel, A. L. *Some Studies in Machine Learning Using the Game of Checkers.* IBM Journal of Research and Development, 3(3).
- [Barto 1983] Barto, A. G., Sutton, R. S., Anderson, C. W. *Neuronlike Adaptive Elements That Can Solve Difficult Learning Control Problems.* IEEE Transactions on Systems, Man, and Cybernetics, 13(5).
- [Sutton 1988] Sutton, R. S. *Learning to Predict by the Methods of Temporal Differences.* Machine Learning, 3(1).
- [Watkins 1992] Watkins, C. J. C. H., Dayan, P. *Q-learning.* Machine Learning, 8(3–4).
- [Williams 1992] Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.* Machine Learning, 8(3–4).
- [Tesauro 1995] Tesauro, G. *Temporal Difference Learning and TD-Gammon.* Communications of the ACM, 38(3).
- [Schultz 1997] Schultz, W., Dayan, P., Montague, P. R. *A Neural Substrate of Prediction and Reward.* Science, 275(5306).
- [Sutton 2000] Sutton, R. S., McAllester, D., Singh, S., Mansour, Y. *Policy Gradient Methods for Reinforcement Learning with Function Approximation.* NeurIPS.
- [Mnih 2015] Mnih, V. et al. *Human-Level Control through Deep Reinforcement Learning.* Nature, 518.
- [Silver 2016] Silver, D. et al. *Mastering the Game of Go with Deep Neural Networks and Tree Search.* Nature, 529.
- [Amodei 2016] Amodei, D. et al. *Concrete Problems in AI Safety.* arXiv:1606.06565.
- [Clark 2016] Clark, J., Amodei, D. *Faulty Reward Functions in the Wild.* OpenAI Blog.
- [Christiano 2017] Christiano, P. et al. *Deep Reinforcement Learning from Human Preferences.* NeurIPS.
- [Schulman 2017] Schulman, J. et al. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
- [Henderson 2018] Henderson, P. et al. *Deep Reinforcement Learning That Matters.* AAAI.
- [Sutton 2018] Sutton, R. S., Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- [Krakovna 2020] Krakovna, V. et al. *Specification Gaming: the Flip Side of AI Ingenuity.* DeepMind Blog.
- [Ouyang 2022] Ouyang, L. et al. *Training Language Models to Follow Instructions with Human Feedback.* NeurIPS.
- [Shao 2024] Shao, Z. et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300.
- [Towers 2024] Towers, M. et al. *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* arXiv:2407.17032.
- [DeepSeek-AI 2025] DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* arXiv:2501.12948.
