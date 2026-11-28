# 5장. 최적화 알고리즘 {#ch5}

> **한 줄 요약** — 경사하강법의 '한 걸음'을 더 똑똑하게 내딛는 방법들. 관성으로 방향을 평균하고(모멘텀), 좌표마다 보폭을 조절하고(Adam), 행렬의 기하를 존중하는(Muon) 세 아이디어가 SGD에서 AdamW, Lion, Muon, Schedule-Free까지의 계보를 만든다.
>
> 난이도: 🟢 5.1–5.2 · 🟡 5.3–5.7 · 🔴 5.8–5.9

## 5.1 썰매와 등산화: 더 똑똑한 걸음 🟢

4장의 등산객은 매 걸음 발밑의 경사만 보고 움직였습니다. 그래서 좁고 길쭉한 계곡에서는 양쪽 벽 사이를 지그재그로 오가느라 정작 계곡 아래쪽으로는 잘 나아가지 못했습니다. 어떻게 하면 더 빨리 내려갈 수 있을까요?

**아이디어 1 — 썰매를 탄다(관성).** 썰매는 한번 미끄러지기 시작하면 이전 속도를 유지합니다. 좌우로 흔들리는 힘은 서로 상쇄되고, 계곡 아래쪽으로 꾸준히 미는 힘은 쌓여서 점점 빨라집니다. 이것이 **모멘텀(momentum)**입니다.

**아이디어 2 — 지형에 맞는 등산화를 신는다(적응형 보폭).** 가파른 비탈에서는 보폭을 줄이고, 완만한 평지에서는 성큼성큼 걷습니다. 방향마다 다른 보폭을 쓰는 것, 이것이 **Adam** 계열의 핵심입니다.

**아이디어 3 — 지도의 모양을 이해한다(기하).** 신경망의 파라미터는 그냥 숫자 더미가 아니라 '행렬'이라는 구조를 가집니다. 행렬이 공간을 어떻게 늘이는지(2장)를 고려해 걸음을 정하자는 것이 최신 **Muon**의 아이디어입니다.

이 장의 모든 옵티마이저는 이 세 아이디어의 조합입니다.

![그림 5-1. 옵티마이저 계보. 관성, 적응형 보폭, 기하라는 세 갈래 아이디어가 섞이며 발전해 왔다.](figures/02-optimizer-family.svg)

## 5.2 실습: 바나나 계곡 레이스 💻

비교를 위해 최적화 연구의 단골 시험장인 **로젠브록 함수**를 씁니다. $f(x,y) = (1-x)^2 + 100(y-x^2)^2$는 바나나 모양으로 휘어진 좁은 계곡을 가지며, 최솟값은 $(1,1)$입니다. 계곡에 들어가기는 쉽지만, 계곡 바닥을 따라 최솟값까지 가기는 아주 어렵습니다. `code/optimizer_race.py`는 모든 옵티마이저를 PyTorch 내장 기능 없이 직접 구현해 경주시킵니다.

![그림 5-2. 로젠브록 계곡에서의 실제 궤적(500스텝). 회색 SGD는 계곡에 들어선 뒤 거의 멈춘다.](figures/01-optimizer-race.svg)

```text
[1] 로젠브록 (출발 (-1.5, 2.0), 최솟값 (1,1)), 500스텝
  SGD       끝점 (-1.113,  1.246)  손실 4.4704
  Momentum  끝점 ( 0.933,  0.871)  손실 0.0044
  Adam      끝점 ( 0.665,  0.442)  손실 0.1122
  Lion      끝점 ( 1.120,  1.240)  손실 0.0351
```

SGD는 학습률을 더 키우면 가파른 벽 방향으로 발산하기 때문에 0.001에 묶여 있고, 그 결과 완만한 계곡 바닥에서 거의 움직이지 못합니다. 4장 그림 4-1의 딜레마 그대로입니다. 같은 학습률에 관성만 더한 모멘텀은 최솟값 바로 근처까지 갔습니다. 이 2차원 장난감에서는 모멘텀이 Adam보다 잘했는데, "어느 옵티마이저가 최고"라는 질문에는 문제마다 답이 다르다는 점을 보여 줍니다. 그래서 실제 비교는 신경망으로 해야 합니다(5.7절).

## 5.3 모멘텀: 관성의 힘 🟡

모멘텀은 기울기를 바로 쓰지 않고, 지난 기울기들의 **지수 이동 평균**인 속도 $v$를 유지합니다.

$$v_t = \mu\,v_{t-1} + g_t,\qquad \theta_t = \theta_{t-1} - \eta\,v_t$$

$\mu$(보통 0.9)는 이전 속도를 얼마나 기억할지입니다. 같은 방향의 기울기가 계속 오면 속도는 최대 $1/(1-\mu) = 10$배까지 쌓이고, 방향이 계속 바뀌는 성분은 상쇄됩니다. 1964년 폴랴크(Polyak)의 '무거운 공(heavy ball)' 방법[Polyak 1964]이 원형이며, 미리 한 걸음 가 본 곳의 기울기를 쓰는 **네스테로프 가속**[Nesterov 1983]은 이론적으로 더 빠른 수렴을 보장합니다. 딥러닝에서 모멘텀의 중요성을 체계적으로 보인 것은 Sutskever 등[Sutskever 2013]입니다.

## 5.4 AdaGrad·RMSProp·Adam: 좌표마다 다른 보폭 🟡

1장 실습에서 $w$는 빨리, $b$는 느리게 수렴했던 것을 기억하나요? 파라미터마다 느끼는 기울기의 크기가 다르기 때문이었습니다. 해결책은 **각 파라미터의 기울기 크기로 나눠 주는 것**입니다.

- **AdaGrad**[Duchi 2011]: 지금까지 기울기 제곱을 모두 더해 그 제곱근으로 나눕니다. 드물게 등장하는 특징(희귀 단어 등)이 큰 보폭을 얻는 장점이 있지만, 합이 계속 커져 학습이 결국 멈춥니다.
- **RMSProp**(Hinton의 강의 노트, 2012): 합 대신 지수 이동 평균을 써서 이 문제를 고쳤습니다.
- **Adam**[Kingma 2015]: 모멘텀(1차 모멘트 $m$)과 RMSProp(2차 모멘트 $v$)을 합쳤습니다.

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$$
$$\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},\quad \theta_t = \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

$\hat m, \hat v$의 분모는 **편향 보정**으로, $m, v$를 0에서 시작했기 때문에 초기에 값이 작게 추정되는 것을 바로잡습니다. 기본값은 $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$이며, LLM 학습에서는 $\beta_2=0.95$처럼 낮춰 최근 기울기에 더 민감하게 하는 경우가 많습니다.

Adam 업데이트의 직관은 "**신호 대 잡음비**"입니다. $\hat m/\sqrt{\hat v}$는 평균 기울기를 기울기의 크기(제곱평균의 제곱근)로 나눈 것이라, 꾸준히 같은 방향을 가리키는 좌표는 1에 가까운 크기로, 잡음뿐인 좌표는 작게 움직입니다. 기울기의 절대 크기와 무관하게 각 좌표가 대략 $\eta$ 정도씩 움직이므로 학습률 설정이 훨씬 덜 까다롭습니다. 이것이 Adam이 10년 넘게 딥러닝의 기본값이 된 이유입니다.

비용도 기억해 두세요. Adam은 파라미터마다 $m$과 $v$ 두 개의 상태를 저장합니다. 70억 파라미터 모델이면 FP32 상태만 56GB입니다. 거대 모델 학습에서 옵티마이저 상태가 메모리의 큰 몫을 차지하는 이유이고, ZeRO(31장)와 8비트 옵티마이저가 등장한 배경입니다.

## 5.5 AdamW: 가중치 감쇠를 바로잡다 🟡

과적합을 막기 위해 손실에 $\frac{\lambda}{2}\|\theta\|^2$을 더하는 L2 정규화(6장)는 SGD에서는 "매 스텝 가중치를 조금씩 0 쪽으로 줄이는 것(가중치 감쇠)"과 같습니다. 그런데 Adam에서는 그렇지 않습니다. L2 항의 기울기 $\lambda\theta$도 $\sqrt{\hat v}$로 나뉘어 버려서, 기울기가 큰 파라미터는 감쇠가 약해지고 작은 파라미터는 강해지는 왜곡이 생깁니다.

Loshchilov와 Hutter[Loshchilov 2019]는 감쇠를 적응형 나눗셈 **밖으로 분리(decoupled)**하자고 제안했습니다.

$$\theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\right)$$

실습 코드에서는 단 한 줄입니다.

```python
p.mul_(1 - s.lr * s.wd)                  # 분리된 가중치 감쇠(AdamW)
p.sub_(s.lr * mh / (vh.sqrt() + s.eps))
```

이 작은 차이가 일반화 성능을 눈에 띄게 개선했고, **AdamW는 오늘날 트랜스포머 학습의 사실상 표준**입니다. GPT, Llama 계열의 공개 학습 설정 대부분이 AdamW($\beta_2 = 0.95$, $\lambda=0.1$ 전후)를 씁니다. 실무 요령 하나는, 편향과 정규화 층(LayerNorm 등)의 파라미터에는 가중치 감쇠를 적용하지 않는 것입니다.

## 5.6 학습률 스케줄: 언제 보폭을 줄일까 🟡

옵티마이저만큼 중요한 것이 **학습률을 시간에 따라 어떻게 바꾸는가**입니다.

- **워밍업(warmup)**: 처음 수백~수천 스텝은 학습률을 0에서 천천히 올립니다. 초기에는 Adam의 $v$ 추정이 불안정하고 모델이 엉망인 상태라 큰 걸음이 위험하기 때문입니다.
- **코사인 감쇠(cosine decay)**[Loshchilov 2017]: 워밍업 후 학습률을 코사인 곡선을 따라 최댓값의 10% 정도까지 천천히 줄입니다. 오랫동안 LLM의 기본이었습니다.
- **WSD(Warmup-Stable-Decay)**: 워밍업 → 긴 일정 구간 → 마지막 10~20%에서 빠르게 감쇠. 학습을 언제 끝낼지 미리 정하지 않아도 되고, 중간 체크포인트에서 감쇠만 따로 해 볼 수 있어 최근 많이 쓰입니다(34장).

왜 끝에 학습률을 줄이면 손실이 뚝 떨어질까요? 큰 학습률은 SGD 잡음 때문에 골짜기 바닥 주변을 '떠다니게' 만들고, 학습률을 줄이면 그 떠다니던 범위가 좁아져 바닥으로 가라앉기 때문입니다. 그런데 이 말은 거꾸로, "떠다니는 점들의 **평균**을 내면 학습률을 줄이지 않아도 바닥 근처를 얻을 수 있다"는 뜻이기도 합니다. 이 생각이 5.8절의 Schedule-Free로 이어집니다.

## 5.7 신경망 레이스와 Lion 🟡

**Lion**[Chen 2023]은 구글 연구진이 사람이 설계하는 대신 **프로그램 탐색**으로 찾아낸 옵티마이저입니다. 결과는 놀랍도록 단순합니다.

$$u_t = \text{sign}\big(\beta_1 m_{t-1} + (1-\beta_1)g_t\big),\quad \theta_t = \theta_{t-1} - \eta(u_t + \lambda\theta_{t-1}),\quad m_t = \beta_2 m_{t-1} + (1-\beta_2)g_t$$

업데이트가 **부호(sign)**뿐이라 모든 좌표가 정확히 $\pm\eta$만큼 움직입니다. 2차 모멘트를 저장하지 않으니 메모리가 Adam의 절반이고, 업데이트 크기가 크므로 학습률은 AdamW보다 3~10배 작게, 가중치 감쇠는 그만큼 크게 잡습니다.

이제 작은 MLP(입력 10, 은닉 128×2, 4클래스 합성 데이터, 배치 64, 600스텝)로 6개 옵티마이저를 비교한 실제 결과입니다. 학습률은 각 옵티마이저의 흔한 기본값 근처로 한 번씩만 골랐고 튜닝하지 않았습니다.

```text
[2] MLP 분류 (배치 64, 600스텝)  — 스텝 50/200/600의 훈련 손실, 최종 테스트 정확도
  SGD       loss@50 1.073  @200 0.636  @600 0.515  test acc 0.777
  Momentum  loss@50 0.602  @200 0.474  @600 0.354  test acc 0.785
  AdamW     loss@50 0.578  @200 0.452  @600 0.253  test acc 0.820
  Lion      loss@50 1.073  @200 0.591  @600 0.415  test acc 0.796
  Muon      loss@50 0.579  @200 0.337  @600 0.183  test acc 0.841
  SF-AdamW  loss@50 0.644  @200 0.481  @600 0.335  test acc 0.818
```

이 작은 실험에서는 Muon이 가장 빨리 손실을 낮췄고, AdamW와 Schedule-Free AdamW가 뒤를 이었습니다. 다만 **이 숫자를 일반화하면 안 됩니다.** 시드 하나, 학습률 하나, 아주 작은 모델입니다. 옵티마이저 비교 연구들은 공정한 튜닝을 하면 많은 '새 옵티마이저'의 이점이 줄어들거나 사라진다고 반복해서 경고해 왔습니다[Schmidt 2021; Dahl 2023]. 이 실습의 목적은 순위를 매기는 것이 아니라, 각 옵티마이저를 30줄 이내로 직접 구현해 보고 감을 잡는 것입니다. 시드와 학습률을 바꿔 가며 직접 레이스를 다시 해 보세요.

## 5.8 연구 최전선 ①: Muon — 기울기를 직교화하라 🔴

**문제의식.** Adam은 파라미터를 서로 무관한 숫자 더미로 보고 좌표별로 보폭을 정합니다. 하지만 선형층의 가중치 $W$는 행렬이고, 그 기울기 $G$도 행렬입니다. 트랜스포머의 기울기 행렬은 몇 개의 특이 방향이 압도적으로 큰, 사실상 저랭크인 경우가 많습니다. 그러면 업데이트가 소수의 방향에만 집중되고, 나머지 '희귀한' 방향은 거의 학습되지 않습니다.

**아이디어.** 기울기(모멘텀) 행렬 $G = U\Sigma V^\top$에서 특잇값 $\Sigma$를 모두 1로 바꾼 **직교 행렬** $O = UV^\top$로 업데이트합니다(2.7절). 방향은 유지하되, 모든 특이 방향을 같은 크기로 밀어 줍니다. 이는 "스펙트럼 노름 제약 아래 가장 가파른 하강"으로 해석할 수 있으며, Shampoo[Gupta 2018]에서 누적(preconditioner)을 뺀 형태로도 볼 수 있습니다[Bernstein 2024].

**뉴턴–슐츠 반복.** SVD는 GPU에서 느립니다. Keller Jordan 등은 행렬 곱만으로 $UV^\top$를 근사하는 5차 다항식 반복을 써서 이 문제를 풀었습니다[Jordan 2024]. 실습 코드의 핵심은 다음과 같습니다.

```python
def newton_schulz(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315        # 특잇값을 빠르게 1 근처로 보내는 계수
    X = G / (G.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X  # 특잇값 σ → aσ + bσ³ + cσ⁵
    return X
```

$X = U\Sigma V^\top$이면 $XX^\top X = U\Sigma^3V^\top$이므로, 이 반복은 특잇값 각각에 다항식 $p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$을 반복 적용합니다. 계수는 작은 특잇값을 빨리 키우도록 고른 것이라, 정확히 1이 아니라 대략 0.7~1.2 범위로 보내지만 실용상 충분합니다. 행렬 곱 몇 번이라 추가 비용은 전체 학습의 1% 안팎입니다.

**적용 범위.** Muon은 은닉층의 2차원 가중치 행렬에만 씁니다. 임베딩, 출력층(언임베딩), 편향, 정규화 파라미터는 AdamW로 학습하는 것이 표준 구성이며, 실습 코드도 그렇게 했습니다.

**확장성.** Muon은 2024년 말 소형 GPT 학습 속도 기록 경쟁(modded-nanoGPT speedrun)에서 주목받았고, Moonshot AI는 가중치 감쇠 추가와 층 모양에 따른 업데이트 크기 조정으로 대규모 LLM에서도 AdamW 대비 약 2배의 계산 효율을 보고했습니다[Liu 2025]. 이어 총 1조(1.04T) 파라미터, 활성 320억 파라미터의 MoE 모델 Kimi K2를 15.5조 토큰으로 사전학습하면서, 어텐션 로짓 폭주를 막기 위해 쿼리·키 가중치를 재조정하는 QK-Clip을 더한 **MuonClip**을 써서 손실 스파이크 없이 학습했다고 보고했습니다[Kimi 2025]. 다만 이는 개발사의 자체 보고이며, Muon의 이점이 모든 규모와 설정에서 일관적인지는 아직 활발히 검증 중인 질문입니다.

## 5.9 연구 최전선 ②: Schedule-Free — 일정 없이 평균으로 🔴

코사인 스케줄의 불편한 점은 **학습을 몇 스텝 할지 미리 정해야 한다**는 것입니다. 도중에 더 학습하고 싶으면 스케줄이 어긋납니다. Defazio 등[Defazio 2024]의 **Schedule-Free** 방법은 학습률 스케줄을 없애고, 대신 세 개의 수열을 유지합니다.

$$y_t = (1-\beta)\,z_t + \beta\,x_t \quad(\text{기울기를 계산하는 점})$$
$$z_{t+1} = z_t - \eta\,\nabla f(y_t) \quad(\text{기본 SGD/Adam 걸음})$$
$$x_{t+1} = (1-c_{t+1})\,x_t + c_{t+1}\,z_{t+1} \quad(\text{z의 평균, 평가에 쓰는 점})$$

$z$는 일정한 큰 학습률로 '떠다니고', $x$는 그 궤적의 가중 평균이라 바닥에 가라앉은 점 역할을 하며(5.6절의 통찰), 기울기는 그 사이의 $y$에서 계산합니다. 평균과 모멘텀을 통합한 이 구성으로 이론적으로도 최적 수렴률을 보이며, 실제로 MLCommons AlgoPerf 2024 대회의 **셀프 튜닝 부문에서 우승**했습니다(같은 논문 및 AlgoPerf 결과 보고). 실습 코드의 `ScheduleFreeAdamW`는 이를 간소화해 구현한 것으로, **평가 전에 파라미터를 $x$로 바꿔 넣어야 한다**는 점이 실무상 가장 흔한 실수 포인트입니다. 공식 구현은 `schedulefree` 패키지(`optimizer.eval()`/`optimizer.train()`)로 제공됩니다.

**그 밖의 흐름.** 2차 정보를 근사하는 **Shampoo**·**SOAP**[Vyas 2025], 메모리를 줄이는 **Adafactor**·8비트 Adam, 대배치용 **LAMB**, 그리고 Adam의 학습률 튜닝을 없애려는 학습률 무관(parameter-free) 방법(D-Adaptation, Prodigy) 등이 있습니다. 2024~2025년의 큰 흐름은 "좌표별 대각 근사(Adam)에서 **행렬 구조를 존중하는 업데이트**(Shampoo, SOAP, Muon)로"라고 요약할 수 있습니다.

### 실무 선택 가이드

| 상황 | 추천 출발점 |
|---|---|
| 트랜스포머, 아무 근거 없을 때 | AdamW, $\beta=(0.9, 0.95)$, wd 0.1, 워밍업 + 코사인/WSD |
| CNN 이미지 분류, 튜닝 시간 충분 | SGD + 네스테로프 모멘텀 0.9 + 감쇠 |
| 메모리가 빠듯함 | Lion, Adafactor, 8비트 AdamW |
| 학습 길이를 미리 정하기 어려움 | Schedule-Free AdamW 또는 WSD |
| 사전학습 효율을 극한까지 | Muon(은닉 행렬) + AdamW(나머지), 작은 규모에서 먼저 검증 |
| 미세조정(LoRA 등) | AdamW, 상대적으로 큰 학습률(1e-4~2e-4) |

> 🛡 **안전·보안 박스 — 옵티마이저 상태도 자산이자 위험이다**
>
> - **체크포인트에는 옵티마이저 상태가 들어 있다.** 모델 가중치의 2배 크기인 Adam 상태에는 학습 데이터의 기울기 통계가 담겨 있습니다. 외부 공개 시에는 가중치만 safetensors로 배포하고, 학습 상태는 내부에 두세요.
> - **불안정한 학습은 조용한 품질 저하로 이어진다.** 손실 스파이크 후 회복된 것처럼 보여도 특정 능력이 손상될 수 있습니다. 기울기 노름, 업데이트 노름, 어텐션 로짓 최댓값을 모니터링하고(32장), 이상 시 이전 체크포인트로 되돌리는 절차를 마련하세요.

## 정리

- **모멘텀**: 기울기의 이동 평균(관성)으로 지그재그를 상쇄하고 꾸준한 방향을 가속.
- **Adam**: 1차·2차 모멘트로 좌표별 보폭을 조절. **AdamW**: 가중치 감쇠를 적응형 나눗셈에서 분리 — 트랜스포머 표준.
- **Lion**: 부호만 쓰는 업데이트, 메모리 절반, 작은 학습률·큰 감쇠.
- **학습률 스케줄**: 워밍업 + 코사인 또는 WSD. 감쇠는 '떠다니는' 파라미터를 바닥으로 가라앉힌다.
- **Muon**: 기울기 행렬을 뉴턴–슐츠로 직교화($UV^\top$)해 모든 특이 방향을 고르게 업데이트. Kimi K2 규모까지 확장(MuonClip).
- **Schedule-Free**: 스케줄 대신 반복 평균. 평가 시 평균 파라미터 $x$를 쓴다.
- 옵티마이저 비교는 공정한 튜닝 없이는 의미가 약하다.

## 확인 문제

1. (🟢) 썰매 비유에서 모멘텀 계수 $\mu$를 0.99로 키우면 어떤 장단점이 있겠는가?
2. (🟡) Adam의 편향 보정이 없으면 첫 스텝($t=1$)의 업데이트 크기는 어떻게 되는가? $\beta_1=0.9, \beta_2=0.999$로 계산하라.
3. (🟡) 70억 파라미터 모델을 AdamW로 학습할 때, FP32 가중치·기울기·옵티마이저 상태의 메모리 합을 구하라.
4. (🔴) 뉴턴–슐츠 다항식 $p(\sigma) = 3.4445\sigma - 4.7750\sigma^3 + 2.0315\sigma^5$을 $\sigma = 0.01$에서 5번 반복 적용하면 값이 어떻게 변하는지 계산하라.
5. (🔴) 실습 코드에서 시드를 5개로 바꿔 MLP 레이스를 반복하고, 평균±표준편차로 결론이 바뀌는지 확인하라.

## 참고문헌

- [Polyak 1964] Polyak, B. T. *Some Methods of Speeding up the Convergence of Iteration Methods.* USSR Computational Mathematics and Mathematical Physics 4(5).
- [Nesterov 1983] Nesterov, Y. *A Method for Solving the Convex Programming Problem with Convergence Rate O(1/k²).* Soviet Mathematics Doklady 27.
- [Sutskever 2013] Sutskever, Martens, Dahl, Hinton. *On the Importance of Initialization and Momentum in Deep Learning.* ICML.
- [Duchi 2011] Duchi, Hazan, Singer. *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization.* JMLR 12.
- [Kingma 2015] Kingma, D. P., Ba, J. *Adam: A Method for Stochastic Optimization.* ICLR.
- [Loshchilov 2017] Loshchilov, I., Hutter, F. *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR.
- [Loshchilov 2019] Loshchilov, I., Hutter, F. *Decoupled Weight Decay Regularization.* ICLR.
- [Gupta 2018] Gupta, Koren, Singer. *Shampoo: Preconditioned Stochastic Tensor Optimization.* ICML.
- [Schmidt 2021] Schmidt, Schneider, Hennig. *Descending through a Crowded Valley — Benchmarking Deep Learning Optimizers.* ICML.
- [Chen 2023] Chen et al. *Symbolic Discovery of Optimization Algorithms.* NeurIPS.
- [Dahl 2023] Dahl et al. *Benchmarking Neural Network Training Algorithms.* arXiv:2306.07179.
- [Jordan 2024] Jordan, K. et al. *Muon: An Optimizer for Hidden Layers in Neural Networks.* 기술 블로그, 2024.
- [Bernstein 2024] Bernstein, J., Newhouse, L. *Old Optimizer, New Norm: An Anthology.* arXiv:2409.20325.
- [Defazio 2024] Defazio et al. *The Road Less Scheduled.* NeurIPS.
- [Liu 2025] Liu et al. *Muon is Scalable for LLM Training.* arXiv:2502.16982.
- [Kimi 2025] Kimi Team. *Kimi K2: Open Agentic Intelligence.* arXiv:2507.20534.
- [Vyas 2025] Vyas et al. *SOAP: Improving and Stabilizing Shampoo using Adam.* ICLR.
