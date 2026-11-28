# 17장. 정규화·초기화·잔차 연결 {#ch17}

> **한 줄 요약** — 깊은 신경망에서 신호는 층을 지날 때마다 곱해지므로 조금만 커져도 폭발하고 조금만 작아져도 사라진다. 올바른 초기화, 정규화 층, 잔차 연결은 이 신호가 수백 층을 지나도 '적당한 크기'를 유지하게 하는 세 가지 안전장치다.
>
> 난이도: 🟢 17.1 · 🟡 17.2–17.6 · 🔴 17.7

## 17.1 귓속말 게임과 확성기 🟢

교실에서 50명이 한 줄로 서서 귓속말 게임을 한다고 해 봅시다. 맨 앞 사람이 "사과"라고 속삭입니다. 그런데 모두가 들은 것보다 **조금씩 작게** 말하는 버릇이 있다면, 열 명쯤 지나면 아무 소리도 들리지 않습니다. 반대로 모두가 **조금씩 크게** 말한다면, 끝에 가서는 고함이 되어 귀가 아플 지경이 됩니다. 한 사람이 0.9배로 말하면 50명 뒤에는 $0.9^{50}\approx0.005$배, 1.1배로 말하면 $1.1^{50}\approx117$배입니다.

깊은 신경망이 정확히 이 귓속말 줄입니다. 신호(순전파의 활성값, 역전파의 기울기)는 층마다 가중치 행렬에 곱해지므로 깊이에 따라 **지수적으로** 줄거나 커집니다. 이 문제를 푸는 세 가지 방법이 이 장의 주제입니다.

1. **초기화** — 처음부터 모두가 "들은 만큼의 크기로" 말하도록 연습시키기.
2. **정규화(normalization)** — 중간중간 "볼륨 조절 담당"을 세워 소리 크기를 표준으로 맞추기.
3. **잔차 연결** — 귓속말과 별도로 원래 메시지를 적은 쪽지를 줄 끝까지 같이 넘기기.

![그림 17-1. 깊이에 따른 신호 크기(개념도). 층마다 평균 배율이 1보다 크면 폭발, 작으면 소실하며, 올바른 초기화·정규화·잔차 연결이 배율을 1 근처로 유지한다.](figures/01-gradient-flow.svg)

## 17.2 초기화: 첫 단추를 잘 끼우기 🟡

### 0으로 초기화하면 안 되는 이유

모든 가중치를 0(또는 같은 값)으로 두면 같은 층의 뉴런들이 모두 같은 출력을 내고 같은 기울기를 받아 영원히 똑같이 움직입니다. 이를 **대칭성(symmetry)** 문제라 하며, 그래서 가중치는 **무작위**로 초기화해야 합니다. 문제는 그 무작위 값의 **크기**입니다.

### 분산 보존의 원리

선형층 $y = Wx$에서 $x$의 각 원소가 평균 0, 분산 $\operatorname{Var}(x)$이고, 가중치가 서로 독립이며 평균 0, 분산 $\operatorname{Var}(w)$라면 출력 한 원소의 분산은

$$\operatorname{Var}(y_i) = n_{in}\,\operatorname{Var}(w)\,\operatorname{Var}(x)$$

입니다($n_{in}$은 입력 차원, fan-in). 층을 지나도 분산이 유지되려면 $n_{in}\operatorname{Var}(w) = 1$, 즉 $\operatorname{Var}(w)=1/n_{in}$이어야 합니다. 역전파 쪽에서 기울기 분산이 유지되려면 같은 논리로 $\operatorname{Var}(w)=1/n_{out}$이 필요합니다.

- **Xavier(Glorot) 초기화** [Glorot 2010] — 두 조건의 절충으로 $\operatorname{Var}(w) = \dfrac{2}{n_{in}+n_{out}}$. tanh·시그모이드처럼 0 근처에서 선형에 가까운 활성화를 가정합니다.
- **He(Kaiming) 초기화** [He 2015] — ReLU는 입력의 절반(음수)을 0으로 만들어 분산을 반으로 줄이므로, 이를 보상해 $\operatorname{Var}(w) = \dfrac{2}{n_{in}}$. 이 논문은 30층 ReLU 망이 Xavier로는 학습되지 않고 He 초기화로는 학습됨을 보였습니다.

| 초기화 | 분산 | 짝이 되는 활성화 | PyTorch |
|---|---|---|---|
| Xavier/Glorot | $2/(n_{in}+n_{out})$ | tanh, 시그모이드, 선형 | `xavier_normal_` |
| He/Kaiming | $2/n_{in}$ | ReLU 계열 | `kaiming_normal_` |
| LeCun | $1/n_{in}$ | SELU, 선형 | `nn.init.normal_(w, 0, n**-0.5)` |
| 직교(orthogonal) | 특잇값 모두 1 | RNN 순환 행렬 | `orthogonal_` |

참고로 PyTorch `nn.Linear`의 기본 초기화는 $U(-1/\sqrt{n_{in}}, 1/\sqrt{n_{in}})$로, 분산이 $1/(3n_{in})$이어서 깊은 ReLU 망에는 다소 작습니다. 정규화 층과 잔차 연결이 있는 현대 구조에서는 이 차이가 덜 중요해졌지만, 직접 깊은 망을 만들 때는 의식적으로 정하는 것이 좋습니다.

## 17.3 실습: 50층 MLP로 보는 초기화의 위력 💻

`code/init_experiment.py`는 폭 256, 깊이 50인 MLP에 무작위 입력 512개를 넣고, 설정별로 (1) 1층·25층·50층 활성값의 표준편차, (2) 첫 층과 마지막 층 가중치의 기울기 노름, (3) Adam(학습률 $10^{-3}$)으로 200스텝 학습한 뒤의 손실을 잽니다. 과제는 입력의 처음 8개 원소 합의 부호를 맞히는 이진 분류이고, 아무것도 배우지 못한 상태의 손실은 $\ln 2\approx0.693$입니다.

실제 실행 결과입니다.

```
설정                                        1층 std       25층       50층 |   1층 grad  50층 grad | Adam 200스텝 후 loss
작은 정규분포 σ=0.01 + tanh                   1.57e-01  1.23e-20  1.63e-40 |  0.00e+00  0.00e+00 | 0.6912
Xavier + tanh                           6.29e-01  1.41e-01  1.02e-01 |  3.98e-02  2.66e-02 | 0.6816
Xavier + ReLU                           5.87e-01  1.64e-04  3.30e-08 |  1.30e-08  1.44e-08 | 0.6912
He + ReLU                               8.30e-01  9.50e-01  1.11e+00 |  3.60e-01  2.56e+00 | 0.3241
σ=0.1 + ReLU (너무 큼)                     9.39e-01  2.08e+01  5.31e+02 |  1.80e+02  1.74e+03 | 0.2110
σ=0.1 + ReLU + LayerNorm                9.38e-01  9.33e-01  9.39e-01 |  2.16e+03  1.57e-01 | 0.1692
He + ReLU + RMSNorm + 잔차(Pre-Norm)      1.01e+00  1.16e+00  1.30e+00 |  3.78e-02  3.04e-01 | 0.0001
```

표를 줄별로 읽어 봅시다.

- **σ=0.01 + tanh** — 층마다 신호가 약 $256\times0.01^2=0.0256$배(분산 기준)로 줄어 50층에서 표준편차가 $10^{-40}$까지 떨어졌습니다. 첫 층과 마지막 층의 기울기는 float32로 표현할 수 없을 만큼 작아 **0.00**으로 찍힙니다. 학습 후 손실 0.6912는 $\ln 2$와 거의 같아, 아무것도 배우지 못했습니다. 귓속말 게임의 '점점 작게 말하기'입니다.
- **Xavier + tanh** — 신호가 0.63 → 0.10으로 완만하게 줄어 살아 있고 기울기도 두 층에서 비슷한 크기입니다. 다만 이 깊이에서 Adam 200스텝으로는 손실이 0.68로 거의 줄지 않았습니다. 신호가 살아 있는 것은 학습의 **필요조건**일 뿐 충분조건은 아닙니다.
- **Xavier + ReLU** — 짝이 맞지 않는 조합입니다. ReLU가 분산을 매 층 절반으로 줄이는데 Xavier는 이를 보상하지 않아, 50층에서 $3\times10^{-8}$로 사라졌고 학습도 실패했습니다($\ln 2$).
- **He + ReLU** — 분산 2배 보상 덕분에 1층·25층·50층의 표준편차가 0.83, 0.95, 1.11로 거의 일정합니다. 손실도 0.32까지 내려갔습니다. 초기화 하나만 바꿨을 뿐인데 학습 가능 여부가 갈렸습니다.
- **σ=0.1 + ReLU** — 이번엔 '점점 크게 말하기'입니다. 50층에서 표준편차가 531로 폭발했고 기울기 노름도 $10^3$ 규모입니다. 그런데 손실은 0.21로 He보다 낮게 나왔습니다. 이것은 **Adam**이 기울기를 그 크기로 나눠 정규화하기 때문에 기울기 폭발에 상당히 둔감하기 때문입니다(5장). 같은 설정을 고정 학습률 SGD로 돌리면 사정이 다릅니다. 옵티마이저가 초기화의 실수를 일부 덮어 준 사례로, 실험 결과를 해석할 때 변수를 하나씩 통제해야 하는 이유이기도 합니다.
- **σ=0.1 + ReLU + LayerNorm** — 같은 나쁜 초기화에 LayerNorm만 넣었더니 모든 깊이에서 표준편차가 0.94 근처로 고정되었습니다. 정규화가 '볼륨 조절 담당' 역할을 한 것입니다. 다만 첫 층 기울기($2\times10^3$)와 마지막 층 기울기(0.16)의 차이가 크다는 점에 주목하세요. 정규화는 순전파 크기를 맞추지만 역전파 기울기의 층간 불균형까지 완전히 해결하지는 않습니다.
- **He + RMSNorm + 잔차(Pre-Norm)** — 현대 트랜스포머의 조합입니다(잔차 가지는 $1/\sqrt{L}$로 줄여 더함). 신호가 1.0 → 1.3으로 완만히 커지고, 기울기는 두 층 모두 적당한 크기이며, 손실은 **0.0001**로 과제를 거의 완벽히 풀었습니다. 50층이 마치 얕은 망처럼 쉽게 학습됩니다.

수치는 무작위 시드·기기에 따라 조금 달라질 수 있지만, 경향은 이론이 예측한 그대로입니다.

## 17.4 정규화 층: 중간중간 볼륨을 맞춘다 🟡

초기화는 **학습 시작 시점**의 신호 크기만 맞춥니다. 학습이 진행되면 가중치가 바뀌면서 각 층 입력의 분포가 계속 변합니다. 정규화 층은 매 순전파마다 활성값을 **평균 0, 분산 1 근처**로 다시 맞춘 뒤, 학습 가능한 크기 $\gamma$와 이동 $\beta$로 필요한 만큼 되돌립니다.

$$\hat x = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}},\qquad y = \gamma\odot\hat x + \beta$$

정규화 방법들의 차이는 **평균 $\mu$와 분산 $\sigma^2$를 어느 축으로 계산하느냐**뿐입니다.

![그림 17-2. 정규화의 축. 행은 배치의 샘플, 열은 특징 차원. BatchNorm은 열(특징 하나)을 배치 방향으로, LayerNorm과 RMSNorm은 행(샘플 하나)을 특징 방향으로 정규화한다.](figures/02-norm-axes.svg)

### BatchNorm (2015)

이오페(Ioffe)와 세게디(Szegedy)의 **배치 정규화(BatchNorm)** [Ioffe 2015]는 미니배치 안에서 **특징 하나하나**의 평균과 분산을 계산합니다. CNN에서는 채널별로 배치·높이·너비 방향 전체를 묶어 계산합니다. 효과는 극적이어서, 원 논문은 같은 정확도에 도달하는 학습 스텝을 크게 줄이고 더 큰 학습률을 쓸 수 있음을 보였습니다. 14장 실습의 ResNet에도 합성곱마다 BatchNorm이 들어 있습니다.

원 논문은 효과의 원인을 "층 입력 분포가 계속 바뀌는 **내부 공변량 이동(internal covariate shift)** 을 줄인 것"으로 설명했지만, 이후 연구는 이 설명에 의문을 제기했습니다. 산투르카르(Santurkar) 등은 BatchNorm 뒤에 일부러 잡음을 넣어 분포를 흔들어도 효과가 유지되며, 진짜 이유는 **손실 지형을 매끄럽게 만들어** 기울기가 더 예측 가능해지는 데 있다고 주장했습니다[Santurkar 2018].

BatchNorm의 약점은 배치에 의존한다는 것입니다.

- **추론 시 동작이 다르다** — 추론에는 배치가 없을 수 있으므로, 학습 중에 모아 둔 이동 평균 통계를 씁니다. `model.eval()`을 잊으면 결과가 이상해지는 흔한 버그의 원인입니다.
- **작은 배치에서 불안정** — 배치가 2~4개면 통계가 잡음투성이입니다. 큰 이미지의 검출·분할 모델에서 문제가 되어 GroupNorm[Wu 2018] 같은 대안이 나왔습니다.
- **시퀀스와 궁합이 나쁘다** — 문장 길이가 제각각이고, 자기회귀 생성 시 한 토큰씩 처리하는 상황과 맞지 않습니다.

### LayerNorm (2016)

바(Ba)·키로스(Kiros)·힌턴의 **층 정규화(LayerNorm)** [Ba 2016]는 축을 바꿔 **샘플 하나의 모든 특징**으로 평균과 분산을 계산합니다. 배치 크기와 무관하고 학습·추론 동작이 같아서 RNN과 트랜스포머의 표준이 되었습니다. 원조 트랜스포머[Vaswani 2017], BERT, GPT-2/3가 모두 LayerNorm을 씁니다.

### RMSNorm (2019)

장(Zhang)과 센리히(Sennrich)의 **RMSNorm**[Zhang 2019]은 LayerNorm에서 **평균 빼기를 생략**하고 제곱평균제곱근(RMS)으로만 나눕니다.

$$y = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}\odot\gamma$$

이동 $\beta$도 없습니다. 저자들은 LayerNorm 효과의 핵심이 평균 이동이 아니라 **크기 조정(re-scaling)** 에 있다고 보고, 계산을 줄이면서 성능은 비슷하게 유지됨을 보였습니다. 수천억 번 반복되는 연산에서는 작은 절약도 크기 때문에, LLaMA[Touvron 2023] 이후 대부분의 오픈 LLM이 RMSNorm을 씁니다.

| 정규화 | 통계 계산 축 | 학습 파라미터 | 배치 의존 | 대표 사용처 |
|---|---|---|---|---|
| BatchNorm | 배치(+공간) | $\gamma, \beta$ + 이동 통계 | 예 | ResNet 등 CNN |
| LayerNorm | 특징 | $\gamma, \beta$ | 아니오 | 원조 트랜스포머, BERT, GPT-2/3 |
| GroupNorm | 채널 그룹(+공간) | $\gamma, \beta$ | 아니오 | 검출·분할, 확산 모델 U-Net |
| RMSNorm | 특징(평균 생략) | $\gamma$ | 아니오 | LLaMA, Qwen, DeepSeek 등 LLM |

## 17.5 잔차 연결: 정보의 고속도로 🟡

14장에서 본 ResNet의 잔차 연결 $x_{l+1} = x_l + F(x_l)$을 기울기 관점에서 다시 봅시다. $L$층을 지난 출력은

$$x_L = x_l + \sum_{k=l}^{L-1} F(x_k)$$

이므로, 역전파에서

$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L}\left(1 + \frac{\partial}{\partial x_l}\sum_{k=l}^{L-1}F(x_k)\right)$$

입니다[He 2016b]. 괄호 안의 **1**이 핵심입니다. 각 블록의 기울기가 아무리 작아도, 출력의 기울기가 항등 경로를 통해 **곱셈 없이** 모든 층에 직접 전달됩니다. 귓속말 게임에서 쪽지를 같이 넘기는 것과 같습니다. 15장 LSTM 셀 상태의 덧셈 경로, 2015년 하이웨이 네트워크[Srivastava 2015]의 게이트 달린 지름길도 같은 아이디어입니다.

잔차 망을 "얕은 망 여러 개의 앙상블"로 보는 해석도 있습니다. $n$개 블록의 잔차 망에는 각 블록을 지나거나 건너뛰는 $2^n$개 경로가 있고, 학습된 ResNet에서 블록 하나를 지워도 성능이 조금만 떨어진다는 실험이 이 해석을 뒷받침합니다[Veit 2016].

### Post-Norm vs Pre-Norm

정규화와 잔차를 어떤 순서로 조합할지가 트랜스포머 학습 안정성을 크게 좌우했습니다.

- **Post-Norm**(원조 트랜스포머): $x_{l+1} = \operatorname{LN}(x_l + F(x_l))$. 정규화가 잔차 경로 **위에** 있어, 고속도로 중간에 톨게이트가 있는 셈입니다. 깊어지면 학습 초기에 불안정해서 학습률 **워밍업**이 필수였습니다.
- **Pre-Norm**(GPT-2 이후): $x_{l+1} = x_l + F(\operatorname{LN}(x_l))$. 정규화를 블록 입구로 옮겨 잔차 경로를 깨끗한 항등으로 둡니다. 이론 분석은 Pre-Norm에서 초기 기울기가 잘 유지되어 워밍업 없이도 학습할 수 있음을 보였습니다[Xiong 2020].

Pre-Norm은 안정적인 대신, 깊은 층으로 갈수록 잔차 스트림의 크기가 커져 뒤쪽 블록의 상대적 기여가 줄어든다는 단점이 지적됩니다. 그래서 출력 투영을 $1/\sqrt{2L}$로 줄여 초기화하는 요령(GPT-2[Radford 2019]), 블록 출력에 정규화를 한 번 더 거는 샌드위치·QK 정규화 같은 변형이 계속 연구됩니다. 22장에서 실제 GPT 블록을 조립할 때 이 선택을 다시 만납니다.

## 17.6 함께 쓰는 법: 현대 구조의 레시피 🟡

| 구조 | 초기화 | 정규화 | 잔차 | 활성화 |
|---|---|---|---|---|
| VGG (2014) | Xavier 계열 | 없음(이후 BN 버전) | 없음 | ReLU |
| ResNet (2015) | He | BatchNorm | 있음 | ReLU |
| 트랜스포머 (2017) | Xavier 계열 | LayerNorm(Post) | 있음 | ReLU |
| GPT-2 (2019) | $N(0, 0.02)$, 잔차 투영 $1/\sqrt{2L}$ 축소 | LayerNorm(Pre) | 있음 | GELU |
| LLaMA 계열 (2023~) | 작은 정규분포 | RMSNorm(Pre) | 있음 | SwiGLU |

현대 LLM에서 초기화가 덜 중요해 보이는 것은 정규화와 잔차가 대부분의 문제를 흡수하기 때문입니다. 그러나 모델 크기를 키울 때 학습률·초기화 스케일을 너비에 따라 어떻게 바꿔야 하는지는 여전히 중요한 문제이고, 이를 체계화한 것이 34장의 μP(최대 업데이트 파라미터화)[Yang 2022]입니다. 작은 모델에서 찾은 하이퍼파라미터를 큰 모델로 그대로 옮길 수 있게 해 줍니다.

### 정규화 없이도 가능한가?

정규화 층은 계산·메모리 비용이 있고 분산 학습에서 동기화를 요구하기도 합니다(BatchNorm). 그래서 정규화 없이 깊은 망을 학습하려는 시도가 꾸준히 있었습니다. 잔차 가지를 0으로 초기화해 처음에는 항등 함수로 출발하게 하는 **Fixup**[Zhang 2019b], 가중치 자체를 표준화하고 적응형 기울기 클리핑을 쓰는 **NFNet**[Brock 2021] 등이 대표적입니다. 이 연구들의 공통된 메시지는 "정규화 층의 핵심 기능은 초기에 잔차 가지의 기여를 작게 유지하는 것"이라는 점입니다. 최근에는 트랜스포머의 LayerNorm을 단순한 원소별 $\tanh(\alpha x)$로 대체해도 비슷한 성능을 낸다는 Dynamic Tanh(DyT)[Zhu 2025] 연구도 발표되었습니다.

## 17.7 연구자 노트 🔴

- **동역학적 등거리(dynamical isometry)** — 분산뿐 아니라 입력-출력 야코비안의 **특잇값 전체**가 1 근처에 모이도록 초기화하면 매우 깊은 망도 학습할 수 있습니다. 이 원리로 정규화·잔차 없이 1만 층짜리 CNN을 학습한 결과가 보고되었습니다[Xiao 2018]. 직교 초기화가 이 맥락에서 이론적으로 정당화됩니다.
- **가장자리 안정성(edge of stability)** — 경사하강법이 실제로는 손실 지형의 날카로움(헤시안 최대 고윳값)을 $2/\eta$ 근처까지 끌어올린 상태에서 진동하며 학습한다는 관찰이 있습니다[Cohen 2021]. 정규화 층이 학습률과 날카로움의 관계를 바꾸는 방식은 활발한 연구 주제입니다.
- **LLM의 손실 스파이크와 거대 활성값** — 대형 트랜스포머 학습 중 손실이 갑자기 튀는 현상(32장)은 특정 차원의 활성값이 극단적으로 커지는 현상과 관련이 있다는 보고들이 있습니다. QK 정규화, 임베딩 스케일 조정, 가중치 감쇠 설정 등이 대응책으로 쓰입니다.

> 🛡 **안전·보안 박스 — 정규화 통계도 공격면이 된다**
>
> - **BatchNorm과 배치 간 정보 누설**: BatchNorm은 같은 배치의 다른 샘플 통계를 섞으므로, 학습 중 한 샘플의 출력이 다른 샘플에 영향을 받습니다. 차분 프라이버시 학습(DP-SGD, 63장)은 샘플별 기울기를 독립적으로 잘라야 하므로 BatchNorm 대신 GroupNorm·LayerNorm을 씁니다.
> - **추론 모드 실수**: `model.eval()`을 빠뜨린 채 배포하면, 추론 결과가 같은 배치에 들어온 **다른 사용자의 입력**에 따라 달라집니다. 정확도 문제이면서 동시에 다른 요청의 정보가 출력에 새어 드는 경로가 될 수 있습니다. 배포 전 단일 샘플과 배치 추론 결과가 같은지 테스트하세요.
> - **수치 안정성과 서비스 거부**: 정규화의 $\epsilon$이 너무 작거나 저정밀도(FP16)에서 분산 계산이 넘치면 NaN이 생길 수 있습니다. 극단적인 입력으로 이를 유발할 수 있는지 퍼징 테스트를 하고, NaN 감지·대체 경로를 두세요.

## 정리

- 깊은 망의 신호는 층마다 곱해지므로 배율이 1에서 조금만 벗어나도 지수적으로 소실·폭발한다.
- 초기화는 분산 보존 원리로 정한다. tanh에는 Xavier($2/(n_{in}+n_{out})$), ReLU에는 He($2/n_{in}$).
- 정규화 층은 매 순전파마다 크기를 표준으로 맞춘다. BatchNorm은 배치 축(CNN), LayerNorm은 특징 축(트랜스포머), RMSNorm은 평균 빼기를 생략한 경량판(현대 LLM).
- 잔차 연결은 기울기에 '1'이라는 곱셈 없는 고속도로를 만든다. Pre-Norm은 이 고속도로를 깨끗하게 유지해 깊은 트랜스포머를 안정화한다.
- 세 장치는 서로 역할을 나눠 갖는다. 하나를 빼면 다른 것이 그 몫을 더 해야 한다.

## 확인 문제

1. (🟢) 귓속말 게임 비유에서 '볼륨 조절 담당'과 '쪽지'는 각각 무엇에 해당하는가?
2. (🟡) 입력 1,024차원, 출력 4,096차원 선형층의 Xavier 정규분포와 He 정규분포 표준편차를 각각 구하라.
3. (🟡) ReLU 망에 Xavier 초기화를 쓰면 층마다 활성값 분산이 대략 몇 배가 되는가? 실습 결과의 'Xavier + ReLU' 줄과 비교하라.
4. (🟡) BatchNorm을 쓴 모델을 `model.train()` 상태로 배치 크기 1에서 추론하면 어떤 일이 생기는가?
5. (🔴) Pre-Norm 트랜스포머에서 잔차 스트림의 노름이 깊이에 따라 어떻게 증가하는지 유도하고, 출력 투영을 $1/\sqrt{2L}$로 줄이는 초기화의 근거를 설명하라.

## 참고문헌

- [Glorot 2010] Glorot, X., Bengio, Y. *Understanding the Difficulty of Training Deep Feedforward Neural Networks.* AISTATS.
- [He 2015] He, K., Zhang, X., Ren, S., Sun, J. *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification.* ICCV.
- [Ioffe 2015] Ioffe, S., Szegedy, C. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* ICML.
- [Srivastava 2015] Srivastava, R. K., Greff, K., Schmidhuber, J. *Highway Networks.* arXiv:1505.00387.
- [Ba 2016] Ba, J. L., Kiros, J. R., Hinton, G. E. *Layer Normalization.* arXiv:1607.06450.
- [He 2016b] He, K., Zhang, X., Ren, S., Sun, J. *Identity Mappings in Deep Residual Networks.* ECCV.
- [Veit 2016] Veit, A., Wilber, M., Belongie, S. *Residual Networks Behave Like Ensembles of Relatively Shallow Networks.* NeurIPS.
- [Vaswani 2017] Vaswani, A. et al. *Attention Is All You Need.* NeurIPS.
- [Santurkar 2018] Santurkar, S. et al. *How Does Batch Normalization Help Optimization?* NeurIPS.
- [Wu 2018] Wu, Y., He, K. *Group Normalization.* ECCV.
- [Xiao 2018] Xiao, L. et al. *Dynamical Isometry and a Mean Field Theory of CNNs: How to Train 10,000-Layer Vanilla Convolutional Neural Networks.* ICML.
- [Radford 2019] Radford, A. et al. *Language Models are Unsupervised Multitask Learners.* OpenAI 기술 보고서.
- [Zhang 2019] Zhang, B., Sennrich, R. *Root Mean Square Layer Normalization.* NeurIPS.
- [Zhang 2019b] Zhang, H., Dauphin, Y. N., Ma, T. *Fixup Initialization: Residual Learning Without Normalization.* ICLR.
- [Xiong 2020] Xiong, R. et al. *On Layer Normalization in the Transformer Architecture.* ICML.
- [Brock 2021] Brock, A., De, S., Smith, S. L., Simonyan, K. *High-Performance Large-Scale Image Recognition Without Normalization.* ICML.
- [Cohen 2021] Cohen, J. M. et al. *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability.* ICLR.
- [Yang 2022] Yang, G. et al. *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer.* arXiv:2203.03466.
- [Touvron 2023] Touvron, H. et al. *LLaMA: Open and Efficient Foundation Language Models.* arXiv:2302.13971.
- [Zhu 2025] Zhu, J., Chen, X., He, K., LeCun, Y., Liu, Z. *Transformers without Normalization.* CVPR.
