# 11장. 확률 그래프 모델과 베이지안 학습 {#ch11}

> **한 줄 요약** — 모르는 것을 '확률'로 표현하고, 데이터를 볼 때마다 그 믿음을 베이즈 정리로 고쳐 나간다. 변수가 많아지면 그래프로 "무엇이 무엇에 직접 영향을 주는가"를 그려 계산을 쪼개고, 정확한 계산이 불가능하면 표본 추출(MCMC)이나 근사(변분 추론)로 푼다.
>
> 난이도: 🟢 11.1 · 🟡 11.2–11.7 · 🔴 11.8

## 11.1 일기예보관의 머릿속 🟢

아침에 하늘이 잔뜩 흐립니다. "비가 올까?" 지난 경험상 흐린 날의 절반쯤은 비가 왔으니 우산을 챙길지 망설여집니다. 집을 나서는데 이웃집 잔디가 젖어 있습니다. 이제 비가 왔을 가능성이 훨씬 커 보입니다. 그런데 이웃이 "아, 방금 스프링클러 돌렸어요"라고 말합니다. 그러면 비가 왔을 가능성은 다시 내려갑니다.

우리는 이런 추론을 매일 무의식적으로 합니다. 이 과정에는 세 가지 요소가 있습니다.

1. **사전 믿음**: 데이터를 보기 전의 생각("흐린 날은 반쯤 비가 온다").
2. **증거**: 새로 관측한 것("잔디가 젖었다").
3. **갱신된 믿음**: 증거를 반영한 새 생각("비가 왔을 확률이 높다").

이 갱신 규칙을 수학으로 쓴 것이 **베이즈 정리**이고, 이 정리를 학습의 원리로 삼는 것이 **베이지안 학습**입니다. 그리고 "흐림 → 비 → 젖은 잔디 ← 스프링클러"처럼 변수들 사이의 영향 관계를 그림으로 그린 것이 **확률 그래프 모델(probabilistic graphical model, PGM)**입니다.

딥러닝이 대세가 된 지금도 이 장의 아이디어는 곳곳에 살아 있습니다. 변분 오토인코더와 확산 모델의 학습 목표(ELBO), 언어 모델 출력의 불확실성, A/B 테스트와 실험 설계, 그리고 LLM이 아직 잘 못하는 '모른다는 것을 아는 능력'의 이론적 바탕이 모두 여기 있습니다.

## 11.2 역사: 목사의 정리에서 튜링상까지 🟡

| 연도 | 사건 |
|---|---|
| 1763 | 토머스 베이즈 사후, 리처드 프라이스가 그의 논문을 발표 [Bayes 1763] |
| 1774–1812 | 라플라스가 역확률을 독립적으로 정식화하고 널리 적용 |
| 1953 | 메트로폴리스 등, 물리 시뮬레이션용 마르코프 연쇄 몬테카를로 [Metropolis 1953] |
| 1960 | 칼만 필터 — 선형 가우시안 상태공간 모델의 정확한 추론 [Kalman 1960] |
| 1966–70 | 바움 등의 HMM과 EM형 학습 알고리즘 [Baum 1970] |
| 1967 | 비터비 알고리즘 [Viterbi 1967] |
| 1984 | 기먼 형제의 깁스 샘플링 [Geman 1984] |
| 1988 | 펄의 『Probabilistic Reasoning in Intelligent Systems』, 베이즈 네트워크와 신뢰 전파 [Pearl 1988] |
| 1989 | 라비너의 HMM 튜토리얼 — 음성 인식의 표준 교재 [Rabiner 1989] |
| 1999 | 조던 등, 그래프 모델의 변분 방법 정리 [Jordan 1999] |
| 2001 | 조건부 무작위장(CRF) [Lafferty 2001] |
| 2003 | 잠재 디리클레 할당(LDA) 토픽 모델 [Blei 2003] |
| 2011 | 펄, 확률·인과 추론 업적으로 튜링상 수상 |
| 2013–14 | 확률적 변분 추론, 변분 오토인코더 [Hoffman 2013; Kingma 2014] |
| 2014 | NUTS — 자동 조정 해밀토니언 몬테카를로 [Hoffman 2014] |

베이즈 정리 자체는 250년이 넘었지만, 오랫동안 베이지안 방법은 '계산할 수 없는 적분' 때문에 간단한 문제에만 쓰였습니다. 상황이 바뀐 것은 1990년대 MCMC가 통계학에 보급되면서입니다. 같은 시기 AI에서는 펄의 베이즈 네트워크가 규칙 기반 전문가 시스템의 '불확실성 처리' 문제를 해결하며 1990년대 AI의 중심 패러다임이 되었고, 음성 인식은 2010년대 초 심층 신경망 음향 모델이 등장하기 전까지 HMM-GMM 시스템이 주도했습니다[Hinton 2012].

## 11.3 베이즈 정리와 베이지안 학습 🟡

모델 모수 $\theta$와 데이터 $D$에 대해

$$\underbrace{p(\theta\mid D)}_{\text{사후분포}} = \frac{\overbrace{p(D\mid\theta)}^{\text{우도}}\ \overbrace{p(\theta)}^{\text{사전분포}}}{\underbrace{p(D)}_{\text{증거}}},\qquad p(D)=\int p(D\mid\theta)\,p(\theta)\,d\theta$$

지금까지의 장에서는 손실을 최소화하는 **하나의** $\hat\theta$를 찾았습니다(최대우도 추정, MLE). 베이지안 학습은 $\theta$에 대한 **분포 전체**를 구합니다. 그 차이는 예측에서 드러납니다.

$$p(y^*\mid x^*, D) = \int p(y^*\mid x^*,\theta)\,p(\theta\mid D)\,d\theta$$

가능한 모든 모수의 예측을 사후 확률로 가중 평균합니다. 데이터가 적을 때, 학습 범위 밖의 입력일 때 예측의 불확실성이 자연스럽게 커집니다.

**MAP와 정규화.** 사후분포의 최빈값만 취하는 것을 최대 사후 확률(MAP) 추정이라고 합니다. $-\log p(\theta\mid D) = -\log p(D\mid\theta) - \log p(\theta) + \text{상수}$이므로, 정규분포 사전분포 $\theta\sim\mathcal{N}(0,\tau^2)$는 **L2 정규화**와, 라플라스 사전분포는 **L1 정규화**와 같습니다. 7~9장에서 써 온 정규화는 사실 사전분포에 대한 믿음이었던 셈입니다.

### 켤레 사전분포: 베타-이항

계산이 손으로 되는 특별한 경우가 있습니다. 클릭률 $\theta$에 사전분포 $\mathrm{Beta}(\alpha,\beta)$를 두고 $n$번 중 $k$번 클릭을 관측하면, 사후분포는 다시 베타 분포가 됩니다.

$$\theta\mid D \sim \mathrm{Beta}(\alpha+k,\ \beta+n-k)$$

사전분포의 $\alpha,\beta$는 "미리 본 가상의 성공·실패 횟수"로 해석됩니다. 사전분포와 사후분포가 같은 분포족에 속하는 이런 쌍을 **켤레(conjugate)**라고 합니다(정규-정규, 감마-포아송, 디리클레-다항 등). 실습 [1]에서 A/B 테스트에 적용합니다.

**빈도주의와의 차이.** 빈도주의 95% 신뢰구간은 "이 절차를 무한히 반복하면 구간의 95%가 참값을 포함한다"는 뜻이고, 베이지안 95% **신용구간(credible interval)**은 "주어진 데이터와 사전분포 아래 참값이 이 구간에 있을 확률이 95%"라는 뜻입니다. 많은 사람이 신뢰구간을 신용구간처럼 해석하는데, 베이지안 쪽이 그 직관적 해석을 정당화해 줍니다. 대신 사전분포 선택이라는 책임이 따릅니다.

## 11.4 확률 그래프 모델 🟡

![그림 11-1. 고전적인 '스프링클러' 베이즈 네트워크. 결합분포가 각 노드의 조건부 확률 곱으로 인수분해되어 필요한 숫자가 줄어든다.](figures/01-bayes-net.svg)

### 베이즈 네트워크

변수 $n$개짜리 결합분포를 표로 저장하려면 이진 변수만 해도 $2^n-1$개의 숫자가 필요합니다. 변수 30개면 10억 개입니다. **베이즈 네트워크**는 방향성 비순환 그래프(DAG)로 조건부 독립성을 표현해 이를 쪼갭니다.

$$p(x_1,\dots,x_n)=\prod_{i=1}^n p(x_i\mid \mathrm{pa}(x_i))$$

각 노드는 **부모** 노드들만 알면 나머지와 조건부 독립입니다. 그래프에서 독립성을 읽는 규칙(d-분리)의 핵심 패턴은 세 가지입니다.

| 구조 | 예 | 가운데를 관측하면 |
|---|---|---|
| 사슬 $A\to B\to C$ | 흐림 → 비 → 젖음 | $A$와 $C$가 독립이 됨 |
| 분기 $A\leftarrow B\to C$ | 스프링클러 ← 흐림 → 비 | $A$와 $C$가 독립이 됨 |
| 충돌 $A\to B\leftarrow C$ | 스프링클러 → 젖음 ← 비 | 원래 독립이던 $A$, $C$가 **종속**이 됨 |

세 번째 패턴이 도입부의 "이웃이 스프링클러를 돌렸다는 말을 듣자 비의 확률이 내려갔다"는 **해명 효과(explaining away)**입니다. 젖은 잔디라는 공통 결과를 알 때, 한 원인이 확인되면 다른 원인의 가능성이 줄어듭니다. 이 패턴은 데이터 분석에서 **선택 편향**의 원리이기도 합니다. 예를 들어 '합격자만 모은 데이터'에서는 서로 무관하던 두 능력 사이에 가짜 음의 상관이 생깁니다. 펄은 이 그래프 언어를 확장해 개입($do$ 연산)과 반사실을 다루는 **인과 추론** 이론을 세웠습니다.

### 마르코프 무작위장과 CRF

화살표 없는 무방향 그래프 모델(마르코프 무작위장, MRF)은 '서로 영향을 주고받는' 관계, 예컨대 이미지에서 이웃 픽셀끼리 같은 레이블일 가능성이 높다는 관계를 표현합니다. 결합분포는 클리크(clique)별 퍼텐셜 함수의 곱을 정규화 상수 $Z$로 나눈 형태이고, $Z$의 계산이 일반적으로 어렵습니다. 입력이 주어졌을 때의 조건부 분포만 모델링하는 **CRF**는 2000년대 개체명 인식, 품사 태깅의 표준이었고, 딥러닝 초기에도 BiLSTM-CRF처럼 신경망 위에 얹는 출력층으로 쓰였습니다.

### 추론

그래프 모델에서 '추론'은 일부 변수를 관측했을 때 나머지 변수의 조건부 분포를 구하는 것입니다. 트리 구조 그래프에서는 이웃끼리 메시지를 주고받는 **신뢰 전파(belief propagation)**로 정확히 계산되고, 일반 그래프에서는 정확한 추론이 NP-난해이므로 근사가 필요합니다. 근사의 두 큰 갈래가 11.6절의 MCMC와 변분 추론입니다.

## 11.5 은닉 마르코프 모델 🟡

![그림 11-2. HMM의 구조. 은닉 상태(공정/조작 주사위)가 마르코프 사슬을 이루고, 각 시점의 관측(주사위 눈)은 그 시점의 상태에만 의존한다.](figures/02-hmm.svg)

순서가 있는 데이터, 즉 음성, 문장, 유전자 서열, 주가에서 관측 뒤에 숨은 상태의 흐름을 모델링하는 가장 고전적인 그래프 모델이 **은닉 마르코프 모델(HMM)**입니다. 세 가지 확률로 정의됩니다.

- 초기 분포 $\pi_i=p(z_1=i)$
- 전이 확률 $A_{ij}=p(z_t=j\mid z_{t-1}=i)$
- 방출 확률 $B_{j}(x)=p(x_t=x\mid z_t=j)$

교과서의 단골 예제가 **사기 카지노**입니다. 딜러가 대개 공정한 주사위를 쓰다가 가끔 6이 절반 확률로 나오는 조작 주사위로 바꿉니다. 우리는 주사위 눈만 보고 언제 조작 주사위였는지 알아내야 합니다.

HMM의 세 가지 기본 문제와 알고리즘은 다음과 같습니다[Rabiner 1989].

| 문제 | 알고리즘 | 비용 |
|---|---|---|
| **평가**: 관측열의 확률 $p(x_{1:T})$ | 순방향(forward) 알고리즘 | $O(TK^2)$ |
| **해독**: 가장 그럴듯한 상태열 $\arg\max_z p(z\mid x)$ | 비터비(Viterbi) 알고리즘 | $O(TK^2)$ |
| **학습**: $A$, $B$, $\pi$ 추정 | 바움–웰치(순방향-역방향 + EM) | 반복당 $O(TK^2)$ |

모든 상태열을 나열하면 $K^T$가지라 불가능하지만, 마르코프 성질 덕분에 **동적 계획법**으로 시점마다 $K$개 값만 들고 앞으로 나아가면 됩니다. 순방향 변수 $\alpha_t(j)=p(x_{1:t},z_t=j)$는

$$\alpha_t(j) = B_j(x_t)\sum_i \alpha_{t-1}(i)A_{ij}$$

로 갱신되고, 비터비는 합 $\sum$을 최대 $\max$로 바꾼 것입니다. 이 '합-곱'과 '최대-곱'의 대응은 신뢰 전파의 특수한 경우이며, 15장의 순환 신경망이 은닉 상태를 갱신하는 모양과도 닮았습니다. 차이는 HMM의 상태가 이산 확률 변수이고, RNN의 상태는 결정적인 연속 벡터라는 점입니다. 은닉 상태가 연속이고 모든 관계가 선형 가우시안이면 같은 계산이 **칼만 필터**가 됩니다.

## 11.6 근사 추론: MCMC와 변분 추론 🟡

대부분의 현실 모델에서 사후분포의 정규화 상수 $p(D)=\int p(D\mid\theta)p(\theta)d\theta$는 계산할 수 없습니다. 두 가지 길이 있습니다.

### MCMC: 사후분포에서 표본을 뽑는다

**마르코프 연쇄 몬테카를로(MCMC)**는 정상 분포가 사후분포가 되도록 설계한 무작위 보행을 오래 돌려 표본을 얻습니다. 핵심은 정규화 상수 없이 **비율**만으로 움직일 수 있다는 점입니다.

- **메트로폴리스–헤이스팅스**: 현재 위치 근처에 후보를 제안하고, 사후 밀도 비율에 따라 받아들이거나 거절한다.
- **깁스 샘플링**: 한 번에 변수 하나씩, 나머지를 고정한 조건부 분포에서 뽑는다. 켤레 구조가 있으면 간단하다.
- **해밀토니언 몬테카를로(HMC)**: 로그 사후 밀도의 **기울기**를 이용해 물리학의 운동처럼 멀리, 효율적으로 이동한다. **NUTS**[Hoffman 2014]는 HMC의 궤적 길이를 자동으로 정해 사용자가 조정할 것을 없앴다. Stan, PyMC의 기본 샘플러다.

MCMC는 충분히 오래 돌리면 정확한 사후분포로 수렴한다는 보장이 있지만, 느리고 수렴 여부를 진단해야 합니다. 여러 체인이 같은 분포를 탐색했는지 보는 $\hat R$(1.01 이하 권장), 유효 표본 수(ESS), HMC의 '발산(divergence)' 경고가 표준 진단입니다.

### 변분 추론: 사후분포를 쉬운 분포로 근사한다

**변분 추론(variational inference, VI)**은 적분 문제를 최적화 문제로 바꿉니다. 다루기 쉬운 분포족 $q_\phi(\theta)$(예: 서로 독립인 정규분포들)를 정하고 진짜 사후분포에 가장 가까운 것을 찾습니다. KL 발산을 직접 계산할 수는 없지만 다음 항등식이 성립합니다.

$$\log p(D) = \underbrace{\mathbb{E}_{q}\big[\log p(D,\theta) - \log q_\phi(\theta)\big]}_{\text{ELBO}(\phi)} + \mathrm{KL}\big(q_\phi(\theta)\,\|\,p(\theta\mid D)\big)$$

$\log p(D)$는 $\phi$와 무관하므로 **ELBO(증거 하한)를 최대화하면 KL이 최소화**됩니다. ELBO는 계산 가능한 기댓값이라 확률적 경사하강으로 최적화할 수 있습니다. 미니배치를 쓰는 확률적 변분 추론[Hoffman 2013], 모델에 상관없이 자동으로 적용하는 ADVI[Kucukelbir 2017]로 대규모 데이터에도 쓰입니다.

| | MCMC (NUTS) | 변분 추론 (ADVI) |
|---|---|---|
| 결과 | 사후분포의 표본 | 근사 분포 $q$의 모수 |
| 정확도 | 점근적으로 정확 | $q$ 분포족의 한계만큼 편향 |
| 불확실성 | 정확 | 보통 **과소추정** (KL 방향 때문) |
| 속도·확장성 | 느림, 중소형 | 빠름, 대형·미니배치 |
| 진단 | $\hat R$, ESS, 발산 | ELBO 수렴 |

**ELBO는 딥러닝의 언어가 되었다.** 변분 오토인코더(VAE)[Kingma 2014]는 인코더 신경망이 데이터마다 $q_\phi(z\mid x)$를 출력하는 '상각된(amortized) 변분 추론'이고, 확산 모델(54장)의 학습 목표도 ELBO에서 유도됩니다. 18장과 54장에서 다시 만납니다.

## 11.7 실습: 베이즈 갱신, HMM, PyMC 맛보기 💻

`code/bayes_hmm_pymc.py`는 세 부분으로 이루어져 있으며 CPU에서 1분 남짓 걸립니다(PyMC 첫 실행 시 컴파일 시간 추가). 실제 실행 결과에서 경고와 진행 메시지를 뺀 출력입니다.

```text
[1] A/B 테스트: 버튼 A 클릭 12/200, 버튼 B 클릭 21/210, 사전분포 Beta(1,1)
  A 사후 평균 0.0644, 95% 신용구간 [0.0349, 0.1020]
  B 사후 평균 0.1038, 95% 신용구간 [0.0665, 0.1481]
  P(B > A | 데이터) = 0.929,  기대 향상 3.94%p
  데이터가 10배일 때(120/2000 vs 210/2100):
  P(B > A) = 1.0000

[2] HMM 사기 카지노: 길이 3000, 실제 조작 구간 비율 0.29
  로그 우도 log p(x) = -5272.29
  상태 복원 정확도: 비터비 0.799 | 사후 확률>0.5 0.822 | 매 시점 '6이면 조작' 규칙 0.735
  관측(1~6): 226164533511412354566346626516435216665665661156666555445236
  실제상태 : LLLLLLFFFFFFFFFFFFFFFFFFFFLLLLLLLLLLLLLLLLLLLLLLLLLFFFLLLLLL
  비터비   : FFFFFFFFFFFFFFFFFFFLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLFFFFFFFFF

[3] 계층 모델: 8개 지점, 방문자 [12, 25, 40, 80, 150, 300, 600, 1200]
  관측 전환율: [0.0, 0.04, 0.075, 0.075, 0.053, 0.013, 0.167, 0.108]
  NUTS 3.9s, 발산 0회, r_hat 최대 1.003
        mean     sd eti89_lb eti89_ub
mu     0.088  0.024    0.056     0.13
kappa     30     16      9.7       61
  지점별   n   관측     NUTS사후평균  ADVI사후평균  실제
   0      12  0.000    0.057        0.070        0.097
   1      25  0.040    0.063        0.071        0.074
   2      40  0.075    0.079        0.082        0.068
   3      80  0.075    0.078        0.081        0.098
   4     150  0.053    0.058        0.061        0.061
   5     300  0.013    0.020        0.020        0.039
   6     600  0.167    0.163        0.163        0.149
   7    1200  0.108    0.108        0.108        0.116
  실제 값과의 MSE: 관측비율 0.00153 | 계층 NUTS 0.00036 | ADVI 0.00023
  ADVI 7.0s, mu 사후 표준편차 NUTS 0.0244 vs ADVI 0.0191
```

결과 읽기:

**[1] 베이지안 A/B 테스트.** B의 클릭률이 높아 보이지만 두 신용구간이 크게 겹칩니다. 베이지안 분석은 "B가 A보다 나을 확률 92.9%, 기대 향상 3.94%p"처럼 **의사결정에 바로 쓸 수 있는 언어**로 답합니다. 92.9%로 바꿀 것인지는 바꾸는 비용과 틀렸을 때의 손실에 달린 경영 판단입니다. 같은 비율로 데이터가 10배가 되면 확률은 사실상 1이 됩니다. 데이터가 쌓일수록 사전분포의 영향이 줄고 사후분포가 좁아지는 모습입니다.

**[2] HMM.** 진짜 모수를 아는 상태에서도 상태 복원 정확도는 80% 안팎입니다. 공정 주사위도 6을 낼 수 있고 조작 주사위도 1~5를 내므로, 짧은 조작 구간은 원리적으로 구분하기 어렵습니다. 그래도 "6이 나오면 조작"이라는 단순 규칙(0.735)보다 비터비(0.799)와 사후 확률 해독(0.822)이 낫습니다. **앞뒤 맥락**, 즉 "6이 몰려 나오는 구간"을 활용하기 때문입니다. 두 해독법의 차이에 주목하세요. 비터비는 **전체 상태열**로서 가장 그럴듯한 하나를 고르고, 사후 확률 해독은 **각 시점**에서 가장 그럴듯한 상태를 따로 고릅니다. 시점별 정확도라는 채점 기준에는 후자가 더 잘 맞습니다. 발췌 구간에서는 비터비가 경계를 몇 칸씩 늦게 잡았는데, 전이 확률 0.95/0.90이 "상태는 잘 안 바뀐다"는 관성을 주기 때문입니다.

**[3] 계층 모델과 부분 풀링.** 방문자 12명뿐인 지점 0의 관측 전환율은 0%입니다. 정말 전환율이 0일까요? 아마 아닐 겁니다. 계층 모델은 "지점별 전환율 $p_i$는 공통 분포 $\mathrm{Beta}(\mu\kappa, (1-\mu)\kappa)$에서 나왔다"고 가정해 지점끼리 정보를 **빌려 쓰게** 합니다.

```python
with pm.Model() as model:
    mu = pm.Beta("mu", 2, 2)                     # 전체 평균 전환율
    kappa = pm.Gamma("kappa", 2, 0.05)           # 지점 간 유사도(집중도)
    p = pm.Beta("p", mu * kappa, (1 - mu) * kappa, shape=8)
    pm.Binomial("obs", n=n, p=p, observed=k)
    idata = pm.sample(1000, tune=1000, chains=2)
```

결과적으로 데이터가 적은 지점 0의 추정치는 0.000에서 전체 평균 쪽으로 당겨져 0.057이 되었고(실제 0.097), 데이터가 1,200명인 지점 7은 관측값 0.108을 거의 그대로 유지했습니다. 이것이 **수축(shrinkage)** 또는 **부분 풀링(partial pooling)**입니다. 실제 값과의 평균제곱오차는 관측 비율 0.00153 → 계층 모델 0.00036으로 약 4분의 1이 되었습니다. 모든 지점을 하나로 합치는 '완전 풀링'과 각자 따로 추정하는 '풀링 없음' 사이의 원리적인 절충입니다. 통계학에서는 스타인의 역설과 야구 타율 예측 사례[Efron 1975]로 유명한 현상입니다.

**MCMC vs 변분 추론.** NUTS는 발산 0회, $\hat R$ 최대 1.003으로 잘 수렴했습니다. ADVI의 지점별 평균은 NUTS와 비슷했고 이 실행에서는 MSE가 조금 더 낮기까지 했지만(데이터 8개짜리 한 번의 실험이라 우연의 영향이 큽니다), **불확실성은 작게** 잡았습니다. 전체 평균 $\mu$의 사후 표준편차가 NUTS 0.0244 대 ADVI 0.0191입니다. 평균장 변분 추론이 사후분포의 분산을 과소추정하는 전형적인 모습입니다. 의사결정에 불확실성이 중요하다면 이 차이를 꼭 기억하세요.

> 💡 **해 볼 것** — [1]에서 사전분포를 $\mathrm{Beta}(1,1)$ 대신 "과거 버튼들의 클릭률은 대개 5% 근처"라는 $\mathrm{Beta}(5,95)$로 바꿔 보세요. 데이터가 적을 때 결론이 얼마나 달라지나요? [3]에서는 `az.plot_forest(idata, var_names=["p"])`로 지점별 신용구간을 그려 데이터가 적은 지점일수록 구간이 넓은 것을 확인해 보세요.

## 11.8 연구자 노트: 딥러닝 시대의 베이지안 🔴

**베이지안 신경망.** 신경망 가중치에 사전분포를 두고 사후분포를 구하면 예측 불확실성을 얻을 수 있습니다. 가중치마다 평균·분산을 학습하는 변분 방식(Bayes by Backprop)[Blundell 2015], 추론 시에도 드롭아웃을 켜고 여러 번 예측하는 MC 드롭아웃이 근사 베이지안 추론으로 해석된다는 결과[Gal 2016]가 대표적입니다. 다만 수십억 개 모수의 사후분포는 극도로 고차원·다봉이라, 실무에서는 서로 다른 초기화로 학습한 모델 몇 개를 평균하는 **딥 앙상블**[Lakshminarayanan 2017]이 더 간단하면서 불확실성 추정에 강한 기준선으로 자리 잡았습니다.

**맥락 내 학습은 베이지안 추론인가.** 사전학습된 LLM이 프롬프트의 예시 몇 개만 보고 새 과제를 수행하는 맥락 내 학습을, 사전학습 데이터가 정의하는 사전분포 위에서 잠재 '개념'에 대한 암묵적 베이지안 추론으로 설명하는 이론적 관점이 제안되었습니다[Xie 2022]. 9장의 TabPFN도 "사전분포에서 뽑은 합성 과제로 사후 예측 분포를 근사하도록 학습한다"는 같은 철학을 공학적으로 구현한 예입니다.

**확률 프로그래밍.** Stan, PyMC[Abril-Pla 2023], NumPyro처럼 모델을 코드로 쓰면 추론(NUTS, ADVI)을 자동으로 해 주는 **확률 프로그래밍 언어**는 역학(감염병 모델), 계량경제, 스포츠 분석, 마케팅 믹스 모델링 등에서 표준 도구가 되었습니다. 자동 미분이 딥러닝을 대중화했듯, 자동 추론이 베이지안 모델링을 대중화했습니다.

> 🛡 **안전·보안 박스 — 확률은 믿음이지 진실이 아니다**
>
> - **사전분포의 남용**: 사전분포는 결론에 영향을 줍니다. 원하는 결론이 나오도록 사전분포를 고르는 것은 p-해킹의 베이지안판입니다. 사전분포를 분석 전에 정하고 공개하며, 다른 합리적 사전분포에서도 결론이 유지되는지 **민감도 분석**을 하세요.
> - **잘못 지정된 모델의 과신**: 모델 구조가 틀리면 베이지안 사후분포도 틀린 값 주위에 자신 있게 집중할 수 있습니다. 사후 예측 점검(posterior predictive check)으로 모델이 데이터를 재현하는지 확인합니다.
> - **불확실성을 안전장치로**: 예측 불확실성이 클 때 판단을 보류하고 사람에게 넘기는 것은 의료·자율주행·LLM 응답에서 핵심 안전 설계입니다. 단, 변분 근사가 불확실성을 과소추정한다는 점(실습 [3])과 분포 밖 입력에서는 불확실성 추정 자체가 틀릴 수 있다는 점을 함께 고려하세요(65장).

## 정리

- 베이즈 정리: 사후 ∝ 우도 × 사전. 베이지안 학습은 모수의 분포를 구하고 예측을 그 위에서 평균한다. L2·L1 정규화는 정규·라플라스 사전분포의 MAP와 같다.
- 베이즈 네트워크는 DAG로 결합분포를 인수분해한다. 사슬·분기·충돌 패턴과 해명 효과를 이해하자.
- HMM은 은닉 상태의 마르코프 사슬과 방출 확률로 시퀀스를 모델링한다. 순방향(평가), 비터비(해독), 바움–웰치(학습) 모두 $O(TK^2)$ 동적 계획법이다.
- 정확한 추론이 불가능하면 MCMC(정확하지만 느림, NUTS)나 변분 추론(빠르지만 불확실성 과소추정, ELBO 최대화)을 쓴다.
- 계층 모델의 부분 풀링은 데이터가 적은 그룹의 추정을 크게 개선한다.

## 확인 문제

1. (🟢) 일기예보관 비유에서 '사전 믿음', '증거', '갱신된 믿음'을 베이즈 정리의 각 항에 대응시켜라.
2. (🟡) $\mathrm{Beta}(1,1)$ 사전분포에서 10번 중 10번 성공을 관측했다. MLE와 사후 평균을 비교하고, 어느 쪽이 다음 시행 예측으로 합리적인지 논하라.
3. (🟡) 정규분포 사전분포 $\mathcal{N}(0,\tau^2)$를 둔 로지스틱 회귀의 MAP 추정이 L2 정규화 계수 $\lambda=1/\tau^2$인 로지스틱 회귀와 같음을 보여라.
4. (🟡) 그림 11-1에서 '흐림'을 관측하지 않았을 때 스프링클러와 비는 독립인가? 관측하면? 잔디가 젖었다는 것만 관측하면?
5. (🟡) 실습 [2]의 비터비 코드에서 왜 확률 대신 로그 확률을 쓰는가? $T=3000$에서 확률을 그대로 곱하면 어떤 일이 생기는가?
6. (🔴) $\log p(D)=\mathrm{ELBO}+\mathrm{KL}(q\|p(\theta\mid D))$를 유도하고, $\mathrm{KL}(q\|p)$를 최소화하는 $q$가 왜 분산을 과소추정하는 경향이 있는지 설명하라.
7. (🔴) 실습 [3]의 계층 모델을 '풀링 없음'(지점별 독립 Beta(1,1))과 '완전 풀링'(하나의 p) 모델로 바꿔 MSE를 비교하라.

## 참고문헌

- [Bayes 1763] Bayes, T., Price, R. *An Essay towards Solving a Problem in the Doctrine of Chances.* Philosophical Transactions of the Royal Society, 53.
- [Metropolis 1953] Metropolis, N. et al. *Equation of State Calculations by Fast Computing Machines.* Journal of Chemical Physics, 21(6).
- [Kalman 1960] Kalman, R. E. *A New Approach to Linear Filtering and Prediction Problems.* Journal of Basic Engineering, 82(1).
- [Viterbi 1967] Viterbi, A. *Error Bounds for Convolutional Codes and an Asymptotically Optimum Decoding Algorithm.* IEEE Transactions on Information Theory, 13(2).
- [Baum 1970] Baum, L. E., Petrie, T., Soules, G., Weiss, N. *A Maximization Technique Occurring in the Statistical Analysis of Probabilistic Functions of Markov Chains.* Annals of Mathematical Statistics, 41(1).
- [Efron 1975] Efron, B., Morris, C. *Data Analysis Using Stein's Estimator and Its Generalizations.* Journal of the American Statistical Association, 70(350).
- [Geman 1984] Geman, S., Geman, D. *Stochastic Relaxation, Gibbs Distributions, and the Bayesian Restoration of Images.* IEEE TPAMI, 6(6).
- [Pearl 1988] Pearl, J. *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference.* Morgan Kaufmann.
- [Rabiner 1989] Rabiner, L. R. *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition.* Proceedings of the IEEE, 77(2).
- [Jordan 1999] Jordan, M. I., Ghahramani, Z., Jaakkola, T., Saul, L. *An Introduction to Variational Methods for Graphical Models.* Machine Learning, 37.
- [Lafferty 2001] Lafferty, J., McCallum, A., Pereira, F. *Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data.* ICML.
- [Blei 2003] Blei, D., Ng, A., Jordan, M. *Latent Dirichlet Allocation.* JMLR, 3.
- [Hinton 2012] Hinton, G. et al. *Deep Neural Networks for Acoustic Modeling in Speech Recognition.* IEEE Signal Processing Magazine, 29(6).
- [Hoffman 2013] Hoffman, M., Blei, D., Wang, C., Paisley, J. *Stochastic Variational Inference.* JMLR, 14.
- [Kingma 2014] Kingma, D. P., Welling, M. *Auto-Encoding Variational Bayes.* ICLR.
- [Hoffman 2014] Hoffman, M., Gelman, A. *The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo.* JMLR, 15.
- [Blundell 2015] Blundell, C. et al. *Weight Uncertainty in Neural Networks.* ICML.
- [Gal 2016] Gal, Y., Ghahramani, Z. *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* ICML.
- [Kucukelbir 2017] Kucukelbir, A. et al. *Automatic Differentiation Variational Inference.* JMLR, 18.
- [Lakshminarayanan 2017] Lakshminarayanan, B., Pritzel, A., Blundell, C. *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS.
- [Xie 2022] Xie, S. M., Raghunathan, A., Liang, P., Ma, T. *An Explanation of In-context Learning as Implicit Bayesian Inference.* ICLR.
- [Abril-Pla 2023] Abril-Pla, O. et al. *PyMC: A Modern and Comprehensive Probabilistic Programming Framework in Python.* PeerJ Computer Science, 9.
