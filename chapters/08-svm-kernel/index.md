# 8장. 서포트 벡터 머신과 커널 {#ch8}

> **한 줄 요약** — 두 집단 사이에 '가장 넓은 도로'를 내고 그 한가운데에 경계를 긋는다. 직선으로 안 되면 데이터를 더 높은 차원으로 들어 올리되, 실제로 들어 올리지는 않고 내적만 바꿔 치기하는 '커널 트릭'을 쓴다.
>
> 난이도: 🟢 8.1 · 🟡 8.2–8.6 · 🔴 8.7

## 8.1 두 마을 사이에 도로 내기 🟢

강 양쪽에 두 마을이 있고, 그 사이에 경계 도로를 하나 내야 한다고 해 봅시다. 도로가 한쪽 마을 집에 바짝 붙어 있으면, 그 마을에 집이 하나만 더 지어져도 도로를 옮겨야 합니다. 가장 안전한 방법은 **양쪽 마을에서 가능한 한 멀리**, 즉 도로 폭을 최대로 넓혀 그 중앙선을 경계로 삼는 것입니다.

재미있는 점은 이 도로의 위치를 정하는 데 모든 집이 필요하지 않다는 것입니다. 도로 가장자리에 딱 붙은 몇 채의 집만이 도로 위치를 결정합니다. 마을 안쪽 깊숙한 집들은 없어도 도로는 그대로입니다. 이렇게 경계를 "받치고 있는" 집들을 **서포트 벡터(support vector)**라고 부르고, 이 원리로 분류하는 기계가 **서포트 벡터 머신(SVM)**입니다.

그런데 마을이 강 양쪽이 아니라 '가운데 마을을 다른 마을이 둥글게 둘러싼' 모양이면 어떨까요? 직선 도로로는 절대 나눌 수 없습니다. 이때 SVM은 기발한 일을 합니다. 땅을 3차원으로 접어서, 가운데 마을은 골짜기로, 바깥 마을은 언덕 위로 올려 버리는 겁니다. 그러면 평평한 판 하나로 둘을 가를 수 있습니다. 이것이 이 장의 두 번째 주인공 **커널 트릭(kernel trick)**입니다.

## 8.2 역사: 통계적 학습 이론의 승리 🟡

SVM은 블라디미르 바프니크(Vladimir Vapnik)의 이름과 떼려야 뗄 수 없습니다. 소련 시절 바프니크와 체르보넨키스는 1960년대부터 "학습 기계가 처음 보는 데이터에서도 잘 맞으려면 무엇이 필요한가"라는 질문을 수학적으로 다뤘고, 이것이 **VC 이론**(Vapnik–Chervonenkis theory)입니다[Vapnik 1971]. 1963년에는 이미 최대 마진 선형 분류기의 원형인 'generalized portrait' 방법을 제안했습니다.

| 연도 | 사건 |
|---|---|
| 1909 | 머서(Mercer)의 정리 — 어떤 함수가 '어떤 공간의 내적'으로 표현될 조건 [Mercer 1909] |
| 1964 | 아이제르만 등의 '포텐셜 함수' 방법 — 커널을 패턴 인식에 처음 사용 [Aizerman 1964] |
| 1971 | VC 차원과 균등 수렴 이론 [Vapnik 1971] |
| 1992 | 보저·가이온·바프니크, 최대 마진 분류기에 커널 트릭 결합 [Boser 1992] |
| 1995 | 코르테스·바프니크, 소프트 마진 "Support-Vector Networks" [Cortes 1995] |
| 1998 | 플랫의 SMO 알고리즘 — 대규모 학습을 실용화 [Platt 1998] |
| 1998 | 커널 PCA, 텍스트 분류 SVM 등 커널 방법의 전성기 [Schölkopf 1998; Joachims 1998] |
| 2000s | LIBSVM 보급 [Chang 2011], 생물정보학·문서 분류·필기 인식에서 표준 도구 |

1990년대 중반부터 2010년 무렵까지 SVM은 "블랙박스 신경망과 달리 이론적 보장이 있고, 볼록 최적화라 항상 같은 답이 나온다"는 장점으로 머신러닝의 주류가 됩니다. 당시 신경망은 지역 최소점, 하이퍼파라미터 민감성 때문에 기피되기도 했습니다. 이 판도가 뒤집힌 것은 2012년 AlexNet 이후, 데이터와 GPU가 충분해지면서 '표현을 데이터에서 배우는' 딥러닝이 '표현을 사람이 커널로 고르는' SVM을 앞서면서입니다(14장). 그래도 SVM이 남긴 마진, 정규화, 볼록 쌍대성, 커널이라는 개념은 현대 이론 곳곳에 살아 있습니다.

## 8.3 하드 마진 SVM: 가장 넓은 도로 🟡

![그림 8-1. 최대 마진 분류. 결정 경계(초록)는 두 마진 경계(보라 점선)의 한가운데이고, 마진 위의 서포트 벡터만이 경계를 결정한다.](figures/01-margin.svg)

7장의 퍼셉트론은 선형 분리 가능한 데이터에서 **아무** 분리 초평면이나 찾았습니다. SVM은 그중 **마진이 최대인** 하나를 고릅니다.

레이블 $y_i\in\{-1,+1\}$, 결정 함수 $f(\mathbf{x})=\mathbf{w}\cdot\mathbf{x}+b$에 대해, $\mathbf{w}$와 $b$의 크기를 함께 조정해도 경계는 변하지 않으므로 "가장 가까운 점에서 $|f|=1$"이 되도록 크기를 고정합니다. 그러면 두 마진 경계 $f=\pm1$ 사이의 거리는 $2/\|\mathbf{w}\|$입니다. 마진 최대화는 $\|\mathbf{w}\|$ 최소화와 같으므로

$$\min_{\mathbf{w},b}\ \frac12\|\mathbf{w}\|^2 \quad\text{s.t.}\quad y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge 1\ \ (\forall i)$$

이차 목적함수에 선형 제약, 즉 **볼록 이차 계획(QP)** 문제입니다. 해가 유일하게 존재하고, 어떤 알고리즘으로 풀어도 같은 답이 나옵니다.

왜 넓은 마진이 좋을까요? 직관적으로 테스트 점이 학습 점 근처에 조금 흔들려 나타나도 경계를 넘지 않기 때문입니다. 이론적으로는, 마진 $\gamma$로 분리된 반지름 $R$ 공 안의 데이터에 대해 선형 분류기의 유효 복잡도가 $\min(d, R^2/\gamma^2)$ 정도로 묶인다는 결과가 있습니다. 차원 $d$가 아무리 커도 마진이 크면 과적합 위험이 작다는 뜻이고, 7장 노비코프 정리의 $(R/\gamma)^2$와 같은 모양입니다. 이 성질이 바로 무한 차원 특성 공간을 쓰는 커널 SVM이 과적합하지 않을 수 있는 근거입니다.

## 8.4 소프트 마진: 몇 채는 도로 위에 있어도 된다 🟡

현실 데이터는 잡음이 있어 완벽히 분리되지 않습니다. 코르테스와 바프니크(1995)는 **여유 변수(slack)** $\xi_i\ge0$를 도입해 제약 위반을 허용하되 벌점을 줍니다.

$$\min_{\mathbf{w},b,\xi}\ \frac12\|\mathbf{w}\|^2 + C\sum_i \xi_i \quad\text{s.t.}\quad y_i(\mathbf{w}\cdot\mathbf{x}_i+b)\ge 1-\xi_i,\ \ \xi_i\ge0$$

최적에서 $\xi_i=\max(0, 1-y_if(\mathbf{x}_i))$이므로 이는 다음과 같습니다.

$$\min_{\mathbf{w},b}\ \underbrace{\sum_i \max\big(0,\,1-y_i f(\mathbf{x}_i)\big)}_{\text{힌지 손실}} + \frac{1}{2C}\|\mathbf{w}\|^2$$

즉 SVM은 **힌지 손실 + L2 정규화**입니다. 7장의 로지스틱 회귀는 **로지스틱 손실 + L2 정규화**였지요. 두 손실을 $m=yf(\mathbf{x})$(마진)의 함수로 그리면 모양이 비슷한데, 결정적 차이는 힌지 손실이 $m\ge1$에서 **정확히 0**이라는 점입니다. 충분히 잘 맞힌 점은 해에 아무 영향을 주지 않으니 해가 서포트 벡터만으로 결정되는 '희소성'이 생깁니다. 반대로 로지스틱 손실은 모든 점이 조금씩 기여하며, 그 대가로 확률을 줍니다.

| 손실 | 식 ($m=yf$) | 성질 |
|---|---|---|
| 0-1 손실 | $\mathbb{1}[m\le0]$ | 진짜 목표, 하지만 미분 불가·비볼록 |
| 퍼셉트론 | $\max(0,-m)$ | 마진 요구 없음 |
| 힌지 (SVM) | $\max(0,1-m)$ | 마진 1 요구, 희소한 해 |
| 로지스틱 | $\log(1+e^{-m})$ | 매끄러움, 확률 출력 |
| 제곱 힌지 | $\max(0,1-m)^2$ | 매끄러움, LinearSVC 기본값 |

하이퍼파라미터 $C$는 "도로 위에 집이 있는 것을 얼마나 싫어하는가"입니다. $C$가 크면 오분류를 강하게 벌해 좁은 마진으로 학습 데이터에 맞추고(과적합 위험), 작으면 넓은 마진을 위해 일부 오분류를 감수합니다(과소적합 위험). 실습 [1]에서 $C=0.01$일 때 마진 폭이 5.53으로 넓어지고 서포트 벡터가 22개로 늘어나는 것을 확인합니다.

## 8.5 쌍대 문제와 커널 트릭 🟡

### 쌍대 형태

라그랑주 승수 $\alpha_i\ge0$를 도입해 위 문제를 쌍대(dual)로 바꾸면 다음을 얻습니다.

$$\max_{\boldsymbol\alpha}\ \sum_i\alpha_i - \frac12\sum_{i,j}\alpha_i\alpha_j y_iy_j\,(\mathbf{x}_i\cdot\mathbf{x}_j)\quad\text{s.t.}\quad 0\le\alpha_i\le C,\ \ \sum_i\alpha_iy_i=0$$

그리고 해는 $\mathbf{w}=\sum_i\alpha_iy_i\mathbf{x}_i$, 결정 함수는

$$f(\mathbf{x}) = \sum_i \alpha_i y_i\,(\mathbf{x}_i\cdot\mathbf{x}) + b$$

입니다. KKT 조건에 따라 마진 밖에 있는 점은 $\alpha_i=0$이고, $\alpha_i>0$인 점이 서포트 벡터입니다. 여기서 핵심 관찰: **데이터는 오직 내적 $\mathbf{x}_i\cdot\mathbf{x}_j$ 형태로만 등장합니다.**

### 내적만 바꾸면 된다

입력을 특성 사상 $\phi$로 고차원에 보낸 뒤 선형 SVM을 쓰고 싶다고 합시다. 쌍대 문제에 필요한 것은 $\phi(\mathbf{x}_i)\cdot\phi(\mathbf{x}_j)$뿐입니다. 만약 이 값을 $\phi$를 거치지 않고 원래 공간에서 바로 계산하는 함수 $K(\mathbf{x},\mathbf{z})=\phi(\mathbf{x})\cdot\phi(\mathbf{z})$가 있다면, 고차원(심지어 무한 차원) 공간을 실제로 만들 필요가 없습니다. 이것이 **커널 트릭**입니다.

예를 들어 2차원에서 $K(\mathbf{x},\mathbf{z})=(\mathbf{x}\cdot\mathbf{z})^2$을 전개하면

$$(x_1z_1+x_2z_2)^2 = x_1^2z_1^2 + 2x_1x_2z_1z_2 + x_2^2z_2^2 = \phi(\mathbf{x})\cdot\phi(\mathbf{z}),\quad \phi(\mathbf{x})=(x_1^2,\ \sqrt2x_1x_2,\ x_2^2)$$

곱셈 몇 번으로 3차원 특성 공간의 내적을 계산했습니다. 차수 $p$, 입력 차원 $d$의 다항식 커널은 $O(d^p)$차원 특성 공간을 $O(d)$ 비용으로 다룹니다.

![그림 8-2. 동심원 데이터에 $r^2=x_1^2+x_2^2$ 축을 추가하면 평면 하나로 분리된다. 커널 SVM은 이런 사상을 명시적으로 계산하지 않고 내적만으로 같은 효과를 낸다.](figures/02-kernel-lift.svg)

### 자주 쓰는 커널

| 커널 | 식 | 특성 공간 | 하이퍼파라미터 |
|---|---|---|---|
| 선형 | $\mathbf{x}\cdot\mathbf{z}$ | 원래 공간 | $C$ |
| 다항식 | $(\gamma\,\mathbf{x}\cdot\mathbf{z}+c_0)^p$ | 차수 $\le p$ 단항식 | $p, c_0, \gamma$ |
| RBF(가우시안) | $\exp(-\gamma\|\mathbf{x}-\mathbf{z}\|^2)$ | 무한 차원 | $\gamma$ |
| 시그모이드 | $\tanh(\gamma\,\mathbf{x}\cdot\mathbf{z}+c_0)$ | (항상 유효한 커널은 아님) | $\gamma, c_0$ |
| 문자열·그래프 커널 | 공통 부분열·부분그래프 수 | 구조 데이터 | 문제별 |

어떤 함수가 유효한 커널이려면 임의의 점 집합에서 만든 **그람 행렬(Gram matrix)** $K_{ij}=K(\mathbf{x}_i,\mathbf{x}_j)$가 항상 양의 준정부호여야 합니다(머서 조건). 유효한 커널끼리의 합, 양수배, 곱도 유효한 커널이어서 문제에 맞게 조립할 수 있습니다. 단백질 서열이나 화학 분자처럼 벡터가 아닌 데이터에 SVM이 널리 쓰인 것은 이 '내적만 정의하면 된다'는 유연성 덕분입니다.

### RBF 커널과 $\gamma$

RBF 커널의 결정 함수 $f(\mathbf{x})=\sum_i\alpha_iy_i\exp(-\gamma\|\mathbf{x}_i-\mathbf{x}\|^2)+b$는 각 서포트 벡터에 종 모양 '언덕'을 하나씩 세우고 합친 것입니다. $\gamma$는 언덕의 폭을 정합니다($1/\sqrt{\gamma}$에 비례). $\gamma$가 크면 언덕이 뾰족해 각 학습 점 주변만 기억하는 과적합 모델(극단적으로는 최근접 이웃 암기)이 되고, 작으면 언덕이 넓어 거의 선형에 가까워집니다. 실무에서는 $C$와 $\gamma$를 로그 격자(0.001, 0.01, …)에서 교차검증으로 함께 고릅니다. scikit-learn의 기본값 `gamma="scale"`은 $1/(d\cdot\mathrm{Var}(X))$로, 특성 표준화와 함께 쓰면 무난한 출발점입니다.

### 계산 비용과 확장

커널 SVM의 학습은 그람 행렬 때문에 샘플 수 $n$에 대해 대략 $O(n^2)$~$O(n^3)$입니다. 플랫의 **SMO**(Sequential Minimal Optimization)는 한 번에 $\alpha$ 두 개만 해석적으로 갱신해 이 문제를 크게 완화했고, LIBSVM의 기반이 되었습니다. 그래도 수십만 샘플을 넘으면 부담이 커서, 대규모 데이터에는 선형 SVM 전용 솔버(LIBLINEAR)나 커널을 무작위 특성으로 근사하는 **랜덤 푸리에 특성**[Rahimi 2007], 니스트룀(Nyström) 근사를 씁니다. 예측 시간도 서포트 벡터 수에 비례하므로, 서포트 벡터가 많은 모델은 서빙 비용이 큽니다.

### 그 밖의 SVM 가족

- **SVR**(서포트 벡터 회귀): 오차가 $\epsilon$ 이내면 벌점 0인 '$\epsilon$-튜브'를 쓰는 회귀.
- **One-class SVM**: 정상 데이터만으로 경계를 학습해 이상 탐지에 사용[Schölkopf 2001].
- **다중 클래스**: 기본 SVM은 이진 분류이므로 일대일(OvO, scikit-learn `SVC` 기본) 또는 일대다(OvR)로 확장합니다.
- **확률 출력**: SVM 점수는 확률이 아니므로 필요하면 플랫 스케일링(`probability=True`, 내부적으로 교차검증 비용 발생)을 씁니다.

## 8.6 실습: scikit-learn으로 마진과 커널 체험 💻

`code/svm_kernels.py`는 합성 데이터와 scikit-learn 내장 손글씨 숫자(digits, 8×8 픽셀 1,797장) 데이터를 사용합니다. 전체가 CPU에서 10초 남짓에 끝납니다. 실제 실행 결과입니다.

```text
[1] 선형 분리 가능한 점 60개, C에 따른 마진 변화
  C=0.01   마진 폭 2/||w|| = 5.534  서포트 벡터 22개  학습 정확도 1.000
  C=1      마진 폭 2/||w|| = 1.909  서포트 벡터  3개  학습 정확도 1.000
  C=100    마진 폭 2/||w|| = 1.909  서포트 벡터  3개  학습 정확도 1.000

[2] 비선형 데이터에서 커널 비교 (테스트 정확도)
                 linear  poly(d=2)  poly(d=3)        rbf
  circles         0.517      1.000      1.000      1.000
  moons           0.908      0.917      0.942      0.950

[3] 동심원 학습 정확도: 2D 선형 0.497 → (x1, x2, x1²+x2²) 3D 선형 1.000

[4] moons(noise=0.3) RBF: 학습/테스트 정확도, 서포트 벡터 수
  gamma=0.1   C=0.1   train 0.825  test 0.835  SV 148
  gamma=0.1   C=10    train 0.875  test 0.850  SV  68
  gamma=1     C=0.1   train 0.875  test 0.845  SV 116
  gamma=1     C=10    train 0.935  test 0.885  SV  46
  gamma=10    C=0.1   train 0.905  test 0.780  SV 180
  gamma=10    C=10    train 0.955  test 0.830  SV  87
  gamma=100   C=0.1   train 0.560  test 0.440  SV 194
  gamma=100   C=10    train 0.990  test 0.715  SV 184

[5] digits RBF-SVM 최적 {'svc__C': 10, 'svc__gamma': 0.01}  CV 0.9829  테스트 0.9800  (5.6s)
    비교: LinearSVC 테스트 0.9667 | 로지스틱 회귀 테스트 0.9689
    서포트 벡터 619개 / 학습 샘플 1347개
```

결과 읽기:

- **[1] $C$와 마진.** 데이터가 분리 가능하므로 $C=1$과 $C=100$은 사실상 하드 마진 해와 같습니다. 서포트 벡터 3개만으로 경계가 정해지고 마진 폭은 1.909입니다. $C=0.01$로 낮추면 몇몇 점이 마진 안으로 들어오는 것을 허용하는 대신 마진이 5.534로 세 배 가까이 넓어지고, 마진 안에 들어온 점들이 모두 서포트 벡터(22개)가 됩니다. 학습 정확도는 여전히 1.0입니다. 마진 '안'에 있다고 오분류는 아닙니다.
- **[2] 커널 선택.** 동심원에서 선형 커널은 0.517로 동전 던지기 수준이지만, 2차 다항식 커널은 정확히 1.000입니다. 2차 다항식의 특성 공간이 $x_1^2+x_2^2$를 포함하기 때문입니다. 반달(moons)처럼 경계가 복잡한 경우에는 RBF가 가장 좋았습니다.
- **[3] 명시적 사상.** 그림 8-2를 그대로 코드로 옮겼습니다. $r^2$ 특성 하나만 붙이면 '선형' SVM도 학습 정확도 1.000. 커널 트릭은 이 일을 특성을 만들지 않고 해 줍니다.
- **[4] $\gamma$와 과적합.** $\gamma=1, C=10$이 테스트 0.885로 가장 좋았습니다. $\gamma=100, C=10$은 학습 0.990인데 테스트 0.715로 전형적인 과적합입니다. 서포트 벡터도 200개 중 184개라, 모델이 사실상 학습 데이터를 통째로 외우고 있다는 신호입니다. 반대로 $\gamma=100, C=0.1$은 언덕이 너무 좁은데 $C$까지 작아 학습 정확도조차 0.560입니다. **서포트 벡터 비율은 과적합의 간단한 진단 지표**입니다.
- **[5] 실전형 파이프라인.** 표준화 + RBF-SVM + 5겹 교차검증 격자 탐색으로 테스트 0.980을 얻었습니다. 같은 데이터에서 선형 모델(LinearSVC 0.967, 로지스틱 회귀 0.969)보다 1%p 남짓 높습니다. 학습 샘플의 약 46%(619/1347)가 서포트 벡터인 것은 10클래스를 일대일 방식 45개 이진 분류기로 풀면서 여러 경계에 걸친 점이 많기 때문입니다.

> 💡 **실무 체크리스트** — (1) 특성은 반드시 표준화한다(RBF는 거리 기반이라 단위에 민감). (2) 특성이 아주 많고(텍스트 등) 샘플도 많으면 선형 커널부터. (3) 특성이 적고 샘플이 수만 개 이하면 RBF + $(C,\gamma)$ 격자 탐색. (4) 샘플이 수십만 이상이면 커널 근사나 다른 모델(9장 부스팅)을 고려한다.

## 8.7 연구자 노트: 커널은 딥러닝 이론으로 돌아왔다 🔴

**표현자 정리(representer theorem).** 정규화 항이 $\|f\|_{\mathcal{H}}$의 증가 함수이면, 재생 커널 힐베르트 공간(RKHS) $\mathcal{H}$에서의 정규화 위험 최소해는 항상 $f(\mathbf{x})=\sum_i\alpha_iK(\mathbf{x}_i,\mathbf{x})$ 꼴입니다[Schölkopf 2001b]. SVM뿐 아니라 커널 릿지 회귀, 가우시안 과정(11장)의 사후 평균이 모두 이 형태인 이유입니다.

**신경 탄젠트 커널(NTK).** 폭이 무한대로 커지는 신경망을 적절히 초기화해 경사하강으로 학습하면, 학습 동역학이 고정된 커널 $\Theta(\mathbf{x},\mathbf{z})=\nabla_\theta f(\mathbf{x})\cdot\nabla_\theta f(\mathbf{z})$를 쓰는 커널 회귀와 같아진다는 결과가 나왔습니다[Jacot 2018]. 이 '게으른(lazy) 학습' 영역에서는 신경망이 커널 방법이 됩니다. 다만 실제 성능이 좋은 유한 폭 신경망은 학습 중 특성 자체가 변하는 '특성 학습(feature learning)' 영역에서 작동하며, 커널 근사가 놓치는 부분이 바로 딥러닝의 힘이라는 관점이 우세합니다.

**어텐션은 커널 평활기다.** 트랜스포머의 어텐션 $\sum_j \frac{\exp(\mathbf{q}\cdot\mathbf{k}_j)}{\sum_l\exp(\mathbf{q}\cdot\mathbf{k}_l)}\mathbf{v}_j$는 지수 커널을 가중치로 쓰는 나다라야–왓슨 커널 회귀로 볼 수 있습니다[Tsai 2019]. 이 관점에서 소프트맥스 커널을 랜덤 특성으로 근사해 선형 시간 어텐션을 만든 것이 Performer입니다[Choromanski 2021]. 2007년 랜덤 푸리에 특성 아이디어가 14년 뒤 효율적 트랜스포머로 되살아난 셈입니다(27장).

**SVM은 지금 어디에?** 대형 표 데이터에서는 그래디언트 부스팅(9장)이, 지각 데이터에서는 딥러닝이 SVM을 대체했습니다. 그러나 샘플이 수백~수천 개뿐인 과학 데이터(분광·유전체), 사전학습 임베딩 위의 소규모 분류기, 이상 탐지(One-class SVM)에서는 여전히 견고한 기준선입니다.

> 🛡 **안전·보안 박스 — 경계를 받치는 소수의 점**
>
> - **데이터 오염(poisoning)**: SVM의 경계는 소수의 서포트 벡터에 의존하므로, 공격자가 학습 데이터에 잘 고른 점 몇 개를 섞어 넣으면 경계를 크게 움직일 수 있음이 일찍이 보고되었습니다[Biggio 2012]. 방어 측은 학습 데이터 출처 관리, 이상치 탐지, 서포트 벡터로 선택된 점의 수동 검토를 고려합니다(62장).
> - **회피(evasion)**: 스팸·악성코드 탐지용 SVM은 공격자가 특징을 조금씩 바꿔 경계를 넘는 회피 공격의 초기 연구 대상이었습니다. 마진이 넓을수록, 그리고 공격자가 바꾸기 어려운 특징을 쓸수록 강건합니다.
> - **서포트 벡터 = 학습 데이터 원본**: 커널 SVM 모델 파일에는 서포트 벡터, 즉 학습 샘플 원본이 그대로 저장됩니다. 개인정보가 담긴 데이터로 학습한 모델을 배포하면 데이터를 배포하는 것과 같습니다. 배포 전 이 점을 반드시 검토하세요.

## 정리

- SVM은 마진 $2/\|\mathbf{w}\|$를 최대화하는 선형 분류기이며, 볼록 QP라서 해가 유일하다.
- 소프트 마진 SVM = 힌지 손실 + L2 정규화. $C$는 오분류 벌점의 세기다.
- 쌍대 문제에서 데이터는 내적으로만 등장하므로, 내적을 커널 $K$로 바꾸면 고차원 특성 공간의 선형 분류기를 얻는다(커널 트릭).
- RBF 커널은 무한 차원 특성 공간에 해당하며, $\gamma$가 크면 과적합, 작으면 과소적합한다. 서포트 벡터 비율은 유용한 진단 지표다.
- 커널 관점은 NTK, 어텐션의 커널 해석, 랜덤 특성 어텐션 등 현대 딥러닝 이론으로 이어진다.

## 확인 문제

1. (🟢) 도로 비유에서 '마을 안쪽 깊숙한 집'은 쌍대 변수 $\alpha_i$가 얼마인 점에 해당하는가?
2. (🟡) 결정 함수를 $f=\pm1$로 정규화했을 때 두 마진 경계 사이 거리가 $2/\|\mathbf{w}\|$임을 보여라.
3. (🟡) $K(\mathbf{x},\mathbf{z})=(\mathbf{x}\cdot\mathbf{z}+1)^2$ ($d=2$)에 해당하는 특성 사상 $\phi$를 구하라. 몇 차원인가?
4. (🟡) 실습 [4]에서 $\gamma=100, C=0.1$일 때 학습 정확도가 낮은 이유를 RBF 결정 함수의 모양으로 설명하라.
5. (🔴) 소프트 마진 SVM의 쌍대 문제를 라그랑주 함수로부터 유도하고, $0\le\alpha_i\le C$ 상자 제약이 어디서 나오는지 설명하라.
6. (🔴) RBF 커널이 무한 차원 특성 공간에 해당함을 $\exp(2\gamma\,\mathbf{x}\cdot\mathbf{z})$의 테일러 전개로 보여라.

## 참고문헌

- [Mercer 1909] Mercer, J. *Functions of Positive and Negative Type, and their Connection with the Theory of Integral Equations.* Philosophical Transactions of the Royal Society A, 209.
- [Aizerman 1964] Aizerman, M. A., Braverman, E. M., Rozonoer, L. I. *Theoretical Foundations of the Potential Function Method in Pattern Recognition Learning.* Automation and Remote Control, 25.
- [Vapnik 1971] Vapnik, V. N., Chervonenkis, A. Ya. *On the Uniform Convergence of Relative Frequencies of Events to Their Probabilities.* Theory of Probability and Its Applications, 16(2).
- [Boser 1992] Boser, B. E., Guyon, I. M., Vapnik, V. N. *A Training Algorithm for Optimal Margin Classifiers.* COLT.
- [Cortes 1995] Cortes, C., Vapnik, V. *Support-Vector Networks.* Machine Learning, 20(3).
- [Platt 1998] Platt, J. *Sequential Minimal Optimization: A Fast Algorithm for Training Support Vector Machines.* Microsoft Research Technical Report MSR-TR-98-14.
- [Joachims 1998] Joachims, T. *Text Categorization with Support Vector Machines: Learning with Many Relevant Features.* ECML.
- [Schölkopf 1998] Schölkopf, B., Smola, A., Müller, K.-R. *Nonlinear Component Analysis as a Kernel Eigenvalue Problem.* Neural Computation, 10(5).
- [Schölkopf 2001] Schölkopf, B. et al. *Estimating the Support of a High-Dimensional Distribution.* Neural Computation, 13(7).
- [Schölkopf 2001b] Schölkopf, B., Herbrich, R., Smola, A. *A Generalized Representer Theorem.* COLT.
- [Rahimi 2007] Rahimi, A., Recht, B. *Random Features for Large-Scale Kernel Machines.* NeurIPS.
- [Chang 2011] Chang, C.-C., Lin, C.-J. *LIBSVM: A Library for Support Vector Machines.* ACM TIST, 2(3).
- [Biggio 2012] Biggio, B., Nelson, B., Laskov, P. *Poisoning Attacks against Support Vector Machines.* ICML.
- [Jacot 2018] Jacot, A., Gabriel, F., Hongler, C. *Neural Tangent Kernel: Convergence and Generalization in Neural Networks.* NeurIPS.
- [Tsai 2019] Tsai, Y.-H. H. et al. *Transformer Dissection: A Unified Understanding of Transformer's Attention via the Lens of Kernel.* EMNLP.
- [Choromanski 2021] Choromanski, K. et al. *Rethinking Attention with Performers.* ICLR.
