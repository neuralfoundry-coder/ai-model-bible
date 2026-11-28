# 10장. 비지도 학습 {#ch10}

> **한 줄 요약** — 정답표 없이 데이터만 보고 "비슷한 것끼리 묶고(군집), 중요한 방향만 남기고(차원 축소), 데이터가 어떻게 생겨났는지 추정하는(밀도 추정)" 기술. 오늘날 자기지도 사전학습의 조상이자, 거대한 임베딩 공간을 들여다보는 현미경이다.
>
> 난이도: 🟢 10.1 · 🟡 10.2–10.7 · 🔴 10.8

## 10.1 이름표 없는 사진 정리하기 🟢

휴대폰에 사진이 만 장 쌓였습니다. 누군가 사진마다 "바다", "가족", "음식" 같은 이름표를 붙여 준다면 정리가 쉽겠지만, 그런 사람은 없습니다. 그래도 우리는 사진을 훑어보다 보면 자연스럽게 "아, 이건 다 바다 사진이네", "이건 다 음식이네" 하고 무더기를 만들 수 있습니다. 이름표 없이, 사진끼리 **얼마나 닮았는지**만으로요.

또 친구에게 여행 사진 수백 장을 보여 줄 시간이 없다면, 서로 다른 장면을 대표하는 몇 장만 고르겠지요. 정보를 최대한 남기면서 양을 줄이는 것입니다.

이처럼 정답(레이블) 없이 데이터 자체의 구조를 찾는 것이 **비지도 학습(unsupervised learning)**입니다. 주요 과제는 세 가지입니다.

| 과제 | 질문 | 대표 기법 |
|---|---|---|
| **군집(clustering)** | 어떤 것들이 한 무리인가? | k-means, 계층적 군집, DBSCAN, GMM |
| **차원 축소(dimensionality reduction)** | 적은 수의 축으로 요약하면? | PCA, t-SNE, UMAP, 오토인코더 |
| **밀도 추정(density estimation)** | 이 데이터는 어떤 분포에서 왔나? | GMM, 커널 밀도 추정, 생성 모델(18·54장) |

레이블을 모으는 데 돈과 시간이 드는 현실에서, 레이블 없는 데이터는 사실상 무한합니다. 오늘날의 LLM도 "다음 단어 맞히기"라는, 데이터 스스로 정답을 만드는 **자기지도 학습**으로 사전학습됩니다. 이 장의 고전 기법들은 그 거대한 흐름의 출발점이자, 학습된 임베딩을 분석할 때 지금도 매일 쓰이는 도구입니다.

## 10.2 역사 한눈에 🟡

| 연도 | 사건 |
|---|---|
| 1901 | 피어슨, 점들에 '가장 가깝게 맞는 직선·평면' — PCA의 시초 [Pearson 1901] |
| 1933 | 호텔링, 주성분 분석을 체계화하고 이름 붙임 [Hotelling 1933] |
| 1957 | 벨 연구소 로이드의 양자화 알고리즘(= k-means, 1982년 출판) [Lloyd 1982] |
| 1963 | 워드의 계층적 군집 기준 [Ward 1963] |
| 1967 | 맥퀸이 'k-means'라는 이름을 붙임 [MacQueen 1967] |
| 1977 | 뎀스터·레어드·루빈의 **EM 알고리즘** 일반화 [Dempster 1977] |
| 1996 | 밀도 기반 군집 **DBSCAN** [Ester 1996] |
| 2007 | 초기화를 개선한 **k-means++** [Arthur 2007] |
| 2008 | 반 데르 마텐·힌턴의 **t-SNE** [van der Maaten 2008] |
| 2018 | 매킨스 등의 **UMAP** [McInnes 2018] |

로이드의 알고리즘은 원래 군집이 아니라 **신호 양자화**, 즉 연속 신호를 적은 수의 대표 값으로 바꾸는 통신 문제였습니다. "데이터를 몇 개의 대표로 요약한다"는 같은 아이디어가 지금은 이미지 토크나이저(VQ-VAE의 코드북)나 벡터 데이터베이스의 근사 최근접 이웃 검색(IVF 색인, 곱 양자화)에서 다시 쓰입니다.

## 10.3 k-means: 대표 정하고, 배정하고, 옮기고 🟡

![그림 10-1. k-means의 한 반복. 배정 단계와 갱신 단계를 번갈아 하며 군집 내 제곱거리 합을 줄인다.](figures/01-kmeans-steps.svg)

### 목표와 알고리즘

데이터 $\mathbf{x}_1,\dots,\mathbf{x}_n$을 $k$개 군집으로 나누고 군집 중심 $\boldsymbol\mu_1,\dots,\boldsymbol\mu_k$를 정해 **군집 내 제곱거리 합(inertia)**을 최소화합니다.

$$J = \sum_{i=1}^n \min_{c}\ \|\mathbf{x}_i - \boldsymbol\mu_c\|^2$$

로이드 알고리즘은 두 단계를 반복합니다.

1. **배정(assignment)**: 각 점을 가장 가까운 중심의 군집에 넣는다.
2. **갱신(update)**: 각 중심을 그 군집에 속한 점들의 평균으로 옮긴다.

두 단계 모두 $J$를 줄이거나 그대로 두므로 반드시 수렴합니다. 하지만 수렴점은 **지역 최솟값**일 뿐이고(전역 최적은 NP-난해), 초기 중심에 따라 결과가 달라집니다. 그래서 (1) 이미 뽑힌 중심에서 먼 점일수록 높은 확률로 다음 중심을 뽑는 **k-means++** 초기화와 (2) 여러 번 실행해 $J$가 가장 작은 결과를 쓰는 방법(`n_init=10`)이 표준입니다.

### k를 어떻게 정하나

$J$는 $k$가 늘수록 항상 줄어들기 때문에($k=n$이면 0) $J$ 자체로는 $k$를 고를 수 없습니다. 흔히 쓰는 방법은 다음과 같습니다.

- **팔꿈치(elbow) 방법**: $k$에 따른 $J$ 곡선이 꺾이는 지점. 현실 데이터에서는 꺾임이 모호한 경우가 많다.
- **실루엣 계수(silhouette)**: 각 점에 대해 $s=\frac{b-a}{\max(a,b)}$ ($a$: 같은 군집 내 평균 거리, $b$: 가장 가까운 다른 군집까지의 평균 거리)[Rousseeuw 1987]. 1에 가까울수록 잘 분리됨.
- **정보 기준**: GMM처럼 확률 모델이면 BIC로 고른다(10.5절).
- **용도로 고르기**: 고객을 몇 개 세그먼트로 나눌지는 사실 마케팅팀이 관리할 수 있는 수로 정해지기도 한다.

### k-means의 가정

k-means는 군집이 **비슷한 크기의 둥근 덩어리**라고 암묵적으로 가정합니다. 길쭉하거나, 반달 모양이거나, 크기·밀도가 크게 다른 군집은 잘 못 찾습니다. 또 유클리드 거리를 쓰므로 특성 스케일에 민감해 표준화가 필요합니다.

## 10.4 다른 군집 알고리즘들 🟡

**계층적 군집(hierarchical clustering)**: 처음에 모든 점을 각자의 군집으로 두고, 가장 가까운 두 군집을 반복해서 합칩니다(병합형). '가까움'의 정의(연결 기준)에 따라 결과가 달라집니다. 단일 연결(가장 가까운 점끼리)은 길쭉한 사슬 모양 군집을 찾지만 잡음에 약하고, **워드(Ward) 연결**은 합쳤을 때 분산 증가가 최소인 쌍을 골라 k-means와 비슷한 둥근 군집을 만듭니다. 합쳐지는 과정 전체를 **덴드로그램(dendrogram)** 나무로 그릴 수 있어, 원하는 높이에서 잘라 군집 수를 사후에 정할 수 있다는 장점이 있습니다. 생물학의 유전자 발현 분석에서 특히 많이 쓰였습니다. 비용은 $O(n^2)$ 메모리 이상이라 대규모 데이터에는 어렵습니다.

**DBSCAN**: 반지름 $\varepsilon$ 안에 이웃이 `min_samples`개 이상인 점을 '핵심점'으로 보고, 핵심점끼리 이어진 영역을 군집으로 삼습니다. 어느 군집에도 닿지 않는 점은 **잡음(noise)**으로 남깁니다. 군집 수를 미리 정할 필요가 없고, 임의 모양의 군집을 찾으며, 이상치를 자동으로 걸러 냅니다. 대신 밀도가 서로 다른 군집이 섞여 있으면 하나의 $\varepsilon$으로 다루기 어렵고, 이를 보완한 것이 HDBSCAN입니다.

| 알고리즘 | 군집 수 지정 | 군집 모양 | 이상치 처리 | 규모 |
|---|---|---|---|---|
| k-means | 필요 | 둥근 덩어리 | 없음 | 매우 큼(미니배치) |
| 계층적(Ward) | 사후 선택 | 둥근 덩어리 | 없음 | 중간 |
| DBSCAN / HDBSCAN | 불필요 | 임의 | 잡음 라벨 | 중~큼 |
| GMM | 필요(BIC로 선택) | 타원 | 낮은 확률 | 중간 |

## 10.5 가우시안 혼합 모델과 EM 🟡

k-means는 각 점을 **하나의** 군집에 딱 배정(hard assignment)합니다. 하지만 두 군집 경계에 있는 점은 "60%는 A, 40%는 B"라고 말하는 편이 정직합니다. **가우시안 혼합 모델(GMM)**은 데이터가 $K$개의 정규분포를 섞어서 생성되었다고 가정합니다.

$$p(\mathbf{x}) = \sum_{k=1}^K \pi_k\,\mathcal{N}(\mathbf{x}\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k),\qquad \sum_k\pi_k=1$$

이 모델은 "먼저 확률 $\pi_k$로 군집 $z=k$를 고르고, 그 군집의 정규분포에서 $\mathbf{x}$를 뽑는다"는 **생성 이야기**를 갖습니다. $z$는 관측되지 않는 **잠재 변수(latent variable)**입니다. 잠재 변수가 있으면 우도를 직접 최대화하기 어려워, **EM 알고리즘**을 씁니다.

- **E 단계**: 현재 모수로 각 점이 각 군집에서 왔을 사후 확률, 즉 **책임(responsibility)** $\gamma_{ik}=\frac{\pi_k\mathcal{N}(\mathbf{x}_i\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k)}{\sum_j\pi_j\mathcal{N}(\mathbf{x}_i\mid\boldsymbol\mu_j,\boldsymbol\Sigma_j)}$을 계산한다.
- **M 단계**: 책임을 가중치로 삼아 $\pi_k$, $\boldsymbol\mu_k$, $\boldsymbol\Sigma_k$를 가중 평균·가중 공분산으로 다시 추정한다.

EM은 매 반복 로그 우도를 감소시키지 않음이 보장됩니다. 공분산을 모두 $\sigma^2I$로 고정하고 $\sigma\to0$으로 보내면 책임이 0/1로 굳어 **k-means와 정확히 같아집니다**. k-means는 GMM의 극한인 셈입니다. EM은 11장의 은닉 마르코프 모델(바움–웰치 알고리즘)과 변분 추론의 출발점이기도 합니다.

GMM의 성분 수는 **BIC**(Bayesian Information Criterion) $= -2\log\hat L + p\log n$ ($p$: 모수 개수)로 고를 수 있습니다[Schwarz 1978]. 우도는 높이되 모수가 많으면 벌점을 줍니다. 공분산 형태(`full`, `diag`, `spherical`, `tied`)도 모수 개수를 좌우하는 중요한 선택입니다.

## 10.6 차원 축소: PCA, t-SNE, UMAP 🟡

### PCA: 분산이 가장 큰 방향

**주성분 분석(PCA)**은 데이터의 분산이 가장 큰 방향(제1 주성분), 그와 직교하면서 다음으로 큰 방향(제2 주성분)… 을 차례로 찾습니다. 중심화한 데이터 행렬 $X$의 공분산 $\frac1n X^\top X$의 고유벡터가 주성분이고, 고유값이 그 방향의 분산입니다. 실제 계산은 $X$의 특잇값 분해(SVD) $X=U\Sigma V^\top$로 하며, $V$의 열이 주성분입니다.

두 가지 동치 관점이 있습니다. (1) 투영한 데이터의 **분산 최대화**, (2) 원래 데이터와 투영 후 복원한 데이터 사이의 **복원 오차 최소화**. 두 번째 관점에서 PCA는 "선형 인코더·디코더를 쓰는 오토인코더"이고, 비선형 신경망으로 바꾸면 18장의 오토인코더가 됩니다. 37장의 LoRA가 "가중치 변화는 저랭크"라고 가정하는 것도 같은 저랭크 근사 아이디어입니다.

PCA는 선형이고, 빠르고, 결정적(무작위성 없음)이며, 새 데이터에 바로 적용할 수 있습니다. 고차원 데이터의 잡음 제거, 시각화, 다른 모델 앞의 전처리로 널리 쓰입니다.

### t-SNE: 이웃 관계를 지키는 지도

그러나 손글씨 숫자처럼 데이터가 고차원 공간의 **휘어진 다양체(manifold)** 위에 놓여 있으면, 선형 투영인 PCA 2차원 지도에서는 서로 다른 숫자가 겹쳐 버립니다(그림 10-2 왼쪽). **t-SNE**는 전역 거리 대신 **이웃 관계**를 보존하려고 합니다.

1. 고차원에서 점 $i$ 주변의 이웃 확률 $p_{j|i}\propto\exp(-\|\mathbf{x}_i-\mathbf{x}_j\|^2/2\sigma_i^2)$를 정한다. $\sigma_i$는 **퍼플렉시티(perplexity)**, 즉 '유효 이웃 수' 값에 맞춰 점마다 따로 정한다.
2. 저차원 지도에서는 꼬리가 두꺼운 스튜던트 t 분포로 $q_{ij}\propto(1+\|\mathbf{y}_i-\mathbf{y}_j\|^2)^{-1}$을 정한다.
3. 두 분포의 KL 발산 $\mathrm{KL}(P\|Q)$를 경사하강으로 최소화해 지도 좌표 $\mathbf{y}$를 찾는다.

t 분포의 두꺼운 꼬리는 고차원에서 '중간 거리'인 점들이 2차원에 억지로 들어가며 뭉개지는 **군중 문제(crowding problem)**를 완화해, 군집이 또렷이 분리된 지도를 만듭니다.

### UMAP: 더 빠르고, 전역 구조를 조금 더

**UMAP**은 리만 기하학과 위상수학의 언어로 정식화되었지만, 실용적으로는 "고차원 $k$-최근접 이웃 그래프를 만들고, 그 그래프와 비슷한 저차원 그래프를 힘 기반 배치로 찾는다"고 이해하면 충분합니다. t-SNE보다 대체로 빠르고 대규모 데이터로 잘 확장되며, `transform`으로 새 데이터를 기존 지도에 올릴 수 있습니다. 주요 하이퍼파라미터는 `n_neighbors`(국소 vs 전역 구조의 균형)와 `min_dist`(점들을 얼마나 빽빽이 모을지)입니다.

| | PCA | t-SNE | UMAP |
|---|---|---|---|
| 선형성 | 선형 | 비선형 | 비선형 |
| 보존하는 것 | 전역 분산 | 국소 이웃 | 국소 이웃(+전역 일부) |
| 결정성 | 결정적 | 무작위 시드 의존 | 무작위 시드 의존 |
| 새 데이터 투영 | 즉시 | 기본적으로 불가 | 가능 |
| 축/거리 해석 | 축이 의미 있음 | 군집 간 거리·크기 의미 약함 | 의미 약함 |
| 주 용도 | 전처리·압축·시각화 | 시각화 | 시각화·전처리 |

## 10.7 실습: 손글씨 숫자 임베딩 지도 💻

`code/digits_embedding.py`는 scikit-learn 내장 손글씨 숫자 데이터(8×8 픽셀 = 64차원, 1,797장, 0~9)를 씁니다. MNIST(28×28, 7만 장)의 축소판이라 다운로드 없이 수십 초 안에 실험할 수 있습니다. **레이블은 학습에 쓰지 않고 채점에만** 씁니다. 채점 지표 **ARI**(Adjusted Rand Index)[Hubert 1985]는 군집 결과와 실제 숫자 레이블의 일치도로, 1이면 완벽, 0이면 무작위 수준입니다.

![그림 10-2. 실습 코드가 직접 생성한 지도. 왼쪽 PCA 2차원에서는 숫자들이 겹치지만, 오른쪽 t-SNE에서는 거의 모든 숫자가 섬처럼 분리된다. 레이블 없이 픽셀만으로 만든 지도다.](figures/02-digits-map.svg)

실행은 `python digits_embedding.py <출력.svg>`이며, 실제 출력(경고 제외)은 다음과 같습니다.

```text
데이터 (1797, 64), 클래스 10개

[1] PCA 누적 설명 분산: {2: 0.216, 10: 0.589, 20: 0.793, 30: 0.893, 40: 0.951}
    90% 를 설명하는 주성분 수: 31 / 64

[2] k-means k 선택
  k= 5  관성(inertia)     85100  실루엣 0.103  ARI 0.287
  k= 8  관성(inertia)     75181  실루엣 0.125  ARI 0.412
  k=10  관성(inertia)     69405  실루엣 0.147  ARI 0.468
  k=12  관성(inertia)     65116  실루엣 0.158  ARI 0.547
  k=15  관성(inertia)     60274  실루엣 0.155  ARI 0.553

[3] 같은 k=10 군집, 다른 표현 공간 (ARI: 실제 숫자와의 일치도, 1=완벽, 0=무작위)
  원본 64차원       k-means ARI 0.468  GMM ARI 0.402  (참고: 5-NN 정확도 0.944)
  PCA 10차원      k-means ARI 0.485  GMM ARI 0.543  (참고: 5-NN 정확도 0.896)
  PCA 2차원       k-means ARI 0.326  GMM ARI 0.327  (참고: 5-NN 정확도 0.514)
  t-SNE 2차원     k-means ARI 0.771  GMM ARI 0.836  (참고: 5-NN 정확도 0.954)
  UMAP 2차원      k-means ARI 0.861  GMM ARI 0.798  (참고: 5-NN 정확도 0.957)
  t-SNE 35.3s, UMAP 55.0s

[4] t-SNE 지도 위 다른 군집 알고리즘
  계층적(Ward)  ARI 0.782
  DBSCAN(eps=2.5)  군집 20개, 잡음점 88개, ARI 0.767

[5] GMM 성분 수별 BIC (PCA 10차원, 낮을수록 좋음)
  K= 4  BIC     60730
  K= 8  BIC     56739
  K=10  BIC     56020
  K=12  BIC     54721
  K=16  BIC     55072
  K=20  BIC     56050
```

결과 읽기:

- **[1] PCA.** 2개 주성분은 분산의 21.6%만 설명합니다. 그래서 그림 10-2 왼쪽의 PCA 지도가 뒤엉켜 있습니다. 90%를 설명하려면 64개 중 31개가 필요합니다. 픽셀 데이터의 정보가 소수의 선형 방향에 몰려 있지 않다는 뜻입니다.
- **[2] k 선택의 어려움.** 정답은 10개 숫자지만, 실루엣은 $k=12$에서 가장 높았고 ARI도 $k=10$보다 $k=12,15$가 높습니다. 같은 숫자 안에도 쓰는 방식이 다른 하위 무리(예: 1을 세리프 있이/없이)가 있기 때문입니다. **비지도 지표가 가리키는 '자연스러운' 군집 수가 우리가 생각하는 범주 수와 다를 수 있습니다.** 관성은 예상대로 $k$가 늘수록 단조 감소합니다.
- **[3] 표현이 군집을 좌우한다.** 같은 k-means라도 원본 픽셀 공간에서는 ARI 0.468이지만, t-SNE 지도 위에서는 0.771, UMAP 지도 위에서는 0.861로 뛰어오릅니다. 군집 알고리즘보다 **어떤 공간에서 거리를 재느냐**가 훨씬 중요하다는 것, 이것이 표현 학습(16장)의 핵심 동기입니다. 다만 주의할 점: t-SNE·UMAP은 전체 데이터로 지도를 만든 뒤 5-NN을 교차검증했으므로, 이 정확도는 '지도 위 이웃 구조가 레이블과 얼마나 맞는지'의 참고치일 뿐 엄밀한 일반화 성능이 아닙니다.
- **GMM vs k-means.** 원본 64차원에서는 GMM(공분산 full)이 오히려 낮습니다(0.402). 64×64 공분산 행렬을 군집마다 추정하기에는 데이터가 부족하기 때문입니다. PCA 10차원으로 줄이면 GMM이 0.543으로 k-means를 앞섭니다. 모델이 유연할수록 더 많은 데이터가 필요합니다.
- **[4]** t-SNE 지도 위에서 워드 계층 군집(0.782)은 k-means와 비슷했고, DBSCAN은 군집 수를 미리 정하지 않았더니 20개로 더 잘게 나눴습니다(그림 10-2에서 숫자 1처럼 여러 섬으로 갈라진 숫자들이 따로 잡힘). 88개 점은 어느 섬에도 속하지 않는 잡음으로 표시했습니다.
- **[5] BIC**는 $K=12$에서 최소였습니다. 실루엣과 마찬가지로 10보다 약간 많은 '하위 스타일' 군집을 선호합니다.

> 💡 **해 볼 것** — t-SNE의 `perplexity`를 5와 100으로 바꿔 지도를 비교해 보세요. 작은 값에서는 작은 섬들로 잘게 부서지고, 큰 값에서는 전역 구조가 더 드러납니다. 같은 데이터, 다른 '진실'처럼 보이는 지도가 나온다는 점이 핵심입니다.

## 10.8 연구자 노트: 지도는 영토가 아니다 🔴

**t-SNE·UMAP 해석의 함정.** t-SNE 지도에서 군집의 **크기**, 군집 사이의 **거리**, 지도 위 **밀도**는 원 데이터의 그것을 거의 반영하지 않습니다. 무작위 잡음에서도 그럴듯한 군집이 나타날 수 있습니다[Wattenberg 2016]. 단일세포 유전체학에서 t-SNE·UMAP 지도가 표준 그림이 되면서, 이 지도에서 생물학적 결론을 끌어내는 관행에 대한 비판[Chari 2023]과 하이퍼파라미터·초기화가 결과를 크게 바꾼다는 체계적 분석[Kobak 2019]이 이어졌습니다. 지도는 가설을 **만드는** 도구이지, 검증하는 도구가 아닙니다.

**임베딩 공간의 분석 도구로서.** LLM 시대에 이 장의 기법들은 오히려 더 자주 쓰입니다. 문장 임베딩을 k-means로 묶어 주제를 발견하고(BERTopic 같은 도구는 UMAP + HDBSCAN을 결합), 사전학습 데이터의 중복을 찾아 제거하고(28장), 데이터 혼합 비율을 정하기 위해 도메인을 군집화합니다. 벡터 데이터베이스의 IVF 색인은 k-means 중심으로 공간을 나눠 검색 범위를 줄이고, 곱 양자화(product quantization)는 벡터를 쪼개 각 부분을 k-means 코드북으로 양자화합니다[Jégou 2011].

**비지도 → 자기지도.** 고전 비지도 학습이 '주어진 표현'에서 구조를 찾았다면, 현대 자기지도 학습은 '구조를 잘 드러내는 표현' 자체를 학습합니다. k-means를 신경망 학습 루프 안에 넣은 DeepCluster[Caron 2018], 이미지의 다른 뷰끼리 가깝게 만드는 대조 학습(16장), 다음 토큰 예측이 모두 이 흐름입니다. 실습 [3]에서 본 "좋은 표현 위에서는 단순한 군집도 잘 된다"가 이 연구 방향의 요약입니다.

> 🛡 **안전·보안 박스 — 군집이 만든 '집단'**
>
> - **프로파일링과 차별**: 고객·시민을 군집으로 묶어 각 군집에 다른 대우(가격, 심사, 감시)를 하면, 레이블이 없었을 뿐 사실상 민감 속성으로 집단을 나눈 효과가 날 수 있습니다. 군집 결과에 이름("고위험 집단")을 붙이는 순간 그것은 모델의 '판정'이 됩니다. 군집과 보호 속성 간 상관을 점검하세요(65장).
> - **재식별 위험**: 차원 축소나 군집 결과를 '익명화된 요약'이라 여기고 공개하기 쉽지만, 작은 군집이나 이상치는 특정 개인을 가리킬 수 있습니다. 군집 크기 하한(k-익명성 개념)을 두고, 필요하면 차분 프라이버시를 적용합니다(63장).
> - **이상 탐지의 양면성**: 군집·밀도 기반 이상 탐지는 사기·침입 탐지의 핵심 방어 수단입니다. 반대로 공격자가 '정상 군집' 안에 머물도록 행동을 위장할 수 있으므로, 단일 이상 점수에만 의존하지 말고 규칙·지도 학습 모델과 함께 다층으로 씁니다(73장).

## 정리

- 비지도 학습의 세 과제: 군집, 차원 축소, 밀도 추정.
- k-means는 배정과 평균 갱신을 반복해 군집 내 제곱거리를 줄인다. 지역 최솟값·초기화·둥근 군집 가정에 주의. k는 실루엣·BIC·용도로 정한다.
- GMM은 잠재 변수가 있는 확률 모델이고 EM으로 학습한다. 경계의 점에 '부드러운' 소속을 준다. k-means는 GMM의 극한이다.
- PCA는 분산 최대 방향으로의 선형 투영(SVD). t-SNE·UMAP은 이웃 관계를 보존하는 비선형 지도다.
- 어떤 공간에서 거리를 재느냐가 군집 품질을 좌우한다 → 표현 학습의 동기. t-SNE/UMAP 지도의 거리·크기는 과해석하지 말 것.

## 확인 문제

1. (🟢) 사진 정리 비유에서 '사진끼리 얼마나 닮았는지'는 알고리즘에서 무엇에 해당하는가? 그 정의가 바뀌면 결과는 어떻게 될까?
2. (🟡) k-means의 배정 단계와 갱신 단계가 각각 목적함수 $J$를 증가시키지 않음을 보여라.
3. (🟡) 반달 모양 두 군집(make_moons)에서 k-means와 DBSCAN의 결과가 어떻게 다를지 예측하고 실행으로 확인하라.
4. (🟡) 64차원 데이터에 공분산 `full` GMM을 $K=10$으로 적합할 때 모수 개수를 계산하라. 1,797개 샘플과 비교하면 어떤가?
5. (🟡) 실습 [2]에서 실루엣이 $k=12$를 선호한 이유를 혼동되는 숫자 쌍이나 하위 스타일의 관점에서 설명하라.
6. (🔴) 공분산을 $\sigma^2 I$로 고정한 GMM의 EM이 $\sigma\to0$에서 k-means가 됨을 책임 $\gamma_{ik}$의 극한으로 보여라.
7. (🔴) PCA의 분산 최대화와 복원 오차 최소화가 같은 해를 줌을 증명하라.

## 참고문헌

- [Pearson 1901] Pearson, K. *On Lines and Planes of Closest Fit to Systems of Points in Space.* Philosophical Magazine, 2(11).
- [Hotelling 1933] Hotelling, H. *Analysis of a Complex of Statistical Variables into Principal Components.* Journal of Educational Psychology, 24.
- [Ward 1963] Ward, J. H. *Hierarchical Grouping to Optimize an Objective Function.* Journal of the American Statistical Association, 58(301).
- [MacQueen 1967] MacQueen, J. *Some Methods for Classification and Analysis of Multivariate Observations.* Proc. 5th Berkeley Symposium on Mathematical Statistics and Probability.
- [Dempster 1977] Dempster, A. P., Laird, N. M., Rubin, D. B. *Maximum Likelihood from Incomplete Data via the EM Algorithm.* Journal of the Royal Statistical Society B, 39(1).
- [Schwarz 1978] Schwarz, G. *Estimating the Dimension of a Model.* Annals of Statistics, 6(2).
- [Lloyd 1982] Lloyd, S. P. *Least Squares Quantization in PCM.* IEEE Transactions on Information Theory, 28(2). (1957년 벨 연구소 내부 보고)
- [Hubert 1985] Hubert, L., Arabie, P. *Comparing Partitions.* Journal of Classification, 2.
- [Rousseeuw 1987] Rousseeuw, P. J. *Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis.* Journal of Computational and Applied Mathematics, 20.
- [Ester 1996] Ester, M., Kriegel, H.-P., Sander, J., Xu, X. *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise.* KDD.
- [Arthur 2007] Arthur, D., Vassilvitskii, S. *k-means++: The Advantages of Careful Seeding.* SODA.
- [van der Maaten 2008] van der Maaten, L., Hinton, G. *Visualizing Data using t-SNE.* JMLR, 9.
- [Jégou 2011] Jégou, H., Douze, M., Schmid, C. *Product Quantization for Nearest Neighbor Search.* IEEE TPAMI, 33(1).
- [Wattenberg 2016] Wattenberg, M., Viégas, F., Johnson, I. *How to Use t-SNE Effectively.* Distill.
- [Caron 2018] Caron, M. et al. *Deep Clustering for Unsupervised Learning of Visual Features.* ECCV.
- [McInnes 2018] McInnes, L., Healy, J., Melville, J. *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.* arXiv:1802.03426.
- [Kobak 2019] Kobak, D., Berens, P. *The Art of Using t-SNE for Single-Cell Transcriptomics.* Nature Communications, 10.
- [Chari 2023] Chari, T., Pachter, L. *The Specious Art of Single-Cell Genomics.* PLOS Computational Biology, 19(8).
