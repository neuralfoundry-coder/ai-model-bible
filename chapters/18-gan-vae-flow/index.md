# 18장. GAN·VAE·흐름 모델 {#ch18}

> **한 줄 요약** — 생성 모델은 데이터가 태어난 확률 분포를 흉내 내 새로운 샘플을 만든다. GAN은 위조범과 감별사의 경쟁으로, VAE는 압축과 복원으로, 흐름 모델은 되돌릴 수 있는 변환으로 그 분포를 배운다. 세 가족의 장단점이 오늘날 확산 모델로 이어지는 길을 닦았다.
>
> 난이도: 🟢 18.1 · 🟡 18.2–18.6 · 🔴 18.7

## 18.1 위조지폐범과 감별사 🟢

어느 마을에 위조지폐범과 은행 감별사가 있습니다. 처음 위조범의 솜씨는 형편없어서 크레파스로 그린 지폐를 내밉니다. 감별사는 한눈에 가짜를 알아봅니다. 위조범은 "색이 틀렸구나" 하고 다음엔 색을 맞춥니다. 감별사는 이번엔 "숫자 글꼴이 이상하다"며 다시 잡아냅니다. 위조범은 글꼴을 고칩니다. 이 경쟁이 수천 번 반복되면 위조범의 지폐는 진짜와 구별할 수 없을 만큼 정교해지고, 감별사는 결국 "반반 확률로 찍는" 수밖에 없게 됩니다.

2014년 이언 굿펠로(Ian Goodfellow)가 제안한 **생성적 적대 신경망(GAN, generative adversarial network)** [Goodfellow 2014]이 바로 이 이야기입니다. 위조범은 **생성자(generator)** 신경망, 감별사는 **판별자(discriminator)** 신경망입니다. 놀라운 점은 위조범이 진짜 지폐를 직접 본 적이 없다는 것입니다. 위조범은 오직 감별사의 반응, 즉 "어디가 티 났는지"를 알려 주는 **기울기**만 보고 실력을 키웁니다.

이 장에서는 GAN과 함께 생성 모델의 다른 두 가족, **변분 오토인코더(VAE)** 와 **정규화 흐름(normalizing flow)** 을 다룹니다. 세 가족은 "데이터의 확률 분포 $p(x)$를 어떻게 다루느냐"에서 서로 다른 길을 택했습니다.

## 18.2 생성 모델이란 무엇인가 🟡

10장의 비지도 학습이 데이터의 구조를 찾는 것이었다면, **생성 모델(generative model)** 은 한 걸음 더 나아가 데이터 분포 $p_{data}(x)$ 자체를 흉내 내는 모델 $p_\theta(x)$를 학습합니다. 잘 학습되면 두 가지를 할 수 있습니다.

1. **샘플링** — $p_\theta$에서 새로운 $x$를 뽑는다(새 얼굴 사진, 새 문장).
2. **가능도 평가** — 주어진 $x$가 얼마나 그럴듯한지 $p_\theta(x)$를 계산한다(이상 탐지, 압축).

이미지처럼 차원이 큰 데이터에서는 둘 다 어렵습니다. 28×28 흑백 이미지만 해도 784차원 공간이고, 그중 '숫자처럼 보이는' 영역은 극히 일부입니다. 대부분의 생성 모델은 저차원의 단순한 **잠재 변수(latent variable)** $z\sim\mathcal{N}(0, I)$를 뽑아 신경망으로 $x$로 변환하는 전략을 씁니다. 어려운 점은 "그 변환을 어떤 목표로 학습하느냐"입니다.

## 18.3 GAN: 적대적 게임 🟡

![그림 18-1. GAN의 구조. 생성자 G는 노이즈 z로 가짜 샘플을 만들고, 판별자 D는 진짜와 가짜를 구별한다. G는 D를 통해 흘러온 기울기로 학습한다.](figures/01-forger-detective.svg)

### 미니맥스 목표

판별자 $D(x)\in(0,1)$는 "$x$가 진짜일 확률"을 출력하고, 생성자 $G(z)$는 노이즈로 가짜를 만듭니다. 둘은 다음 값을 두고 싸웁니다.

$$\min_G \max_D\; V(D, G) = \mathbb{E}_{x\sim p_{data}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1 - D(G(z)))]$$

판별자는 진짜에 1, 가짜에 0을 주어 $V$를 키우려 하고(이진 교차 엔트로피 분류기), 생성자는 판별자가 가짜에 1을 주도록 $V$를 줄이려 합니다. 굿펠로는 $G$를 고정했을 때 최적 판별자가

$$D^*(x) = \frac{p_{data}(x)}{p_{data}(x) + p_g(x)}$$

이고, 이를 대입하면 생성자의 목표가 두 분포 사이의 **젠슨-섀넌 발산(JSD)** 을 최소화하는 것과 같아짐을 보였습니다. 전역 최적점은 $p_g = p_{data}$이고, 그때 $D^* = 1/2$입니다. 감별사가 반반 찍게 되는 마을 이야기의 결말과 같습니다.

### 실전 요령: 포화하지 않는 손실

학습 초기에 생성자가 형편없으면 $D(G(z))\approx0$이 되어 $\log(1-D(G(z)))$의 기울기가 거의 0이 됩니다. 위조범이 너무 못해서 배울 것도 없는 상황입니다. 그래서 실제로는 생성자가 $\log(1 - D(G(z)))$를 최소화하는 대신 **$\log D(G(z))$를 최대화**합니다(non-saturating loss). 최적점은 같지만 초기 기울기가 훨씬 큽니다. 실습 코드에서 생성자 손실을 `bce(D(fake), 1)`로 쓰는 것이 이 요령입니다.

### DCGAN: 합성곱으로 안정화하기

초기 GAN은 MLP로 만들어 학습이 매우 불안정했습니다. 2015년 래드퍼드(Radford) 등의 **DCGAN**[Radford 2016]은 합성곱 구조와 몇 가지 설계 원칙으로 GAN을 '쓸 만한' 도구로 만들었습니다.

- 풀링 대신 **보폭 있는 합성곱**(판별자)과 **전치 합성곱(transposed convolution)**(생성자)으로 해상도를 바꾼다.
- 생성자·판별자 모두에 **BatchNorm**(17장)을 쓰되, 생성자 출력층과 판별자 입력층은 뺀다.
- 생성자는 ReLU, 출력은 tanh. 판별자는 **LeakyReLU**(기울기 0.2).
- Adam 학습률 $2\times10^{-4}$, $\beta_1 = 0.5$, 가중치 초기화 $\mathcal{N}(0, 0.02)$.

DCGAN 논문은 또한 잠재 공간에서의 벡터 산술, 예컨대 "안경 쓴 남자 − 남자 + 여자 = 안경 쓴 여자"를 보여 주어, 16장 word2vec의 유추가 이미지 생성 모델의 잠재 공간에서도 나타남을 시연했습니다.

## 18.4 실습: MNIST로 DCGAN 학습하기 💻

`code/dcgan_mnist.py`는 MNIST 손글씨 숫자 중 20,000장의 서브셋으로 작은 DCGAN을 5 에폭 학습합니다. 생성자는 64차원 노이즈를 7×7 → 14×14 → 28×28로 키우는 전치 합성곱 3층이고, 판별자는 그 반대 방향의 합성곱 3층입니다. 하이퍼파라미터는 위의 DCGAN 원칙을 그대로 따릅니다.

```python
# 감별사: 진짜는 1, 가짜는 0
dr, df = D(x).view(-1), D(fake.detach()).view(-1)
lD = bce(dr, torch.ones_like(dr)) + bce(df, torch.zeros_like(df))
# 위조범: 감별사가 1이라고 말하도록 (non-saturating loss)
dg = D(fake).view(-1); lG = bce(dg, torch.ones_like(dg))
```

판별자를 학습할 때 `fake.detach()`로 생성자 쪽 기울기를 끊는 점에 주목하세요. 판별자 단계에서는 판별자만, 생성자 단계에서는 생성자만 갱신합니다. 에폭마다 고정된 노이즈 64개로 만든 샘플 격자를 저장하므로 생성 품질이 어떻게 변하는지 눈으로 볼 수 있습니다.

실제 실행 결과입니다.

```
G 파라미터 534K, D 139K, 장치 mps
epoch 1  D_loss 0.239  G_loss 3.631  D(진짜) 0.92  D(가짜) 0.08  (3s)
epoch 2  D_loss 0.596  G_loss 2.093  D(진짜) 0.77  D(가짜) 0.22  (6s)
epoch 3  D_loss 0.885  G_loss 1.446  D(진짜) 0.68  D(가짜) 0.32  (8s)
epoch 4  D_loss 0.953  G_loss 1.251  D(진짜) 0.65  D(가짜) 0.35  (10s)
epoch 5  D_loss 0.907  G_loss 1.268  D(진짜) 0.66  D(가짜) 0.34  (12s)
샘플 저장: /Volumes/BuildSpace/tmp/aibook-p3
```

로그를 읽는 법은 분류 모델과 다릅니다(Apple Silicon MPS, 전체 약 12초).

- **1에폭**: D(진짜) 0.92, D(가짜) 0.08로 감별사가 압도합니다. 위조범의 손실(3.63)이 큽니다. 크레파스 지폐 단계입니다. 저장된 샘플 격자도 숫자 비슷한 얼룩이 흐릿하게 보이는 수준입니다.
- **2~5에폭**: D(가짜)가 0.08 → 0.22 → 0.32 → 0.34로 올라가고 D(진짜)는 0.92 → 0.66으로 내려옵니다. 감별사의 확신이 줄어든다는 것은 위조가 정교해졌다는 뜻입니다. 이론적 균형점은 둘 다 0.5입니다.
- **손실은 '내려가지' 않습니다.** 판별자 손실은 오히려 0.24 → 0.91로 **올라갔는데**, 이것은 학습이 잘되고 있다는 신호입니다. 위조범이 강해지면 감별사의 손실은 커질 수밖에 없습니다. 4~5에폭에는 두 손실이 거의 그대로인 채 서로 버티는 상태가 됩니다.
- **5에폭 샘플**은 획이 선명한 0, 3, 7, 8, 9 같은 숫자 모양이 꽤 나오지만, 획이 끊기거나 숫자와 비슷한 '외계 문자'도 많습니다. 약 12초 학습의 결과로는 충분하며, 에폭을 20 이상으로 늘리면 대부분 알아볼 수 있는 숫자가 됩니다. 한편 64개 샘플에 여러 숫자가 고르게 섞여 있어 심한 모드 붕괴는 보이지 않습니다.

샘플 격자(`dcgan_ep1.png`~`dcgan_ep5.png`)는 저장소가 아닌 `$BUILDSPACE/tmp/aibook-p3/`에 저장되므로 직접 열어 에폭별 변화를 비교해 보세요.

> 💡 **손실만 보고 판단하지 마세요** — GAN의 손실은 두 신경망이 싸우는 상대적인 값이라, 분류 모델처럼 "손실이 줄면 좋아진다"가 성립하지 않습니다. 샘플을 직접 보거나 FID(Fréchet Inception Distance)[Heusel 2017] 같은 지표로 평가합니다.

### GAN 학습의 어려움

- **모드 붕괴(mode collapse)** — 생성자가 감별사를 잘 속이는 샘플 몇 종류만 반복해서 만듭니다. 숫자 0~9 중 '1'만 그리는 식입니다. 위조범이 만 원권 하나만 완벽하게 만드는 것과 같습니다.
- **진동과 비수렴** — 두 신경망의 경쟁은 손실 최소화가 아니라 게임의 균형점 찾기여서, 경사하강법으로는 균형점 주위를 맴돌기만 할 수 있습니다.
- **판별자가 너무 강할 때** — 진짜와 가짜 분포가 거의 겹치지 않으면 JSD가 상수가 되어 생성자에게 유용한 기울기가 사라집니다.

마지막 문제에 대한 해답이 **WGAN**[Arjovsky 2017]입니다. JSD 대신 **바서슈타인(Wasserstein) 거리**, 즉 "한 분포의 흙더미를 다른 분포 모양으로 옮기는 최소 비용"을 씁니다. 분포가 겹치지 않아도 거리가 매끄럽게 변하므로 기울기가 살아 있습니다. 판별자(비평가)가 1-립시츠 함수여야 한다는 제약은 기울기 페널티(WGAN-GP)[Gulrajani 2017]나 스펙트럼 정규화[Miyato 2018]로 구현합니다.

### GAN의 전성기

2018~2020년 GAN은 이미지 생성의 정점에 있었습니다. 엔비디아의 **StyleGAN**[Karras 2019] 계열은 1024×1024 해상도로 실존하지 않는 사람의 얼굴을 사진처럼 생성했고, 잠재 벡터를 층별 '스타일'로 주입해 머리 모양·피부 질감 같은 속성을 분리해 조절할 수 있게 했습니다. 딥마인드의 **BigGAN**[Brock 2019]은 ImageNet 전체 클래스의 조건부 생성을 큰 배치로 확장했습니다. 이미지-이미지 변환(pix2pix, CycleGAN)도 GAN의 대표 응용이었습니다.

## 18.5 VAE: 압축했다가 복원하며 배우기 🟡

### 오토인코더에서 출발

**오토인코더(autoencoder)** 는 입력 $x$를 작은 잠재 벡터 $z$로 압축하는 **인코더**와, $z$에서 $x$를 복원하는 **디코더**로 이루어집니다. 복원 오차를 줄이도록 학습하면 $z$에 데이터의 핵심 정보가 담깁니다. 그런데 일반 오토인코더의 잠재 공간은 듬성듬성해서, 아무 $z$나 뽑아 디코더에 넣으면 의미 없는 그림이 나옵니다. 생성 모델로 쓰기 어렵습니다.

### 변분 오토인코더

2013년 킹마(Kingma)와 웰링(Welling)의 **변분 오토인코더(VAE)** [Kingma 2014]는 인코더가 점 하나 대신 **분포** $q_\phi(z\mid x) = \mathcal{N}(\mu(x), \sigma^2(x))$를 출력하게 하고, 그 분포가 표준정규분포 $\mathcal{N}(0, I)$에서 너무 멀어지지 않도록 벌칙을 줍니다. 목표는 로그 가능도의 하한인 **ELBO(evidence lower bound)** 를 최대화하는 것입니다.

$$\log p_\theta(x) \geq \underbrace{\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{복원: 잘 되살려라}} - \underbrace{D_{KL}\big(q_\phi(z\mid x)\,\|\,\mathcal{N}(0, I)\big)}_{\text{정돈: 잠재 공간을 표준 모양으로}}$$

첫 항은 복원 품질, 둘째 항은 3장에서 배운 KL 발산입니다. 11장의 변분 추론이 신경망과 결합한 형태입니다. KL 항 덕분에 잠재 공간이 원점 주변에 촘촘하고 매끄럽게 채워지므로, $z\sim\mathcal{N}(0, I)$를 뽑아 디코더에 넣으면 그럴듯한 샘플이 나오고, 두 $z$ 사이를 보간하면 한 숫자가 다른 숫자로 부드럽게 변합니다.

### 재매개화 요령

문제는 "$z$를 분포에서 **뽑는** 연산"을 어떻게 미분하느냐입니다. 무작위 샘플링은 미분할 수 없습니다. VAE의 핵심 기술인 **재매개화 요령(reparameterization trick)** 은 무작위성을 바깥으로 빼냅니다.

$$z = \mu_\phi(x) + \sigma_\phi(x)\odot\epsilon,\qquad \epsilon\sim\mathcal{N}(0, I)$$

이제 $\epsilon$은 학습과 무관한 입력이고, $z$는 $\mu$와 $\sigma$에 대해 미분 가능한 함수가 됩니다. 13장의 역전파가 그대로 적용됩니다. 정규분포 두 개 사이의 KL 항은 닫힌 형태 $\frac12\sum(\mu^2 + \sigma^2 - \log\sigma^2 - 1)$로 계산됩니다.

### VAE의 장단점과 후계자

VAE는 학습이 안정적이고 가능도 하한을 주지만, 샘플이 **흐릿한** 경향이 있었습니다. 픽셀별 가우스 복원 손실이 여러 가능성의 '평균'을 내는 쪽으로 학습되기 때문으로 설명됩니다. 이후 두 방향의 발전이 중요합니다.

- **β-VAE**[Higgins 2017] — KL 항에 가중치 $\beta>1$을 주어 잠재 차원들이 서로 독립적인 의미(각도, 크기, 색)를 갖도록 유도했습니다(분리 표현, disentanglement).
- **VQ-VAE**[Oord 2017] — 연속 잠재 벡터 대신 **이산 코드북**의 항목을 고르게 했습니다. 이미지가 '이산 토큰'의 나열이 되므로, 그 위에 트랜스포머 언어모델을 얹어 이미지를 생성할 수 있게 되었습니다(DALL·E 1의 dVAE가 이 계열입니다). 오디오 토큰(56장)도 같은 원리입니다.

오늘날 Stable Diffusion 같은 **잠재 확산 모델**[Rombach 2022]은 먼저 VAE류 오토인코더로 이미지를 작은 잠재 공간으로 압축하고, 확산 모델은 그 잠재 공간에서 작동합니다(54장). VAE는 주인공 자리를 내주었지만 필수 부품으로 살아 있는 셈입니다.

## 18.6 정규화 흐름: 되돌릴 수 있는 변환의 사슬 🟡

GAN은 가능도를 계산할 수 없고, VAE는 하한만 줍니다. **정확한** 로그 가능도를 계산하면서 샘플도 뽑을 수 있는 방법은 없을까요? **정규화 흐름(normalizing flow)** 의 답은 "**역함수가 있는** 변환만 쓰자"입니다.

간단한 분포 $z\sim\mathcal{N}(0, I)$에 가역 변환 $x = f(z)$를 적용하면, 확률의 **변수 변환 공식**에 따라

$$\log p_X(x) = \log p_Z\big(f^{-1}(x)\big) + \log\left|\det\frac{\partial f^{-1}(x)}{\partial x}\right|$$

입니다. 야코비안 행렬식은 "변환이 공간을 얼마나 늘이거나 줄였는가"를 보정합니다. 고무 찰흙을 늘리면 같은 양의 찰흙이 더 넓게 퍼져 밀도가 낮아지는 것과 같습니다. 가역 변환을 여러 개 이어 붙이면($f = f_K\circ\cdots\circ f_1$) 로그 행렬식이 더해지므로 복잡한 분포도 표현할 수 있습니다. 단순한 정규분포가 변환의 사슬을 따라 '흘러가며' 복잡한 데이터 분포가 되기 때문에 '흐름'이라는 이름이 붙었습니다.

핵심 난제는 $D$차원 야코비안 행렬식 계산이 일반적으로 $O(D^3)$이라는 것입니다. 그래서 행렬식이 쉽게 계산되는 특수한 구조를 설계합니다.

- **결합층(coupling layer)** — NICE[Dinh 2015]와 **RealNVP**[Dinh 2017]는 입력을 두 쪽 $x_a, x_b$로 나눠 $x_a$는 그대로 두고 $x_b$만 $x_a$에 의존하는 크기·이동으로 바꿉니다: $y_b = x_b\odot\exp(s(x_a)) + t(x_a)$. 야코비안이 삼각 행렬이 되어 행렬식은 대각 원소의 곱, 즉 $\sum s(x_a)$입니다. 역변환도 $x_b = (y_b - t(x_a))\odot\exp(-s(x_a))$로 쉽고, $s$, $t$는 아무 신경망이나 써도 됩니다.
- **Glow**[Kingma 2018] — 채널 순서를 섞는 **가역 1×1 합성곱**을 추가해 고해상도 얼굴 생성을 시연했습니다.
- **자기회귀 흐름** — 각 차원을 이전 차원에 조건화해 변환합니다(MAF, IAF). 자기회귀 모델과 흐름 모델이 같은 틀에 있음을 보여 줍니다.

흐름 모델은 정확한 가능도와 정확한 역변환(인코딩)을 주지만, 모든 층이 가역이어야 하고 차원을 줄일 수 없다는 구조적 제약 때문에 같은 품질에 더 큰 모델이 필요했습니다. 그러나 '흐름'의 아이디어는 사라지지 않았습니다. 변환을 이산적인 층의 사슬이 아니라 연속 시간의 미분방정식으로 본 **연속 정규화 흐름**[Chen 2018]을 거쳐, 노이즈에서 데이터로 가는 속도장을 직접 회귀로 학습하는 **흐름 매칭(flow matching)** [Lipman 2023]이 등장했고, 이는 최신 이미지·비디오 생성 모델의 핵심 학습 방법이 되었습니다(54장).

### 세 가족 한눈에 비교

![그림 18-2. 생성 모델 세 가족 비교. 각각이 계산할 수 있는 것과 없는 것이 다르다.](figures/02-three-families.svg)

| 관점 | GAN | VAE | 정규화 흐름 |
|---|---|---|---|
| 학습 목표 | 적대적 게임(JSD, 바서슈타인 등) | ELBO(가능도 하한) | 정확한 로그 가능도 |
| 샘플 품질(전성기 기준) | 매우 선명 | 흐릿한 경향 | 중간 |
| 학습 안정성 | 불안정, 모드 붕괴 | 안정 | 안정 |
| 잠재 공간 | 있음(인코더 없음) | 있음(인코더로 추론) | 데이터와 같은 차원, 정확한 역변환 |
| 샘플링 속도 | 한 번의 순전파 | 한 번의 순전파 | 한 번의 순전파 |
| 현재의 쓰임 | 초해상도, 확산 모델 증류·가속, 실시간 생성 | 잠재 확산의 오토인코더, 토크나이저 | 흐름 매칭으로 계승 |

2020년 이후 이미지 생성의 주도권은 **확산 모델**(54장)로 넘어갔습니다. 확산 모델은 VAE처럼 안정적으로 학습되고, 흐름처럼 가능도와 연결되며, 마침내 GAN보다 선명한 샘플을 냈습니다[Dhariwal 2021]. 대신 여러 번의 반복 계산이 필요해 느렸는데, 이를 줄이기 위해 다시 GAN의 판별자를 빌려 오는 적대적 증류 같은 기법이 쓰입니다. 세 가족의 아이디어는 경쟁하다가 결국 서로에게 녹아들었습니다.

## 18.7 연구자 노트 🔴

- **f-GAN과 발산의 선택** — GAN의 판별자는 사실 두 분포 사이 발산의 변분 하한을 추정하는 장치이며, 목표 함수를 바꾸면 KL·역KL 등 임의의 f-발산을 최소화할 수 있습니다[Nowozin 2016]. 어떤 발산을 쓰느냐가 '모드를 덮을지(mode covering)', '모드를 고를지(mode seeking)'를 결정합니다. 이 관점은 LLM의 증류(42장)·RLHF의 KL 방향 논의와도 이어집니다.
- **사후 붕괴(posterior collapse)** — 디코더가 강력한 자기회귀 모델이면 VAE가 잠재 변수를 무시하고 KL 항을 0으로 만드는 현상이 생깁니다. KL 가중치를 서서히 올리는 KL 어닐링, free bits 등이 대책입니다.
- **가능도와 샘플 품질은 다르다** — 높은 가능도가 좋은 샘플을 보장하지 않고, 그 반대도 마찬가지라는 분석이 있습니다[Theis 2016]. 흐름 모델이 학습 데이터와 전혀 다른 분포의 이미지에 더 높은 가능도를 주는 사례도 보고되어, 가능도만으로 이상 탐지를 하는 것은 위험합니다[Nalisnick 2019].

> 🛡 **안전·보안 박스 — 진짜 같은 가짜의 시대**
>
> - **딥페이크**: GAN 기반 얼굴 합성·교체 기술은 비동의 성적 합성물, 사기(가족·임원 목소리·얼굴 사칭), 허위 정보에 악용되어 왔습니다. 한국은 2024년 딥페이크 성범죄에 대한 처벌을 강화하는 법 개정을 단행했고, 「인공지능기본법」(66장)은 생성형 AI 결과물 표시 의무를 담고 있습니다. 실존 인물의 얼굴·목소리를 생성할 때는 동의와 표시가 기본입니다.
> - **탐지의 한계**: 특정 GAN이 남기는 주파수 흔적을 잡는 탐지기는 다른 생성 모델이나 압축·재촬영에 쉽게 무력화됩니다. 탐지에만 의존하지 말고, 생성 시점에 출처 정보를 심는 **콘텐츠 출처 표준(C2PA)** 과 워터마킹(65장)을 함께 쓰는 것이 권장됩니다.
> - **학습 데이터 복제**: 생성 모델이 학습 이미지를 거의 그대로 재현할 수 있다는 연구가 있으며(특히 확산 모델에서 보고됨)[Carlini 2023], 이는 저작권·개인정보 문제로 이어집니다(63장). 중복 제거와 생성물 근접 중복 검사가 방어입니다.

## 정리

- 생성 모델은 $p_{data}(x)$를 흉내 내 샘플링(새 데이터)과 가능도 평가(그럴듯함)를 하려 한다. 대부분 단순한 잠재 변수를 신경망으로 변환한다.
- GAN: 생성자와 판별자의 미니맥스 게임. 최적에서 JSD 최소화와 같다. 선명하지만 불안정하고 모드 붕괴가 있다. 포화하지 않는 손실, DCGAN 설계, WGAN이 안정화 요령이다.
- VAE: 인코더가 분포를 출력하고 ELBO(복원 − KL)를 최대화한다. 재매개화 요령으로 샘플링을 미분 가능하게 만든다. 안정적이지만 흐릿한 경향이 있고, VQ-VAE와 잠재 확산의 오토인코더로 계승되었다.
- 정규화 흐름: 가역 변환의 사슬과 변수 변환 공식으로 정확한 가능도를 계산한다. 결합층이 행렬식 계산을 쉽게 만든다. 연속 흐름과 흐름 매칭으로 이어졌다.
- 세 가족의 아이디어는 확산 모델(54장)에서 다시 만난다.

## 확인 문제

1. (🟢) 위조범이 진짜 지폐를 한 번도 보지 않고도 실력이 느는 이유를 GAN의 학습 과정으로 설명하라.
2. (🟡) 최적 판별자 $D^*(x) = p_{data}/(p_{data}+p_g)$를 $V(D, G)$를 $D(x)$에 대해 점별로 최대화해 유도하라.
3. (🟡) 실습 로그에서 D(진짜)와 D(가짜)가 각각 1과 0에 붙어 버린다면 어떤 문제가 생긴 것인가? 어떤 조치를 시도할 수 있는가?
4. (🟡) VAE에서 KL 항을 빼면 어떤 모델이 되며, 생성 모델로서 어떤 문제가 생기는가?
5. (🔴) RealNVP 결합층의 야코비안이 삼각 행렬임을 보이고, 로그 행렬식이 $\sum_i s_i(x_a)$임을 유도하라. 왜 두 쪽의 역할을 층마다 번갈아 바꿔야 하는가?

## 참고문헌

- [Goodfellow 2014] Goodfellow, I. et al. *Generative Adversarial Nets.* NeurIPS.
- [Kingma 2014] Kingma, D. P., Welling, M. *Auto-Encoding Variational Bayes.* ICLR (arXiv:1312.6114).
- [Dinh 2015] Dinh, L., Krueger, D., Bengio, Y. *NICE: Non-linear Independent Components Estimation.* ICLR Workshop.
- [Radford 2016] Radford, A., Metz, L., Chintala, S. *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.* ICLR (arXiv:1511.06434).
- [Nowozin 2016] Nowozin, S., Cseke, B., Tomioka, R. *f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization.* NeurIPS.
- [Theis 2016] Theis, L., van den Oord, A., Bethge, M. *A Note on the Evaluation of Generative Models.* ICLR.
- [Dinh 2017] Dinh, L., Sohl-Dickstein, J., Bengio, S. *Density Estimation using Real NVP.* ICLR.
- [Arjovsky 2017] Arjovsky, M., Chintala, S., Bottou, L. *Wasserstein Generative Adversarial Networks.* ICML.
- [Gulrajani 2017] Gulrajani, I. et al. *Improved Training of Wasserstein GANs.* NeurIPS.
- [Heusel 2017] Heusel, M. et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS.
- [Higgins 2017] Higgins, I. et al. *β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.* ICLR.
- [Oord 2017] van den Oord, A., Vinyals, O., Kavukcuoglu, K. *Neural Discrete Representation Learning.* NeurIPS.
- [Chen 2018] Chen, R. T. Q., Rubanova, Y., Bettencourt, J., Duvenaud, D. *Neural Ordinary Differential Equations.* NeurIPS.
- [Kingma 2018] Kingma, D. P., Dhariwal, P. *Glow: Generative Flow with Invertible 1x1 Convolutions.* NeurIPS.
- [Miyato 2018] Miyato, T. et al. *Spectral Normalization for Generative Adversarial Networks.* ICLR.
- [Brock 2019] Brock, A., Donahue, J., Simonyan, K. *Large Scale GAN Training for High Fidelity Natural Image Synthesis.* ICLR.
- [Karras 2019] Karras, T., Laine, S., Aila, T. *A Style-Based Generator Architecture for Generative Adversarial Networks.* CVPR.
- [Nalisnick 2019] Nalisnick, E. et al. *Do Deep Generative Models Know What They Don't Know?* ICLR.
- [Dhariwal 2021] Dhariwal, P., Nichol, A. *Diffusion Models Beat GANs on Image Synthesis.* NeurIPS.
- [Rombach 2022] Rombach, R. et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR.
- [Carlini 2023] Carlini, N. et al. *Extracting Training Data from Diffusion Models.* USENIX Security.
- [Lipman 2023] Lipman, Y. et al. *Flow Matching for Generative Modeling.* ICLR.
