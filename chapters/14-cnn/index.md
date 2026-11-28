# 14장. 합성곱 신경망 {#ch14}

> **한 줄 요약** — 작은 돋보기(필터)를 이미지 전체에 미끄러뜨리며 같은 패턴을 찾는 합성곱 신경망은 "가까운 픽셀끼리 관계가 깊고, 패턴은 어디에 있든 같은 패턴"이라는 두 가지 상식을 구조에 새겨 넣어 컴퓨터 비전을 바꿨다.
>
> 난이도: 🟢 14.1 · 🟡 14.2–14.6 · 🔴 14.7

## 14.1 숨은그림찾기와 돋보기 🟢

숨은그림찾기 책을 펼쳤다고 해 봅시다. "우산을 찾아라." 여러분은 그림 전체를 한 번에 보지 않고, 눈을 왼쪽 위에서부터 조금씩 옮기며 **우산 모양**이 있는지 살핍니다. 우산이 왼쪽 구석에 있든 오른쪽 아래에 있든, 우리가 찾는 '우산 모양'은 같습니다. 그리고 우산인지 판단할 때는 그 근처 몇 센티미터만 보면 되지, 반대편 구석의 나무까지 볼 필요는 없습니다.

**합성곱 신경망(CNN, convolutional neural network)** 은 이 방식을 그대로 흉내 냅니다. 작은 돋보기(**필터**, filter 또는 kernel)에 찾고 싶은 패턴을 새겨 두고, 이미지 위를 한 칸씩 미끄러뜨리며 "여기에 그 패턴이 얼마나 있나"를 점수로 기록합니다. 그 점수 지도를 **특징 맵(feature map)** 이라 부릅니다. 첫 층의 돋보기는 '세로 모서리', '가로 모서리', '빨간 점' 같은 단순한 것을 찾고, 다음 층은 그 특징 맵 위에서 '모서리 두 개가 만나는 꼭짓점', 그다음은 '눈', '바퀴'처럼 점점 복잡한 모양을 찾습니다.

13장의 MLP로 사진을 다루면 어떻게 될까요? 224×224 컬러 사진은 입력이 15만 개입니다. 은닉 뉴런 1,000개짜리 층 하나만으로 가중치가 1.5억 개가 되고, 고양이가 한 칸 옆으로 움직이기만 해도 완전히 다른 입력이 됩니다. CNN은 이 두 문제를 한꺼번에 해결합니다.

## 14.2 합성곱 연산: 그림 먼저 🟡

![그림 14-1. 5×5 입력(왼쪽은 0, 오른쪽은 1인 세로 경계)에 3×3 세로 모서리 필터를 적용한 결과. 파란 창의 9칸과 필터의 9칸을 원소별로 곱해 더한 값이 특징 맵의 한 칸이 된다. 경계가 있는 왼쪽 두 열에서만 큰 값 3이 나온다.](figures/01-conv-sliding.svg)

그림 14-1의 필터는 왼쪽 열이 −1, 오른쪽 열이 +1입니다. "오른쪽이 왼쪽보다 밝은 곳"에서만 크게 반응하므로 세로 모서리 검출기입니다. 전통적인 영상 처리에서는 이런 필터(소벨 필터 등)를 사람이 설계했지만, CNN에서는 **필터의 9개 숫자 자체가 학습되는 가중치**입니다. 역전파(13장)가 "고양이를 맞히는 데 도움이 되는 패턴"을 찾도록 필터를 조정합니다.

### 수식과 텐서 모양

입력 채널 $C_{in}$, 출력 채널 $C_{out}$, 커널 크기 $k$인 2차원 합성곱은

$$Y[c_o, i, j] = b[c_o] + \sum_{c=1}^{C_{in}}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} W[c_o, c, u, v]\; X[c, i+u, j+v]$$

입니다. (엄밀히는 커널을 뒤집지 않으므로 수학의 '상호상관(cross-correlation)'이지만 딥러닝에서는 관례상 합성곱이라 부릅니다.) 텐서 모양은 입력 $[B, C_{in}, H, W]$, 가중치 $[C_{out}, C_{in}, k, k]$, 출력 $[B, C_{out}, H', W']$입니다. 출력 크기는 패딩 $p$, 보폭(stride) $s$에 대해

$$H' = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1$$

입니다. 예를 들어 32×32 입력에 $k=3, p=1, s=1$이면 크기가 유지되고, $s=2$이면 16×16으로 줄어듭니다.

### 세 가지 핵심 성질

1. **지역 연결(local connectivity)** — 출력 한 칸은 입력의 $k\times k$ 영역만 봅니다. 이 영역을 **수용 영역(receptive field)** 이라 하며, 층을 쌓을수록 넓어집니다. 3×3 합성곱을 두 번 쌓으면 5×5, 세 번이면 7×7을 봅니다.
2. **가중치 공유(weight sharing)** — 같은 필터를 모든 위치에 씁니다. 그래서 파라미터 수가 이미지 크기와 무관하게 $C_{out}\cdot C_{in}\cdot k^2$입니다. 3채널 입력에서 64채널을 뽑는 3×3 합성곱은 $64\times3\times9=1{,}728$개(+편향 64개)뿐입니다.
3. **이동 등변성(translation equivariance)** — 입력의 고양이가 오른쪽으로 3칸 가면 특징 맵의 반응도 3칸 갑니다. 여기에 풀링이나 전역 평균을 더하면 위치와 무관한 **이동 불변성(invariance)** 에 가까워집니다.

이 성질들을 **귀납적 편향(inductive bias)** 이라 부릅니다. 데이터를 보기 전에 모델 구조에 미리 넣어 둔 가정입니다. 편향이 맞으면 적은 데이터로도 잘 배우고, 틀리면 발목을 잡습니다. 이 관점은 14.6절에서 비전 트랜스포머와 비교할 때 다시 중요해집니다.

### 풀링, 패딩, 1×1 합성곱

- **풀링(pooling)** — 2×2 영역에서 최댓값(max pooling)이나 평균을 취해 해상도를 절반으로 줄입니다. 계산량을 줄이고 작은 위치 변화에 둔감해집니다. 최근 구조는 풀링 대신 보폭 2 합성곱을 많이 씁니다.
- **패딩(padding)** — 가장자리에 0을 둘러 출력 크기를 유지합니다. 패딩이 없으면 층마다 이미지가 조금씩 줄어듭니다.
- **1×1 합성곱** — 공간은 보지 않고 **채널끼리만 섞는** 합성곱입니다. 위치마다 작은 MLP를 적용하는 것과 같으며, 채널 수를 줄였다 늘리는 '병목(bottleneck)'에 씁니다[Lin 2013].
- **깊이별 합성곱(depthwise convolution)** — 채널마다 따로 공간 필터를 적용하고, 채널 섞기는 1×1에 맡깁니다. 계산량이 크게 줄어 MobileNet·ConvNeXt에서 씁니다.

## 14.3 CNN의 계보: 30년의 진화 🟡

![그림 14-2. CNN 계보. ImageNet 오류율은 각 대회(ILSVRC) 발표 기준의 top-5 수치.](figures/02-cnn-history.svg)

### LeNet-5 (1998) — 출발점

얀 르쿤(Yann LeCun)은 1989년부터 역전파로 학습하는 합성곱 신경망을 손글씨 우편번호 인식에 적용했고, 1998년 논문의 **LeNet-5**[LeCun 1998]가 그 정리판입니다. 합성곱 → 풀링 → 합성곱 → 풀링 → 완전연결층이라는 기본 골격은 지금도 교과서의 첫 예제입니다. 미국 은행들의 수표 판독에 실제로 쓰였지만, 당시 컴퓨터로는 큰 이미지에 확장하기 어려웠습니다.

### AlexNet (2012) — 딥러닝 시대의 개막

2012년 ImageNet 대회(ILSVRC, 1,000개 클래스·약 120만 장)에서 토론토대의 크리제브스키(Krizhevsky)·서츠케버(Sutskever)·힌턴의 **AlexNet**[Krizhevsky 2012]이 top-5 오류율 15.3%로, 26.2%였던 2위와 큰 차이로 우승했습니다. 비결은 구조 자체보다 조합에 있었습니다.

- **GPU 두 장**으로 학습(당시 GTX 580, 3GB). 모델을 두 GPU에 나눠 올렸습니다 — 모델 병렬의 원조(31장).
- **ReLU** 활성화로 tanh보다 몇 배 빠르게 수렴.
- **드롭아웃**과 대규모 **데이터 증강**으로 과적합 억제(6장).
- 약 6,000만 개 파라미터, 8개 학습 층.

이 결과가 컴퓨터 비전 학계 전체를 몇 년 만에 딥러닝으로 돌려세웠고, 'ImageNet 모멘트'라는 표현이 생겼습니다.

### VGG (2014) — 단순함의 힘

옥스퍼드의 **VGG**[Simonyan 2014]는 "3×3 합성곱만 쌓되 깊게"라는 단순한 원칙으로 16~19층까지 늘렸습니다. 3×3 두 개는 5×5 하나와 수용 영역이 같지만 파라미터가 적고($2\cdot9=18$ vs $25$, 채널 제곱 배) 비선형이 하나 더 들어갑니다. 구조가 단순해 이후 수년간 특징 추출기·전이학습의 표준이 되었고, 스타일 전이 연구에서도 많이 쓰였습니다. 다만 파라미터가 약 1.4억 개로 무거웠습니다.

### GoogLeNet/인셉션 (2014) — 넓게, 효율적으로

같은 해 우승한 구글의 **GoogLeNet**[Szegedy 2015]은 1×1, 3×3, 5×5 합성곱과 풀링을 병렬로 놓고 결과를 이어 붙이는 **인셉션 모듈**을 썼습니다. 1×1 합성곱 병목으로 계산을 줄여 22층이면서도 파라미터가 약 700만 개로 AlexNet보다 훨씬 적었습니다.

### ResNet (2015) — 깊이의 벽을 넘다

여기서 이상한 현상이 관찰됩니다. 층을 20개에서 56개로 늘리면 **학습 오차조차** 더 나빠졌습니다. 과적합이라면 학습 오차는 줄어야 하므로, 이것은 표현력이 아니라 **최적화**의 문제였습니다. 마이크로소프트 리서치 아시아의 허카이밍(Kaiming He) 등은 **잔차 연결(residual connection)** 로 이 문제를 풀었습니다[He 2016].

$$y = x + F(x)$$

블록이 출력 전체를 새로 만드는 대신 입력에 더할 **변화량** $F(x)$만 배우게 합니다. 아무것도 배울 필요가 없으면 $F=0$이 되어 항등 함수가 되므로, 층을 추가해도 최소한 나빠지지는 않습니다. 또한 역전파에서 $\partial y/\partial x = I + \partial F/\partial x$이므로 항등 경로를 따라 기울기가 감쇠 없이 흐릅니다(17장). ResNet은 152층으로 ImageNet top-5 오류율 3.57%를 기록했고, 그 원리는 오늘날 모든 트랜스포머 블록(22장)에 그대로 들어 있습니다. 이 논문은 역사상 가장 많이 인용된 과학 논문 가운데 하나로 꼽힙니다.

### 효율의 시대: MobileNet, EfficientNet

스마트폰에서 돌리기 위한 **MobileNet**[Howard 2017]은 깊이별 분리 합성곱으로 계산을 8~9배 줄였고, **EfficientNet**[Tan 2019]은 깊이·너비·해상도를 하나의 계수로 함께 키우는 **복합 스케일링(compound scaling)** 을 제안했습니다. 모델 크기를 체계적으로 키우는 법칙을 찾으려는 이 시도는 LLM의 스케일링 법칙(30장)과 문제의식을 공유합니다.

### ConvNeXt (2022) — CNN의 반격

2020년 비전 트랜스포머(ViT, 53장)가 등장하자 "CNN의 시대는 끝났다"는 말이 나왔습니다. 메타 AI의 **ConvNeXt**[Liu 2022]는 반대로 물었습니다. "트랜스포머가 잘하는 이유가 어텐션 때문인가, 아니면 함께 들어온 학습 레시피와 설계 요소 때문인가?" 그들은 ResNet-50에서 출발해 ViT의 요소를 하나씩 가져왔습니다.

| 단계 | 변경 | 트랜스포머에서 온 아이디어 |
|---|---|---|
| 학습 레시피 | AdamW, 300 에폭, Mixup/CutMix, 확률적 깊이 | ViT/DeiT 학습법 |
| 스템 | 4×4 보폭 4 '패치화' 합성곱 | 패치 임베딩 |
| 커널 | 7×7 깊이별 합성곱 | 넓은 수용 영역(어텐션 창) |
| 블록 | 역병목(inverted bottleneck), 채널 4배 확장 | FFN의 4배 확장 |
| 정규화·활성화 | BatchNorm→LayerNorm, ReLU→GELU, 그 수 줄이기 | 트랜스포머 블록 |

결과는 같은 계산량의 Swin Transformer와 대등하거나 나은 성능이었습니다. 교훈은 "구조의 이름보다 수많은 작은 설계 선택이 성능을 좌우한다"는 것입니다.

## 14.4 실습: CIFAR-10에서 잔차 연결의 효과 확인하기 💻

`code/cifar_resnet.py`는 CIFAR-10(32×32 컬러, 10개 클래스)에서 같은 깊이의 두 모델을 비교합니다. 노트북에서 수 분 안에 끝나도록 학습 이미지 10,000장, 테스트 이미지 2,000장의 **서브셋**만 쓰고 8 에폭만 학습합니다.

- **평범한 CNN**: 스템 1층 + 3×3 합성곱 블록 9개(각 2층) + 분류기 = 합성곱 19층. 잔차 연결 없음.
- **ResNet-20식**: 구조는 완전히 같고 블록마다 `out + shortcut(x)`만 더함. ResNet 논문의 CIFAR용 ResNet-20과 같은 깊이(채널은 32-64-128로 원 논문의 16-32-64보다 넓게).

```python
def forward(s, x):
    out = s.b2(s.c2(F.relu(s.b1(s.c1(x)))))
    return F.relu(out + s.sc(x) if s.res else out)   # 차이는 이 한 줄
```

학습 설정은 SGD(모멘텀 0.9, 네스테로프), 가중치 감쇠 $5\times10^{-4}$, OneCycle 학습률(최대 0.1), 무작위 자르기·좌우 뒤집기 증강입니다. 둘 다 BatchNorm(17장)을 쓰므로 20층 정도에서는 평범한 CNN도 학습 자체는 됩니다. 실제 실행 결과입니다.

```
== 평범한 CNN(잔차 없음), 파라미터 1085K, 장치 mps
  epoch 1  train_loss 2.028  test_acc 0.190  (6s)
  epoch 2  train_loss 1.773  test_acc 0.223  (8s)
  epoch 3  train_loss 1.703  test_acc 0.334  (10s)
  epoch 4  train_loss 1.584  test_acc 0.337  (13s)
  epoch 5  train_loss 1.458  test_acc 0.421  (16s)
  epoch 6  train_loss 1.333  test_acc 0.439  (19s)
  epoch 7  train_loss 1.230  test_acc 0.568  (22s)
  epoch 8  train_loss 1.126  test_acc 0.591  (25s)
== ResNet-20식(잔차), 파라미터 1085K, 장치 mps
  epoch 1  train_loss 1.895  test_acc 0.160  (4s)
  epoch 2  train_loss 1.650  test_acc 0.212  (7s)
  epoch 3  train_loss 1.432  test_acc 0.459  (11s)
  epoch 4  train_loss 1.232  test_acc 0.396  (14s)
  epoch 5  train_loss 1.098  test_acc 0.569  (17s)
  epoch 6  train_loss 0.965  test_acc 0.575  (20s)
  epoch 7  train_loss 0.851  test_acc 0.703  (22s)
  epoch 8  train_loss 0.747  test_acc 0.711  (24s)
```

관찰할 점은 다음과 같습니다(Apple Silicon MPS 기준, 모델당 약 25초).

- **파라미터 수가 108.5만 개로 똑같습니다.** 잔차 연결은 덧셈일 뿐이라 파라미터를 하나도 추가하지 않습니다(채널 수가 바뀌는 블록의 1×1 지름길 합성곱은 두 모델 모두에 정의되어 있지만 평범한 CNN에서는 쓰이지 않습니다).
- **학습 손실이 처음부터 더 빨리 줄어듭니다.** 8 에폭 후 학습 손실이 1.126 대 0.747입니다. 같은 표현력을 가진 모델인데 잔차 쪽이 더 쉽게 최적화된다는 것, 즉 ResNet 논문이 말한 "최적화 문제"의 작은 재현입니다.
- **테스트 정확도도 59.1% 대 71.1%로 12%p 차이**가 납니다. 다만 이것은 학습 이미지 1만 장, 8 에폭의 짧은 학습에서의 결과입니다. 오래 학습하면 20층 정도의 평범한 CNN도 따라붙어 격차가 줄어들고, 격차가 결정적으로 벌어지는 것은 층이 수십 개 이상으로 깊어질 때입니다.
- 에폭별 테스트 정확도가 들쭉날쭉한 것(잔차 모델 3에폭 45.9% → 4에폭 39.6%)은 OneCycle 스케줄에서 학습률이 최대로 올라가는 구간이기 때문입니다. 학습률이 내려가는 후반부에 안정됩니다.
- 참고로 전체 데이터로 충분히 학습한 ResNet-20은 원 논문에서 테스트 오류율 약 8.75%(정확도 약 91%)를 보고했습니다.

> 💡 **GPU가 있다면** — 주석의 설정대로 전체 50,000장, 에폭 30~50, 블록 수 `n=9`(ResNet-56)로 늘려 보세요. 잔차 없는 56층 모델은 20층보다 **학습 오차가** 높아지는 ResNet 논문의 현상을 재현할 수 있습니다.

## 14.5 CNN 내부 들여다보기 🟡

학습된 CNN의 필터와 특징 맵을 시각화하면 층별 역할이 드러납니다. 자일러(Zeiler)와 퍼거스(Fergus)의 역합성곱 시각화 연구[Zeiler 2014]는 첫 층이 방향성 모서리와 색 덩어리(가보르 필터와 비슷)를, 중간 층이 질감과 반복 무늬를, 깊은 층이 개의 얼굴·자동차 바퀴 같은 물체 부분을 포착한다는 것을 보였습니다. 이 위계는 포유류 시각 피질의 V1→V4→IT 경로와 닮았다는 점에서 신경과학자들의 관심도 끌었습니다.

모델이 **어디를 보고** 판단했는지 보여 주는 **Grad-CAM**[Selvaraju 2017]은 마지막 합성곱 특징 맵에 클래스 점수의 기울기를 가중치로 곱해 열지도를 만듭니다. 의료 영상에서 모델이 병변이 아니라 병원 장비의 표식이나 글자를 보고 판단하고 있었다는 '지름길 학습(shortcut learning)' 사례가 이런 도구로 발견되었습니다.

### CNN이 쓰이는 곳

| 과제 | 대표 구조 | 핵심 아이디어 |
|---|---|---|
| 분류 | ResNet, EfficientNet, ConvNeXt | 전역 평균 풀링 + 분류기 |
| 물체 검출 | Faster R-CNN, YOLO 계열 | 위치 상자 회귀 + 분류 |
| 분할 | U-Net[Ronneberger 2015], Mask R-CNN | 인코더-디코더 + 건너뛰기 연결 |
| 생성 | DCGAN(18장), 확산 모델의 U-Net(54장) | 전치 합성곱으로 해상도 복원 |
| 1D 신호 | WaveNet, 음성 인식 전처리 | 팽창(dilated) 합성곱 |

특히 U-Net은 의료 영상 분할에서 시작해 Stable Diffusion의 잡음 제거기로까지 쓰이며, CNN이 생성 AI 시대에도 살아 있다는 것을 보여 줍니다. 엣지 기기·실시간 영상처럼 지연 시간과 전력이 중요한 곳에서도 CNN은 여전히 1순위 선택지입니다.

## 14.6 CNN과 비전 트랜스포머 🟡

ViT는 이미지를 16×16 패치로 잘라 단어처럼 다루고, 귀납적 편향을 거의 넣지 않은 채 어텐션으로 모든 패치 쌍의 관계를 배웁니다. 원 논문[Dosovitskiy 2021]에 따르면 ImageNet-1k(약 130만 장)만으로 학습하면 같은 크기의 ResNet보다 못하지만, 3억 장 규모(JFT-300M)로 사전학습하면 앞섭니다. 데이터가 적을 때는 CNN의 '상식'이 도움이 되고, 데이터가 충분하면 그 상식이 오히려 제약이 된다는 해석입니다.

| 관점 | CNN | ViT |
|---|---|---|
| 귀납적 편향 | 지역성·이동 등변성 내장 | 거의 없음(위치 임베딩만) |
| 적은 데이터 | 유리 | 불리(강한 증강·증류 필요) |
| 큰 데이터·스케일 | 포화가 빠른 편 | 잘 확장됨 |
| 계산량 vs 해상도 | 선형 | 패치 수의 제곱(어텐션) |
| 멀티모달 결합 | 별도 어댑터 필요 | 토큰으로 바로 LLM과 결합 |

실무에서는 두 세계가 섞이고 있습니다. 하이브리드 모델은 앞단에 합성곱 스템을 두고 뒷단에 어텐션을 쓰며, VLM(55장)의 비전 인코더는 대부분 ViT 계열이지만 모바일·실시간 시스템은 CNN이 주류입니다.

## 14.7 연구자 노트 🔴

- **텍스처 편향** — ImageNet으로 학습한 CNN은 모양보다 **질감**으로 판단하는 경향이 강합니다. 고양이 모양에 코끼리 가죽 질감을 입힌 이미지를 '코끼리'라고 답합니다. 스타일을 무작위로 바꾼 데이터로 학습하면 모양 편향이 늘고 견고성이 좋아진다는 연구가 있습니다[Geirhos 2019].
- **이동 등변성은 생각보다 약하다** — 보폭과 풀링의 다운샘플링 때문에 한 픽셀 이동에도 출력이 크게 바뀔 수 있습니다. 앨리어싱을 막는 블러 풀링이 대안으로 제안되었습니다[Zhang 2019].
- **수용 영역의 실제 크기** — 이론적 수용 영역보다 실제로 출력에 영향을 크게 주는 '유효 수용 영역'은 훨씬 좁고 가우스 모양으로 중심에 몰린다는 분석이 있습니다[Luo 2016]. ConvNeXt의 7×7, RepLKNet의 31×31 같은 큰 커널 연구의 동기 중 하나입니다.
- **합성곱 = 제한된 어텐션?** — 상대 위치 인코딩을 가진 멀티헤드 셀프 어텐션이 합성곱을 표현할 수 있음이 증명되었습니다[Cordonnier 2020]. CNN과 트랜스포머는 대립이라기보다 '얼마나 많은 구조를 미리 넣느냐'의 스펙트럼 위에 있습니다.

> 🛡 **안전·보안 박스 — 눈은 속을 수 있다**
>
> - **적대적 예제**: 사람 눈에 보이지 않는 미세한 잡음을 더하면 CNN이 판다를 긴팔원숭이로 확신하는 현상이 널리 알려져 있습니다[Goodfellow 2015]. 표지판에 작은 스티커를 붙이는 물리적 공격 연구도 있어 자율주행 안전 평가에서 중요하게 다룹니다. 방어는 적대적 학습과 인증 방어(64장)입니다.
> - **지름길 학습과 분포 이동**: 학습 데이터의 우연한 단서(워터마크, 촬영 장비, 배경)를 배워 현장에서 실패할 수 있습니다. Grad-CAM 같은 도구로 판단 근거를 점검하고, 다른 병원·다른 카메라의 데이터로 외부 검증하세요.
> - **얼굴 인식과 프라이버시**: CNN 기반 얼굴 인식은 강력한 감시 도구가 될 수 있고, 인구 집단별 오류율 차이가 보고되어 왔습니다(65장). 실시간 원격 생체 인식은 EU AI Act 등에서 엄격히 제한됩니다(66장). 배포 전에 법적 근거와 집단별 성능을 반드시 확인하세요.

## 정리

- 합성곱은 작은 필터를 미끄러뜨리며 같은 패턴을 찾는 연산이다. 지역 연결과 가중치 공유로 파라미터를 극적으로 줄이고 이동 등변성을 얻는다.
- 출력 크기 $\lfloor (H+2p-k)/s\rfloor+1$, 파라미터 수 $C_{out}C_{in}k^2$를 손으로 계산할 수 있어야 한다.
- LeNet(구조) → AlexNet(GPU·ReLU·데이터) → VGG(3×3 깊게) → 인셉션(1×1 병목) → ResNet(잔차) → ConvNeXt(트랜스포머 레시피의 역수입).
- 잔차 연결 $y = x + F(x)$는 깊은 망의 최적화 문제를 풀었고, 트랜스포머의 기본 부품이 되었다.
- 데이터가 적으면 CNN의 귀납적 편향이 유리하고, 데이터가 매우 많으면 ViT가 잘 확장된다.

## 확인 문제

1. (🟢) 숨은그림찾기 비유에서 '같은 돋보기를 그림 전체에 쓴다'는 것은 CNN의 어떤 성질인가? 이 성질이 없으면 무엇이 불리한가?
2. (🟡) 입력 $[8, 3, 64, 64]$에 `Conv2d(3, 16, kernel_size=5, stride=2, padding=2)`를 적용한 출력 모양과 파라미터 수(편향 포함)를 구하라.
3. (🟡) 3×3 합성곱 세 층과 7×7 합성곱 한 층의 수용 영역과 파라미터 수를 채널 $C$로 비교하라.
4. (🟡) 잔차가 없는 56층 망이 20층 망보다 '학습' 오차가 높았다는 관찰이 과적합이 아니라 최적화 문제라는 근거가 되는 이유는?
5. (🔴) 실습 코드에서 잔차 블록의 `F.relu(out + s.sc(x))`를 `out + s.sc(x)`(덧셈 후 ReLU 없음, pre-activation 방식에 가까움)로 바꾸면 어떤 차이가 예상되는가? 실험해 보라.

## 참고문헌

- [LeCun 1998] LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. *Gradient-Based Learning Applied to Document Recognition.* Proceedings of the IEEE 86(11).
- [Krizhevsky 2012] Krizhevsky, A., Sutskever, I., Hinton, G. E. *ImageNet Classification with Deep Convolutional Neural Networks.* NeurIPS.
- [Lin 2013] Lin, M., Chen, Q., Yan, S. *Network In Network.* arXiv:1312.4400 (ICLR 2014).
- [Simonyan 2014] Simonyan, K., Zisserman, A. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* arXiv:1409.1556 (ICLR 2015).
- [Szegedy 2015] Szegedy, C. et al. *Going Deeper with Convolutions.* CVPR.
- [He 2016] He, K., Zhang, X., Ren, S., Sun, J. *Deep Residual Learning for Image Recognition.* CVPR.
- [Zeiler 2014] Zeiler, M. D., Fergus, R. *Visualizing and Understanding Convolutional Networks.* ECCV.
- [Ronneberger 2015] Ronneberger, O., Fischer, P., Brox, T. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
- [Goodfellow 2015] Goodfellow, I., Shlens, J., Szegedy, C. *Explaining and Harnessing Adversarial Examples.* ICLR.
- [Luo 2016] Luo, W. et al. *Understanding the Effective Receptive Field in Deep Convolutional Neural Networks.* NeurIPS.
- [Howard 2017] Howard, A. G. et al. *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications.* arXiv:1704.04861.
- [Selvaraju 2017] Selvaraju, R. R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- [Geirhos 2019] Geirhos, R. et al. *ImageNet-trained CNNs are Biased towards Texture; Increasing Shape Bias Improves Accuracy and Robustness.* ICLR.
- [Tan 2019] Tan, M., Le, Q. V. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML.
- [Zhang 2019] Zhang, R. *Making Convolutional Networks Shift-Invariant Again.* ICML.
- [Cordonnier 2020] Cordonnier, J.-B., Loukas, A., Jaggi, M. *On the Relationship between Self-Attention and Convolutional Layers.* ICLR.
- [Dosovitskiy 2021] Dosovitskiy, A. et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR.
- [Liu 2022] Liu, Z. et al. *A ConvNet for the 2020s.* CVPR.
