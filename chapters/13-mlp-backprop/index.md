# 13장. 다층 퍼셉트론과 역전파 {#ch13}

> **한 줄 요약** — 단순한 계산 단위(뉴런)를 여러 층으로 쌓으면 어떤 모양의 함수도 흉내 낼 수 있고, 그 수많은 가중치를 고치는 방법은 '출력의 오차를 연쇄 법칙으로 거꾸로 나눠 주는' 역전파 하나로 충분하다.
>
> 난이도: 🟢 13.1 · 🟡 13.2–13.6 · 🔴 13.7

## 13.1 공장 조립 라인과 책임 나누기 🟢

장난감 자동차를 만드는 공장을 떠올려 봅시다. 첫 번째 작업대는 바퀴를 깎고, 두 번째는 차체를 칠하고, 세 번째는 둘을 조립합니다. 그런데 완성된 자동차가 한쪽으로 기울어 굴러간다는 불만이 들어왔습니다. 공장장은 누구에게 얼마만큼 책임을 물어야 할까요?

현명한 공장장은 **마지막 작업대부터 거꾸로** 따져 봅니다. "조립이 3도 비뚤었다. 그중 2도는 바퀴가 비뚤게 들어와서였고, 1도는 조립 작업자 탓이다." 그다음 바퀴 작업대로 가서 "너희 탓인 2도 중에 1.5도는 깎는 각도, 0.5도는 재료 탓"이라고 더 잘게 나눕니다. 이렇게 하면 공장 전체를 한 번 거슬러 올라가는 것만으로 모든 작업자가 "내가 무엇을 얼마나 고쳐야 하는지"를 알게 됩니다.

신경망이 학습하는 방법, **역전파(backpropagation)** 가 정확히 이것입니다. 신경망은 수많은 작업대(층)가 이어진 조립 라인이고, 각 작업자의 손놀림이 가중치입니다. 출력이 정답과 다르면 그 오차를 출력에서 입력 쪽으로 거슬러 보내며 각 가중치의 '책임 몫'(기울기)을 계산하고, 그만큼 조금씩 고칩니다. 1986년 루멜하트(Rumelhart)·힌턴(Hinton)·윌리엄스(Williams)가 *Nature*에 발표한 논문[Rumelhart 1986]이 이 방법을 다층 신경망에 적용해 "은닉층이 쓸모 있는 내부 표현을 스스로 배운다"는 것을 보여 주면서, 오늘날 GPT까지 이어지는 딥러닝의 기본 엔진이 마련되었습니다.

## 13.2 퍼셉트론에서 다층 퍼셉트론으로 🟡

### 하나의 뉴런

7장에서 본 로지스틱 회귀를 다시 떠올리면, 뉴런 하나는 입력 $x$에 가중치 $w$를 곱해 더하고 편향 $b$를 더한 뒤 비선형 함수 $\sigma$를 통과시키는 계산입니다.

$$y = \sigma(w^\top x + b)$$

1958년 로젠블랫(Rosenblatt)의 **퍼셉트론(perceptron)** 은 $\sigma$ 자리에 계단 함수를 쓴 이 구조였습니다[Rosenblatt 1958]. 그러나 1969년 민스키(Minsky)와 페퍼트(Papert)는 단층 퍼셉트론이 **XOR**처럼 직선 하나로 가를 수 없는 문제를 결코 풀 수 없다는 것을 엄밀히 보였고[Minsky 1969], 이 책은 첫 번째 'AI 겨울'의 한 원인으로 자주 거론됩니다.

### 층을 쌓으면 무엇이 달라지나

해법은 뉴런을 **층(layer)** 으로 묶고, 층을 여러 개 쌓는 것입니다. 입력과 출력 사이의 층을 **은닉층(hidden layer)** 이라 부르고, 이런 구조를 **다층 퍼셉트론(MLP, multi-layer perceptron)** 이라 합니다. 층 하나는 행렬 곱 한 번과 원소별 비선형 함수 한 번입니다.

$$h^{(l)} = \phi\left(W^{(l)} h^{(l-1)} + b^{(l)}\right),\qquad h^{(0)} = x$$

텐서 모양으로 쓰면 미니배치 입력 $[B, D_{in}]$에 $[D_{in}, D_{out}]$ 가중치를 곱해 $[B, D_{out}]$이 됩니다. 이 단순한 식이 트랜스포머의 피드포워드 블록(22장)까지 그대로 쓰입니다.

![그림 13-1. XOR 문제. 입력 공간에서는 어떤 직선도 두 색을 가를 수 없지만, 은닉층의 비선형 변환을 거치면 직선 하나로 분리된다(개념도).](figures/02-mlp-xor.svg)

그림 13-1이 핵심 직관입니다. 은닉층은 입력 공간을 늘이고 접고 구부려 **새로운 좌표계**로 옮깁니다. 원래 공간에서 엉켜 있던 점들이 새 좌표계에서는 직선 하나로 갈라집니다. 깊은 신경망은 이런 '접기'를 수십·수백 번 반복해, 픽셀 → 모서리 → 질감 → 부품 → 물체처럼 점점 추상적인 표현을 만들어 냅니다.

### 왜 비선형 함수가 꼭 필요한가

만약 $\phi$가 없다면 $W_2(W_1 x) = (W_2 W_1)x$ 이므로 층을 아무리 쌓아도 행렬 하나와 같습니다. 즉 선형 모델 하나에 불과합니다. 비선형 **활성화 함수(activation function)** 가 층을 쌓는 의미를 만듭니다.

| 활성화 함수 | 식 | 장점 | 단점 | 주로 쓰이는 곳 |
|---|---|---|---|---|
| 시그모이드 | $1/(1+e^{-z})$ | 확률처럼 해석 | 포화 시 기울기 ≈0, 출력 평균이 양수 | 출력층(이진), 게이트(15장) |
| tanh | $\frac{e^z-e^{-z}}{e^z+e^{-z}}$ | 0 중심 | 여전히 포화 | RNN, 소형 MLP |
| ReLU | $\max(0,z)$ | 계산 간단, 양수 영역에서 포화 없음 | 음수 영역 기울기 0('죽은 ReLU') | CNN 표준[Nair 2010] |
| GELU | $z\,\Phi(z)$ | 부드러운 ReLU | 계산 약간 비쌈 | BERT·GPT[Hendrycks 2016] |
| SwiGLU | $(\text{Swish}(xW)\odot xV)$ | LLM에서 품질 향상 보고 | 파라미터 1.5배 | LLaMA 계열[Shazeer 2020] |

### 보편 근사 정리

1989년 사이벤코(Cybenko)와 호닉(Hornik) 등은 **은닉층이 하나뿐이어도 뉴런 수가 충분하면** 유계 구간 위의 임의의 연속함수를 원하는 정밀도로 근사할 수 있음을 증명했습니다[Cybenko 1989; Hornik 1989]. 이를 **보편 근사 정리(universal approximation theorem)** 라 부릅니다.

다만 이 정리는 "그런 가중치가 **존재한다**"는 말일 뿐, (1) 뉴런이 몇 개 필요한지, (2) 경사하강법이 그 가중치를 **찾을 수 있는지**, (3) 본 적 없는 데이터에 **일반화되는지**는 말해 주지 않습니다. 실제로는 넓고 얕은 망보다 **깊은** 망이 같은 파라미터 수로 훨씬 복잡한 함수를 효율적으로 표현한다는 결과들이 이후 쌓였고, 이것이 '딥'러닝이라는 이름의 이유가 됩니다.

## 13.3 계산 그래프: 모든 계산은 작은 덧셈·곱셈의 연결 🟡

역전파를 이해하는 가장 좋은 방법은 신경망을 거대한 수식이 아니라 **계산 그래프(computational graph)** 로 보는 것입니다. 노드는 덧셈·곱셈·tanh 같은 기본 연산이고, 간선은 값이 흘러가는 길입니다.

![그림 13-2. f = tanh(a·b + c)의 계산 그래프. 파란 실선은 순전파로 값을 계산하고, 빨간 점선은 역전파로 기울기를 출력에서 입력 방향으로 보낸다. 숫자는 13.5절 실습 코드의 실제 출력과 같다.](figures/01-backprop-graph.svg)

그림 13-2를 따라가 봅시다. $a=2, b=-3, c=10$일 때

1. **순전파(forward pass)**: $d = a\cdot b = -6$, $e = d + c = 4$, $f = \tanh(e) \approx 0.9993$.
2. **역전파(backward pass)**: 출발점은 $\partial f/\partial f = 1$입니다.
   - tanh 노드: $\partial f/\partial e = 1 - \tanh^2(e) \approx 0.0013$.
   - 덧셈 노드: 덧셈은 기울기를 **그대로 복사해** 양쪽으로 보냅니다. $\partial f/\partial d = \partial f/\partial c = 0.0013$.
   - 곱셈 노드: 곱셈은 **상대편 값을 곱해** 보냅니다. $\partial f/\partial a = b \cdot 0.0013 \approx -0.0040$, $\partial f/\partial b = a \cdot 0.0013 \approx 0.0027$.

각 노드는 **자기 연산의 국소 미분(local gradient)** 만 알면 됩니다. 덧셈 노드는 "나는 받은 기울기를 그대로 나눠 준다", 곱셈 노드는 "상대편 값을 곱해 준다"는 규칙만 알면 그래프 전체가 아무리 복잡해도 정확한 기울기가 나옵니다. 이것이 바로 미적분의 **연쇄 법칙(chain rule)** 입니다.

$$\frac{\partial f}{\partial a} = \frac{\partial f}{\partial e}\cdot\frac{\partial e}{\partial d}\cdot\frac{\partial d}{\partial a}$$

### 갈래길에서는 기울기를 더한다

한 값이 여러 곳에서 쓰이면(예: $y = x\cdot x$ 또는 한 은닉 뉴런이 다음 층의 모든 뉴런에 연결될 때), 각 경로에서 돌아온 기울기를 **더해야** 합니다. 다변수 연쇄 법칙 $\partial f/\partial x = \sum_k (\partial f/\partial u_k)(\partial u_k/\partial x)$ 때문입니다. 구현할 때 `grad = ...`가 아니라 `grad += ...`로 누적하는 이유이고, 반대로 매 학습 스텝 전에 기울기를 0으로 초기화(`zero_grad`)해야 하는 이유이기도 합니다. PyTorch 초보자가 가장 자주 겪는 버그가 바로 이 초기화를 빠뜨리는 것입니다.

## 13.4 역전파를 행렬로: 왜 이렇게 빠른가 🟡

층 단위로 보면 역전파는 행렬 곱 몇 번입니다. 선형층 $Y = XW$ (모양 $[B,D_{in}]\times[D_{in},D_{out}]$)에서 위쪽에서 $\partial L/\partial Y$(모양 $[B,D_{out}]$)가 내려왔다면

$$\frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Y}\ \ [D_{in},D_{out}],\qquad \frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} W^\top\ \ [B,D_{in}]$$

입니다. 모양만 맞춰 보면 식을 외우지 않아도 유도할 수 있습니다. 원소별 활성화 $H=\phi(Z)$에서는 $\partial L/\partial Z = \partial L/\partial H \odot \phi'(Z)$로 원소별 곱입니다.

여기서 중요한 사실이 나옵니다. **역전파 한 번의 비용은 순전파의 약 2배**입니다(가중치 기울기와 입력 기울기, 행렬 곱 두 번). 파라미터가 $N$개일 때 각 파라미터를 조금씩 바꿔 보는 **수치 미분**은 순전파를 $N$번(중앙 차분이면 $2N$번) 해야 하지만, 역전파는 파라미터가 1조 개여도 순전파 대비 상수 배로 끝납니다. LLM 학습 비용을 어림할 때 "토큰당 약 $6N$ FLOPs"(순전파 $2N$ + 역전파 $4N$)라는 공식이 나오는 것도 이 때문입니다(30장).

이런 방식을 **역방향 자동 미분(reverse-mode automatic differentiation)** 이라 합니다. 출력(손실)이 스칼라 하나이고 입력(파라미터)이 수없이 많을 때 최적입니다. 반대로 입력이 적고 출력이 많을 때는 순방향 모드가 유리합니다. 역전파 아이디어 자체는 1970년 린나인마(Linnainmaa)의 자동 미분 연구, 1974년 웨어보스(Werbos)의 박사 논문 등으로 거슬러 올라가며, 1986년 논문은 이를 다층 신경망의 표현 학습과 결합해 널리 알린 기념비적 작업으로 평가됩니다[Schmidhuber 2015].

### 순전파 값을 저장해야 한다 — 메모리의 정체

위 식에서 $\partial L/\partial W$를 계산하려면 순전파 때의 입력 $X$가 필요합니다. 그래서 학습 중에는 모든 층의 **활성값(activation)** 을 메모리에 보관해야 합니다. 대형 모델 학습에서 GPU 메모리를 가장 많이 잡아먹는 것이 바로 이 활성값이고, 일부만 저장했다가 역전파 때 다시 계산하는 **활성값 체크포인팅(gradient checkpointing)** 이 31·33장의 단골 기법인 이유입니다. 추론에는 역전파가 없으므로 활성값을 버려도 됩니다 — 학습이 추론보다 훨씬 많은 메모리를 쓰는 근본 이유입니다.

## 13.5 실습: 100줄로 만드는 자동 미분 엔진 💻

안드레이 카파시(Andrej Karpathy)가 교육용으로 공개한 **micrograd**는 스칼라 단위 자동 미분 엔진을 약 100줄로 구현해 역전파의 본질을 보여 줍니다. `code/micrograd_mlp.py`는 그 구조를 따라 처음부터 다시 작성한 것으로, 외부 라이브러리 없이 순수 파이썬만 씁니다.

핵심은 `Value` 클래스입니다. 연산을 할 때마다 결과 노드가 **자기를 만든 부모 노드**와 **자기 기울기를 부모에게 나눠 주는 규칙**(`_backward`)을 기억합니다.

```python
def __mul__(self, other):
    out = Value(self.data * other.data, (self, other), '*')
    def _backward():                      # 곱셈: 상대편 값을 곱해 보낸다
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad
    out._backward = _backward
    return out
```

`backward()`는 그래프를 **위상 정렬(topological sort)** 해서 출력부터 거꾸로 각 노드의 `_backward`를 호출합니다. 위상 정렬이 필요한 이유는, 어떤 노드의 기울기를 부모에게 보내기 전에 그 노드를 사용한 **모든** 자식에게서 기울기가 다 모여야 하기 때문입니다.

```python
def backward(self):
    topo, seen = [], set()
    def build(v):
        if v not in seen:
            seen.add(v); [build(c) for c in v._prev]; topo.append(v)
    build(self); self.grad = 1.0
    for v in reversed(topo): v._backward()
```

이 위에 `Neuron`(가중치 리스트 + 편향 + tanh), `MLP`(뉴런 층의 리스트)를 얹으면 끝입니다. 스크립트는 세 가지를 확인합니다.

1. 그림 13-2의 예제를 엔진으로 계산하고 손으로 푼 해석해와 비교한다.
2. **기울기 검사(gradient check)**: 중앙 차분 $\frac{f(x+h)-f(x-h)}{2h}$로 구한 수치 미분과 비교한다. 직접 만든 층의 역전파를 디버깅할 때 실무에서도 쓰는 방법입니다.
3. 두 개의 반달 모양(moons)으로 섞인 2차원 점 100개를 2→16→16→1 MLP(파라미터 337개)로 분류한다. 손실은 평균제곱오차, 옵티마이저는 손으로 쓴 경사하강법(`p.data -= lr * p.grad`)입니다.

실제 실행 결과(Apple Silicon CPU, 순수 파이썬)입니다.

```
[검산] f=0.9993  df/da=-0.0040  df/db=0.0027  df/dc=0.0013
       해석해 df/da = (1-tanh^2(4))*b = -0.0040
[수치미분] df/da ~ -0.0040
파라미터 수: 337
step  0  loss 0.4614  acc 0.86
step 10  loss 0.2689  acc 0.93
step 20  loss 0.1968  acc 0.94
step 30  loss 0.3138  acc 0.90
step 40  loss 0.0692  acc 0.98
step 50  loss 0.0326  acc 1.00
step 59  loss 0.0294  acc 1.00
```

몇 가지 관찰할 점이 있습니다.

- 엔진의 기울기, 해석해, 수치 미분이 소수점 넷째 자리까지 일치합니다. 우리 엔진이 맞다는 증거입니다.
- 30스텝 근처에서 손실이 0.1968 → 0.3138로 **오히려 튀었습니다**. 학습률 0.5가 이 지점에서는 너무 커서 골짜기를 넘어가 버린 것입니다. 스크립트는 40스텝부터 학습률을 0.1로 낮추는데, 그 뒤로 손실이 안정적으로 줄어듭니다. 5장에서 다룬 학습률 스케줄의 필요성을 작은 규모로 체험한 셈입니다.
- 스칼라 하나하나를 파이썬 객체로 다루므로 매우 느립니다. 100개 점 × 337개 파라미터에서도 스텝마다 수만 개의 노드가 생깁니다. PyTorch는 같은 일을 **텐서 단위**로, C++/CUDA 커널로 처리해 수십억 배 큰 규모를 감당합니다. 그러나 원리는 이 100줄과 완전히 같습니다.

> 💡 **직접 해 보기** — `Value`에 `relu`와 `exp`를 추가해 보세요. `relu`의 `_backward`는 `self.grad += (out.data > 0) * out.grad` 한 줄입니다. 그런 다음 같은 계산을 PyTorch 텐서(`requires_grad=True`)로 해서 `.grad`가 같은지 비교해 보세요.

## 13.6 PyTorch의 autograd는 어떻게 다른가 🟡

micrograd와 PyTorch autograd의 구조는 놀랍도록 같습니다. 텐서에 `requires_grad=True`가 붙으면 연산마다 `grad_fn` 노드가 기록되고(**define-by-run**, 실행하면서 그래프를 만든다), `loss.backward()`가 위상 순서로 거슬러 올라갑니다.

| 항목 | micrograd(실습) | PyTorch autograd |
|---|---|---|
| 단위 | 스칼라 | 텐서(행렬·다차원 배열) |
| 그래프 생성 | 연산 시 동적으로 | 연산 시 동적으로(`torch.compile`은 정적 그래프로 최적화) |
| 국소 미분 | `_backward` 클로저 | 연산별 C++ backward 커널 |
| 기울기 누적 | `+=` | `+=` (그래서 `zero_grad()` 필요) |
| 메모리 관리 | 없음 | 역전파 후 그래프 해제, 체크포인팅 지원 |
| 고차 미분 | 없음 | `create_graph=True`로 가능 |

JAX는 같은 아이디어를 함수 변환(`jax.grad`)으로 표현하고, TensorFlow 1.x는 그래프를 먼저 정의한 뒤 실행하는 define-and-run 방식이었습니다. 2017년 이후 연구계가 PyTorch로 크게 이동한 데에는 "파이썬 코드처럼 디버깅되는" define-by-run의 편리함이 컸습니다.

### 학습 루프의 다섯 줄

어떤 프레임워크든 신경망 학습은 다음 다섯 단계의 반복입니다. 이 책의 모든 실습 코드에서 이 패턴을 다시 보게 될 것입니다.

```python
for x, y in loader:
    pred = model(x)                 # 1. 순전파
    loss = loss_fn(pred, y)         # 2. 손실 계산
    opt.zero_grad()                 # 3. 이전 기울기 지우기
    loss.backward()                 # 4. 역전파 — 모든 파라미터의 .grad 채우기
    opt.step()                      # 5. 옵티마이저가 파라미터 갱신(5장)
```

## 13.7 연구자 노트: 역전파의 한계와 대안 🔴

- **생물학적 타당성** — 뇌는 순전파와 정확히 대칭인 가중치($W^\top$)로 오차를 거꾸로 보내지 않는 것으로 보입니다('가중치 운반 문제'). 무작위 고정 행렬로 오차를 보내도 학습이 된다는 **피드백 정렬(feedback alignment)** [Lillicrap 2016], 힌턴이 제안한 순전파 두 번으로 학습하는 **Forward-Forward 알고리즘**[Hinton 2022] 등이 대안으로 연구되지만, 대규모 성능에서는 아직 역전파를 따라잡지 못했습니다.
- **기울기 소실·폭발** — 연쇄 법칙은 곱셈의 연쇄입니다. 층마다 국소 미분이 1보다 작으면 깊이에 따라 지수적으로 사라지고, 크면 폭발합니다. 시그모이드의 미분 최댓값은 0.25이므로 시그모이드만 10층 쌓으면 기울기가 최대 $0.25^{10}\approx 10^{-6}$배로 줄 수 있습니다. 1990년대 깊은 망 학습이 어려웠던 핵심 이유이며, 17장의 초기화·정규화·잔차 연결이 바로 이 문제에 대한 해답입니다. RNN에서는 시간 축으로 같은 문제가 생깁니다(15장).
- **메모리-계산 절충** — 역방향 모드는 활성값 저장이 필수이므로, 매우 깊거나 긴 시퀀스에서는 메모리가 병목입니다. 체크포인팅은 $O(\sqrt{L})$ 메모리로 줄이는 대신 순전파를 한 번 더 합니다[Chen 2016]. 가역(reversible) 신경망은 출력에서 입력을 복원해 활성값 저장 자체를 없애려는 시도입니다.
- **영차(zeroth-order) 최적화** — 기울기 없이 손실값만으로 학습하는 방법(MeZO 등)은 역전파 메모리가 없어서 LLM 미세조정에 일부 시도되지만, 수렴 속도는 훨씬 느립니다.

> 🛡 **안전·보안 박스 — 기울기는 정보를 새어 나가게 한다**
>
> - **기울기 반전(gradient inversion)**: 연합학습(federated learning)에서 클라이언트가 원본 데이터 대신 기울기만 서버로 보내도, 그 기울기로부터 학습 이미지나 문장을 상당 부분 복원할 수 있다는 연구가 있습니다[Zhu 2019]. "기울기만 공유하니 안전하다"는 가정은 틀렸습니다. 방어로는 차분 프라이버시(DP-SGD, 63장), 보안 집계(secure aggregation), 큰 배치 집계가 쓰입니다.
> - **적대적 예제**: 역전파는 파라미터뿐 아니라 **입력**에 대한 기울기도 계산할 수 있습니다. 이를 이용하면 사람 눈에는 같은데 모델은 오분류하는 입력을 만들 수 있습니다(64장). 같은 도구가 모델 해석(돌출 맵, 61장)에도 쓰인다는 점에서 기술 자체는 중립적입니다.
> - **수치 안정성 버그**: 사용자 정의 backward를 잘못 구현하면 학습이 조용히 틀어집니다. 새 연산을 만들 때는 `torch.autograd.gradcheck`로 수치 미분과 비교하는 습관을 들이세요.

## 정리

- MLP는 '선형 변환 + 비선형 활성화'를 층층이 쌓은 것이다. 비선형이 없으면 아무리 쌓아도 선형 모델 하나다.
- 보편 근사 정리는 표현 가능성을 보장할 뿐, 학습 가능성·일반화는 보장하지 않는다.
- 역전파 = 계산 그래프 위에서 연쇄 법칙을 출력→입력 방향으로 적용하는 것. 덧셈은 기울기를 복사하고, 곱셈은 상대편 값을 곱해 보내며, 갈래길에서는 기울기를 더한다.
- 역전파 비용은 순전파의 약 2배로 파라미터 수와 무관한 상수 배다. 대신 순전파 활성값을 저장해야 해서 메모리를 많이 쓴다.
- 100줄짜리 micrograd와 PyTorch autograd는 규모만 다를 뿐 원리가 같다.

## 확인 문제

1. (🟢) 공장 비유에서 '마지막 작업대부터 거꾸로 따져 보는 것'이 신경망의 어떤 과정에 해당하는가? 왜 앞에서부터가 아니라 뒤에서부터 계산하는 것이 효율적인가?
2. (🟢) 활성화 함수 없이 선형층만 100개 쌓은 신경망은 선형층 몇 개와 표현력이 같은가?
3. (🟡) $f = (x\cdot y + x)^2$에서 $x=1, y=2$일 때 계산 그래프를 그리고 역전파로 $\partial f/\partial x$, $\partial f/\partial y$를 구하라. 갈래길에서 기울기를 더해야 하는 지점은 어디인가?
4. (🟡) 선형층 $Y=XW$에서 $\partial L/\partial W = X^\top(\partial L/\partial Y)$가 되는 이유를 텐서 모양만으로 설명하라.
5. (🟡) 실습에서 30스텝 근처 손실이 일시적으로 증가한 이유는? 학습률을 처음부터 0.1로 두면 어떻게 될지 예측하고 실제로 실행해 보라.
6. (🔴) 파라미터 수 $N$인 모델에서 수치 미분으로 전체 기울기를 구하는 비용과 역전파 비용을 순전파 횟수로 비교하라. 순방향 모드 자동 미분이 더 유리한 상황은 언제인가?

## 참고문헌

- [Rosenblatt 1958] Rosenblatt, F. *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain.* Psychological Review 65(6).
- [Minsky 1969] Minsky, M., Papert, S. *Perceptrons.* MIT Press.
- [Rumelhart 1986] Rumelhart, D. E., Hinton, G. E., Williams, R. J. *Learning Representations by Back-propagating Errors.* Nature 323.
- [Cybenko 1989] Cybenko, G. *Approximation by Superpositions of a Sigmoidal Function.* Mathematics of Control, Signals and Systems 2.
- [Hornik 1989] Hornik, K., Stinchcombe, M., White, H. *Multilayer Feedforward Networks are Universal Approximators.* Neural Networks 2(5).
- [Nair 2010] Nair, V., Hinton, G. E. *Rectified Linear Units Improve Restricted Boltzmann Machines.* ICML.
- [Hendrycks 2016] Hendrycks, D., Gimpel, K. *Gaussian Error Linear Units (GELUs).* arXiv:1606.08415.
- [Shazeer 2020] Shazeer, N. *GLU Variants Improve Transformer.* arXiv:2002.05202.
- [Schmidhuber 2015] Schmidhuber, J. *Deep Learning in Neural Networks: An Overview.* Neural Networks 61.
- [Chen 2016] Chen, T. et al. *Training Deep Nets with Sublinear Memory Cost.* arXiv:1604.06174.
- [Lillicrap 2016] Lillicrap, T. P. et al. *Random Synaptic Feedback Weights Support Error Backpropagation for Deep Learning.* Nature Communications 7.
- [Hinton 2022] Hinton, G. *The Forward-Forward Algorithm: Some Preliminary Investigations.* arXiv:2212.13345.
- [Zhu 2019] Zhu, L., Liu, Z., Han, S. *Deep Leakage from Gradients.* NeurIPS.

## 더 읽을거리

- Karpathy, A. *micrograd* (GitHub 공개 저장소)와 강의 "The spelled-out intro to neural networks and backpropagation".
- Goodfellow, Bengio, Courville. *Deep Learning*, 6장 "Deep Feedforward Networks". MIT Press, 2016.
