# 15장. 순환 신경망·LSTM·GRU·Seq2Seq {#ch15}

> **한 줄 요약** — 순환 신경망은 같은 계산을 시간 순서대로 반복하며 '지금까지의 요약'을 들고 다니는 모델이고, LSTM은 그 요약이 금방 지워지지 않도록 게이트로 기억을 지키는 장치를 달았다. 이 계보의 한계가 곧 트랜스포머의 출발점이 되었다.
>
> 난이도: 🟢 15.1 · 🟡 15.2–15.6 · 🔴 15.7

## 15.1 책을 읽으며 메모하는 학생 🟢

긴 소설을 읽는 학생을 생각해 봅시다. 학생은 한 문장씩 읽을 때마다 손바닥만 한 메모지 한 장에 "지금까지 줄거리"를 고쳐 씁니다. 새 문장을 읽으면 메모를 보고, 문장을 이해하고, 메모를 다시 고칩니다. 메모지는 한 장뿐이니 중요한 것만 남기고 나머지는 지워야 합니다.

**순환 신경망(RNN, recurrent neural network)** 이 바로 이 학생입니다. 메모지는 **은닉 상태(hidden state)** 라 부르는 벡터이고, 매 시점 같은 규칙(같은 가중치)으로 "이전 메모 + 새 입력 → 새 메모"를 계산합니다. 문장 길이가 10이든 1,000이든 같은 모델을 쓸 수 있다는 점이 MLP와 다릅니다.

그런데 문제가 있습니다. 메모를 너무 자주 고쳐 쓰다 보면, 1장에서 등장한 범인의 이름이 300쪽에 이르러서는 흔적도 없이 사라집니다. 그래서 등장한 것이 **LSTM**입니다. LSTM 학생은 메모지 옆에 **중요 사항 노트**를 따로 두고, 세 가지 규칙을 지킵니다. "지울 것만 골라 지운다(망각 게이트), 새로 적을 것만 골라 적는다(입력 게이트), 지금 필요한 것만 꺼내 본다(출력 게이트)."

## 15.2 RNN: 같은 셀을 시간 방향으로 펼치기 🟡

입력 시퀀스 $x_1, x_2, \dots, x_T$에 대해 가장 단순한 RNN(엘먼 RNN)[Elman 1990]은

$$h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h),\qquad y_t = W_{hy} h_t + b_y$$

입니다. 텐서 모양으로는 입력 $[B, T, D]$, 은닉 상태 $[B, H]$, 출력 $[B, T, V]$입니다. 핵심은 **모든 시점이 같은 $W_{xh}, W_{hh}$를 공유**한다는 것입니다. CNN이 공간 방향으로 가중치를 공유했다면, RNN은 시간 방향으로 공유합니다.

이 순환을 시간 축으로 **펼치면(unroll)** $T$층짜리 깊은 신경망이 됩니다. 학습은 이 펼친 그래프에 13장의 역전파를 그대로 적용하는데, 이를 **시간에 따른 역전파(BPTT, backpropagation through time)** 라 합니다. 긴 시퀀스는 메모리 때문에 일정 길이로 잘라 역전파하는 **잘린 BPTT(truncated BPTT)** 를 씁니다. 실습 코드에서 64자씩 잘라 학습하는 것이 그 예입니다.

### RNN으로 할 수 있는 일

| 구조 | 입력→출력 | 예 |
|---|---|---|
| 일대다 | 벡터 → 시퀀스 | 이미지 캡션 생성 |
| 다대일 | 시퀀스 → 벡터 | 감성 분류 |
| 다대다(동기) | 각 시점마다 출력 | 품사 태깅, 문자 언어모델 |
| 다대다(비동기) | 시퀀스 → 다른 길이 시퀀스 | 번역(Seq2Seq, 15.5절) |

### 기울기 소실: 왜 단순 RNN은 멀리 기억하지 못하나

시점 $T$의 손실이 시점 $t$의 은닉 상태에 주는 영향은

$$\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \operatorname{diag}\!\left(1-h_k^2\right) W_{hh}$$

처럼 **같은 행렬 $W_{hh}$가 반복해서 곱해집니다**. $W_{hh}$의 가장 큰 특잇값이 1보다 작으면(그리고 tanh 미분은 1 이하이므로) 거리가 멀어질수록 기울기가 지수적으로 0에 가까워집니다(**기울기 소실**). 1보다 크면 폭발합니다. 호흐라이터(Hochreiter)의 1991년 학위 논문과 벤지오(Bengio) 등의 1994년 논문[Bengio 1994]이 이 문제를 정식화했습니다. 결과적으로 단순 RNN은 10~20단계 이상 떨어진 의존 관계를 배우기 어렵습니다.

폭발 쪽은 비교적 쉽게 막을 수 있습니다. 기울기 벡터의 노름이 임계값을 넘으면 비율을 유지한 채 줄이는 **기울기 클리핑(gradient clipping)** [Pascanu 2013]입니다. 실습 코드의 `clip_grad_norm_(..., 1.0)`이 그것이며, 오늘날 LLM 학습에서도 기본 설정입니다(32장). 소실 쪽은 구조를 바꿔야 했습니다.

## 15.3 LSTM: 기억의 컨베이어 벨트 🟡

1997년 호흐라이터와 슈미트후버(Schmidhuber)가 제안한 **LSTM(long short-term memory)** [Hochreiter 1997]의 핵심 아이디어는 은닉 상태와 별도로 **셀 상태(cell state)** $c_t$라는 고속도로를 두고, 그 위에서는 **곱셈 한 번과 덧셈 한 번**만 일어나게 하는 것입니다.

![그림 15-1. LSTM 셀의 게이트 회로. 위쪽 초록 선이 셀 상태(장기 기억)이고, 망각·입력·출력 게이트가 정보의 출입을 조절한다.](figures/01-lstm-gates.svg)

게이트는 모두 "이전 은닉 상태와 현재 입력을 보고 0~1 사이 값을 내는 시그모이드"입니다.

$$\begin{aligned}
f_t &= \sigma(W_f[h_{t-1}, x_t] + b_f) &&\text{망각 게이트: 이전 기억을 얼마나 남길까}\\
i_t &= \sigma(W_i[h_{t-1}, x_t] + b_i) &&\text{입력 게이트: 새 정보를 얼마나 적을까}\\
\tilde c_t &= \tanh(W_c[h_{t-1}, x_t] + b_c) &&\text{후보 기억: 적을 내용}\\
o_t &= \sigma(W_o[h_{t-1}, x_t] + b_o) &&\text{출력 게이트: 얼마나 꺼내 볼까}\\
c_t &= f_t\odot c_{t-1} + i_t\odot \tilde c_t\\
h_t &= o_t\odot \tanh(c_t)
\end{aligned}$$

왜 이것이 기울기 소실을 막을까요? $\partial c_t/\partial c_{t-1} = f_t$ (원소별)입니다. 망각 게이트가 1에 가까우면 기울기가 **거의 그대로** 과거로 흘러갑니다. 단순 RNN처럼 같은 행렬이 반복해서 곱해지지 않고, 상황에 따라 모델이 스스로 '얼마나 오래 기억할지'를 정합니다. 이 덧셈 경로는 14장의 잔차 연결 $y = x + F(x)$와 같은 원리입니다. 실제로 망각 게이트는 원 논문이 아니라 2000년 게르스(Gers) 등이 추가한 것이며[Gers 2000], 망각 게이트 편향을 1 정도로 초기화하면 학습 초기에 기억을 잘 보존해 도움이 된다는 경험칙이 있습니다[Jozefowicz 2015].

### GRU: 더 단순한 사촌

2014년 조경현(Kyunghyun Cho) 등이 제안한 **GRU(gated recurrent unit)** [Cho 2014]는 셀 상태와 은닉 상태를 하나로 합치고 게이트를 두 개로 줄였습니다.

$$z_t = \sigma(W_z[h_{t-1},x_t]),\quad r_t = \sigma(W_r[h_{t-1},x_t]),\quad \tilde h_t = \tanh(W[r_t\odot h_{t-1}, x_t]),\quad h_t = (1-z_t)\odot h_{t-1} + z_t\odot\tilde h_t$$

갱신 게이트 $z_t$ 하나가 "옛것을 얼마나 남기고 새것을 얼마나 넣을지"를 동시에 정합니다. 파라미터가 LSTM의 약 3/4이며, 여러 과제를 비교한 연구에서 둘의 성능은 과제에 따라 엇갈려 뚜렷한 우열이 없었습니다[Chung 2014; Jozefowicz 2015].

| 모델 | 게이트 수 | 상태 | 파라미터(입력 $D$, 은닉 $H$) |
|---|---|---|---|
| 단순 RNN | 0 | $h$ | $H(D+H+1)$ |
| GRU | 2 (+후보) | $h$ | $3H(D+H+1)$ 내외 |
| LSTM | 3 (+후보) | $h, c$ | $4H(D+H+1)$ 내외 |

## 15.4 실습: 문자 단위 언어모델 💻

**언어모델(language model)** 은 "지금까지의 글자(또는 토큰)를 보고 다음 글자를 맞히는" 모델입니다. 카파시의 유명한 블로그 글 "The Unreasonable Effectiveness of Recurrent Neural Networks"(2015)가 셰익스피어와 리눅스 소스 코드를 문자 단위 LSTM으로 생성해 큰 반향을 일으켰는데, 이 과제는 GPT의 다음 토큰 예측(24장)과 목표가 완전히 같습니다. 다른 점은 모델이 RNN이냐 트랜스포머냐, 단위가 문자냐 토큰이냐뿐입니다.

`code/char_lstm.py`는 저작권 문제가 없도록 직접 지은 짧은 한국어 문장들("고양이는 창가에서 낮잠을 잔다." 등)과, 주어·장소·행동을 무작위로 조합한 문장 600개로 작은 말뭉치를 만듭니다. 그 위에서 **같은 크기**(임베딩 64, 은닉 192)의 RNN, GRU, LSTM을 800스텝씩 학습하고 비교합니다.

```python
class CharRNN(nn.Module):
    def __init__(s, kind):
        super().__init__(); s.emb = nn.Embedding(V, 64)
        s.rnn = {'rnn': nn.RNN, 'gru': nn.GRU, 'lstm': nn.LSTM}[kind](64, 192, batch_first=True)
        s.out = nn.Linear(192, V)
    def forward(s, x, h=None): y, h = s.rnn(s.emb(x), h); return s.out(y), h
```

학습은 64자 길이 조각 64개를 무작위로 뽑아, 각 위치에서 다음 글자를 맞히는 교차 엔트로피 손실(3장)을 줄입니다. 생성할 때는 프롬프트 "고양이는 "를 넣고, 출력 확률을 온도 0.8로 조정한 뒤 한 글자씩 샘플링해 다시 입력합니다(**자기회귀 생성**). 은닉 상태 `h`를 계속 넘겨주기 때문에 이미 처리한 앞부분을 다시 계산하지 않습니다. 이것은 트랜스포머의 KV 캐시(43장)와 같은 역할입니다.

실제 실행 결과입니다.

```
말뭉치 14618자, 어휘 85개 문자, 장치 mps
[RNN ] loss 1:4.441  100:0.287  200:0.267  400:0.240  800:0.240  (8s)
   샘플: 고양이는 부엌에서 밥을 먹는다. 강아지는 운동장에서 노래를 부른다. 고양이는 마당에서 책을 읽는다. 선생님은 마당에서
[GRU ] loss 1:4.436  100:0.301  200:0.279  400:0.261  800:0.213  (10s)
   샘플: 고양이는 부엌에서 밥을 먹는다. 강아지는 운동장에서 낮잠을 잔다. 강아지는 마당에서 꼬리를 흔든다. 우리는 도서관에서
[LSTM] loss 1:4.445  100:0.310  200:0.240  400:0.209  800:0.174  (4s)
   샘플: 고양이는 부엌에서 밥을 먹는다. 강아지는 운동장에서 그림을 그린다. 선생님은 운동장에서 그림을 그린다. 강아지는 운동
```

몇 가지를 읽어 낼 수 있습니다(Apple Silicon MPS, 모델당 수 초).

- **첫 스텝 손실 약 4.44**는 문자 85개 중 무작위로 찍을 때의 $\ln 85\approx4.44$와 일치합니다. 손실 값의 '기준점'을 아는 습관은 버그를 찾는 데 큰 도움이 됩니다.
- **800스텝 후 손실은 RNN 0.240, GRU 0.213, LSTM 0.174**로 게이트가 있는 모델이 낮습니다. 단순 RNN은 400스텝 이후 0.240에서 더 내려가지 못했습니다. 이 말뭉치의 문장은 짧아서(10~20자) 먼 거리 의존이 거의 없으므로 차이가 크지 않지만, 문장 사이 패턴('주어-장소-행동'의 조합 규칙과 반복되는 기본 문단)을 더 오래 기억해야 하는 부분에서 게이트의 이점이 손실 차이로 나타납니다.
- **세 모델 모두 문법적으로 완벽한 문장을 만들었습니다.** 글자 단위로 학습했는데도 띄어쓰기, 조사('는', '에서', '을'), 마침표를 정확히 배웠습니다. 동시에 '강아지는 운동장에서 노래를 부른다'처럼 학습 데이터의 부품을 새로 조합한 문장도 만듭니다. 이 말뭉치에서 주어·장소·행동이 무작위로 조합되었으므로 모델이 그 '규칙'을 배웠다고 볼 수 있습니다.
- 세 샘플이 모두 "고양이는 부엌에서 밥을 먹는다."로 시작하는 것은 같은 시드로 샘플링했고, 이 문장이 말뭉치에서 확률이 높은 경로이기 때문입니다. 시드나 온도를 바꾸면 다른 문장이 나옵니다.
- 작은 말뭉치를 20번 반복해 넣었기 때문에 모델은 상당 부분을 **암기**하고 있습니다. 손실이 낮다고 일반화가 잘 된 것은 아니며, 제대로 평가하려면 학습에 쓰지 않은 검증 텍스트의 손실을 따로 재야 합니다(6장).

### 온도와 샘플링

온도 $\tau$는 로짓을 나눈 뒤 소프트맥스를 취하는 값입니다($p_i \propto e^{z_i/\tau}$). $\tau\to0$이면 가장 확률 높은 글자만 고르는 탐욕 디코딩이 되어 같은 문장을 반복하기 쉽고, $\tau$가 크면 다양하지만 엉뚱한 글자가 섞입니다. 이 손잡이는 오늘날 LLM API의 `temperature` 파라미터와 정확히 같습니다.

## 15.5 Seq2Seq: 번역을 배우는 두 개의 RNN 🟡

![그림 15-2. 인코더-디코더(Seq2Seq). 인코더의 마지막 은닉 상태 하나(문맥 벡터)가 문장 전체의 의미를 담아 디코더에 전달된다.](figures/02-seq2seq.svg)

2014년 구글의 서츠케버·비냘스(Vinyals)·르(Le)[Sutskever 2014]와 조경현 등[Cho 2014]은 거의 동시에 **인코더-디코더(encoder-decoder)**, 흔히 **Seq2Seq**라 부르는 구조를 발표했습니다.

1. **인코더** RNN이 입력 문장("나는 학생이다")을 한 단어씩 읽어 마지막 은닉 상태 $c$를 만듭니다.
2. **디코더** RNN은 $c$를 초기 상태로 받아, 특수 토큰 `<시작>`부터 출발해 한 단어씩 번역문("I am a student")을 생성합니다. 직전에 생성한 단어를 다음 입력으로 씁니다.

학습 때는 디코더에 모델이 생성한 단어 대신 **정답 단어**를 입력으로 넣는데, 이를 **교사 강요(teacher forcing)** 라 합니다. 학습이 빠르고 안정적이지만, 추론 때는 자기 출력을 입력으로 쓰므로 학습-추론 불일치(**노출 편향**, exposure bias)가 생깁니다. 서츠케버 등은 입력 문장을 **거꾸로** 넣으면 성능이 크게 오른다는 요령도 보고했는데, 문장 앞부분의 단어와 번역문의 앞부분 사이 거리가 가까워지기 때문이었습니다. 이 요령 자체가 "멀리 떨어진 정보를 전달하기 어렵다"는 문제를 드러냅니다.

디코딩할 때는 매 단계 가장 확률 높은 단어만 고르는 대신, 상위 $k$개 후보 문장을 유지하며 진행하는 **빔 탐색(beam search)** 을 썼습니다. 2016년 구글 번역은 8층 LSTM 인코더·디코더에 어텐션을 더한 GNMT[Wu 2016]로 전환하며 번역 품질을 크게 높였다고 발표했고, 이것이 신경망 기계 번역이 대중 서비스에 들어간 대표 사례가 되었습니다.

### 병목: 벡터 하나에 문장 전체를?

Seq2Seq의 근본 한계는 그림 15-2의 노란 상자, **고정 길이 문맥 벡터**입니다. 5단어짜리 문장이든 50단어짜리 문장이든 같은 크기의 벡터 하나에 담아야 합니다. 조경현 등의 분석에서 문장이 길어질수록 번역 품질이 급격히 떨어졌습니다.

2014년 바다나우(Bahdanau)·조경현·벤지오는 해법을 내놓았습니다[Bahdanau 2015]. 디코더가 단어를 하나 생성할 때마다 인코더의 **모든** 은닉 상태 $h_1,\dots,h_T$를 돌아보고, 지금 필요한 것에 가중치를 두어 섞어 쓰자는 것입니다. 이것이 **어텐션(attention)** 입니다. 3년 뒤 "어텐션만 있으면 된다(Attention Is All You Need)"며 순환 구조를 아예 없앤 트랜스포머가 등장합니다. 이 이야기는 19장에서 이어집니다.

## 15.6 RNN이 밀려난 이유, 그리고 돌아온 이유 🟡

트랜스포머가 RNN을 대체한 이유는 정확도만이 아닙니다.

| 관점 | RNN/LSTM | 트랜스포머 |
|---|---|---|
| 학습 병렬화 | 시점 $t$는 $t-1$을 기다려야 함 → 순차적 | 모든 위치를 한 번에 → GPU 친화적 |
| 먼 거리 의존 | 경로 길이 $O(T)$ | 경로 길이 $O(1)$ |
| 추론 시 메모리 | 상태 크기 고정 $O(1)$ | KV 캐시가 길이에 비례 $O(T)$ |
| 추론 시 계산(토큰당) | 일정 | 문맥 길이에 비례 |

학습 병렬화가 결정적이었습니다. 수천억 토큰을 학습하려면 GPU 수천 장을 쉬지 않고 돌려야 하는데, 시간 방향으로 순차적인 RNN은 그 규모를 감당하기 어려웠습니다.

그러나 표의 아래 두 줄은 RNN이 유리합니다. 문맥이 수십만 토큰으로 길어지면서 "상태 크기가 고정된 순환 모델"의 장점이 다시 주목받았고, **학습은 병렬로, 추론은 순환으로** 할 수 있는 새로운 모델들이 등장했습니다. 상태 공간 모델(SSM) 계열의 Mamba, RNN을 현대화한 RWKV, 선형 어텐션 등입니다(27장). 이들은 게이트로 기억을 선택적으로 유지한다는 LSTM의 발상을 계승하고 있습니다. 2024년에는 LSTM 원저자인 호흐라이터의 연구진이 LSTM을 확장한 **xLSTM**[Beck 2024]을 발표하기도 했습니다.

## 15.7 연구자 노트 🔴

- **양방향 RNN** — 앞→뒤와 뒤→앞 두 RNN의 은닉 상태를 이어 붙여, 각 위치가 양쪽 문맥을 모두 보게 합니다[Schuster 1997]. 생성에는 쓸 수 없지만 태깅·분류에 강했고, ELMo[Peters 2018]의 문맥 임베딩이 양방향 LSTM 언어모델이었습니다. BERT(23장)의 양방향 인코더와 같은 문제의식입니다.
- **RNN의 정규화** — 시점마다 다른 드롭아웃 마스크를 쓰면 기억이 망가집니다. 시간 방향으로 같은 마스크를 쓰는 변분 드롭아웃[Gal 2016]과, 가중치 자체에 드롭아웃을 거는 AWD-LSTM[Merity 2018]이 트랜스포머 이전 언어모델의 강력한 기준선이었습니다.
- **계산 이론** — 무한 정밀도를 가정하면 RNN은 튜링 완전하다는 고전 결과가 있지만[Siegelmann 1995], 유한 정밀도·유한 상태에서 실제로 학습 가능한 것은 훨씬 제한적입니다. 상태 크기가 고정된 모델이 긴 문맥에서 정확한 복사·검색 과제에 약하다는 분석은 SSM과 트랜스포머의 비교 연구에서도 반복됩니다(27장).

> 🛡 **안전·보안 박스 — 언어모델은 학습 데이터를 기억한다**
>
> - **암기와 유출**: 문자 단위 LSTM 언어모델조차 학습 데이터에 한 번 들어간 신용카드 번호 같은 '비밀'을 생성할 수 있다는 것이 'Secret Sharer' 연구에서 정량적으로 측정되었습니다[Carlini 2019]. 이 문제는 LLM에서 더 커집니다(63장). 학습 전 개인정보 제거, 중복 제거, 차분 프라이버시가 방어입니다.
> - **생성 텍스트의 오용**: 그럴듯한 문장을 대량 생성하는 기술은 스팸·여론 조작에 쓰일 수 있습니다. 생성물 표시와 워터마킹(65장)이 논의되는 배경입니다.
> - **샘플링 설정과 안전**: 온도를 높이면 다양성과 함께 엉뚱하거나 부적절한 출력의 확률도 올라갑니다. 서비스에서는 용도에 맞게 온도·top-p를 제한하고 출력 필터(71장)를 함께 둡니다.

## 정리

- RNN은 같은 가중치로 "이전 상태 + 현재 입력 → 새 상태"를 반복한다. 시간 방향으로 펼치면 깊은 망이 되고, BPTT로 학습한다.
- 같은 행렬이 반복해서 곱해지므로 기울기가 소실·폭발한다. 폭발은 클리핑으로, 소실은 게이트 구조로 해결했다.
- LSTM은 셀 상태 위에서 곱셈(망각)과 덧셈(입력)만 일어나게 해 기울기 고속도로를 만든다. GRU는 이를 게이트 두 개로 단순화했다.
- Seq2Seq는 인코더-디코더로 번역을 배웠지만, 고정 길이 문맥 벡터가 병목이었다. 이를 풀기 위해 어텐션이 등장했다.
- 트랜스포머는 학습 병렬화로 RNN을 대체했고, 긴 문맥 추론 효율 때문에 순환 구조는 SSM 등으로 부활하고 있다.

## 확인 문제

1. (🟢) 메모지 비유에서 '중요 사항 노트'와 세 가지 규칙은 LSTM의 무엇에 해당하는가?
2. (🟡) 입력 차원 64, 은닉 차원 192인 단층 LSTM의 파라미터 수를 구하라(PyTorch는 편향을 두 벌 둔다는 점에 주의). 같은 설정의 GRU, 단순 RNN과 비교하라.
3. (🟡) $W_{hh}$의 가장 큰 특잇값이 0.9이고 tanh 미분을 1로 근사할 때, 50단계 떨어진 시점으로 가는 기울기는 최대 몇 배로 줄어드는가?
4. (🟡) 교사 강요의 장점과 노출 편향 문제를 설명하라. 추론 시 빔 탐색은 이 문제를 해결하는가?
5. (🔴) 실습에서 은닉 크기를 64로 줄이고 시퀀스 길이를 256으로 늘렸을 때 RNN과 LSTM의 손실 차이가 어떻게 변할지 예측하고 실험하라.

## 참고문헌

- [Elman 1990] Elman, J. L. *Finding Structure in Time.* Cognitive Science 14(2).
- [Bengio 1994] Bengio, Y., Simard, P., Frasconi, P. *Learning Long-Term Dependencies with Gradient Descent is Difficult.* IEEE Transactions on Neural Networks 5(2).
- [Siegelmann 1995] Siegelmann, H. T., Sontag, E. D. *On the Computational Power of Neural Nets.* Journal of Computer and System Sciences 50(1).
- [Hochreiter 1997] Hochreiter, S., Schmidhuber, J. *Long Short-Term Memory.* Neural Computation 9(8).
- [Schuster 1997] Schuster, M., Paliwal, K. K. *Bidirectional Recurrent Neural Networks.* IEEE Transactions on Signal Processing 45(11).
- [Gers 2000] Gers, F. A., Schmidhuber, J., Cummins, F. *Learning to Forget: Continual Prediction with LSTM.* Neural Computation 12(10).
- [Pascanu 2013] Pascanu, R., Mikolov, T., Bengio, Y. *On the Difficulty of Training Recurrent Neural Networks.* ICML.
- [Cho 2014] Cho, K. et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP.
- [Chung 2014] Chung, J. et al. *Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling.* arXiv:1412.3555.
- [Sutskever 2014] Sutskever, I., Vinyals, O., Le, Q. V. *Sequence to Sequence Learning with Neural Networks.* NeurIPS.
- [Bahdanau 2015] Bahdanau, D., Cho, K., Bengio, Y. *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR.
- [Jozefowicz 2015] Jozefowicz, R., Zaremba, W., Sutskever, I. *An Empirical Exploration of Recurrent Network Architectures.* ICML.
- [Gal 2016] Gal, Y., Ghahramani, Z. *A Theoretically Grounded Application of Dropout in Recurrent Neural Networks.* NeurIPS.
- [Wu 2016] Wu, Y. et al. *Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation.* arXiv:1609.08144.
- [Merity 2018] Merity, S., Keskar, N. S., Socher, R. *Regularizing and Optimizing LSTM Language Models.* ICLR.
- [Peters 2018] Peters, M. E. et al. *Deep Contextualized Word Representations.* NAACL.
- [Carlini 2019] Carlini, N. et al. *The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks.* USENIX Security.
- [Beck 2024] Beck, M. et al. *xLSTM: Extended Long Short-Term Memory.* NeurIPS.
