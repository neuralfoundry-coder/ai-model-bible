# 24장. nanoGPT 처음부터 학습하기 {#ch24}

> **한 줄 요약** — 20~22장에서 만든 부품을 모두 모아 320만 파라미터짜리 GPT를 직접 학습시킨다. 데이터 준비 → 모델 → 학습 루프 → 생성까지 약 250줄(주석 포함), 맥북의 MPS에서 수 분이면 무작위 글자가 그럴듯한 문서로 바뀌는 과정을 눈으로 본다.
>
> 난이도: 🟢 24.1–24.2 누구나 · 🟡 24.3–24.7 대학 · 🔴 24.8 연구자

이 장은 제4부의 실습 정점입니다. 안드레이 카파시(Andrej Karpathy)가 공개한 교육용 저장소 nanoGPT와 강의 「Let's build GPT」[Karpathy 2023]는 수많은 사람에게 "GPT도 결국 이 정도 코드구나"라는 깨달음을 주었습니다. 그 정신을 따라, 이 장의 `code/nanogpt.py`는 **외부 데이터 없이**, 한 파일로, 처음부터 끝까지 GPT를 학습시킵니다.

nanoGPT의 기본 예제는 셰익스피어 희곡을 쓰지만, 우리는 저작권과 다운로드 걱정이 전혀 없는 데이터를 씁니다. 바로 **파이썬 설치본에 이미 들어 있는 표준 라이브러리의 문서 문자열(docstring)** 입니다. 파이썬을 설치한 컴퓨터라면 누구나 똑같은 44만 자 남짓의 영어 기술 문서를 갖고 있는 셈이지요(정확한 글자 수는 파이썬 버전에 따라 조금 다릅니다).

## 24.1 GPT 학습 공장 둘러보기 🟢

GPT를 학습시키는 과정은 공장의 조립 라인과 비슷합니다.

![그림 24-1. GPT 학습 조립 라인. ②~⑦을 수천 번 반복하면서 모델의 나사(가중치)를 조금씩 조인다.](figures/01-assembly-line.svg)

1. **원재료** — 텍스트를 모읍니다.
2. **토큰화** — 글자를 번호로 바꿉니다. 우리는 가장 단순한 **글자 단위** 토큰화를 씁니다(실제 모델의 BPE는 29장).
3. **배치** — 긴 텍스트에서 128글자짜리 조각 48개를 무작위로 잘라 한 묶음을 만듭니다.
4. **모델** — 22장의 블록을 4층 쌓은 GPT가 각 위치의 다음 글자를 예측합니다.
5. **채점** — 예측이 정답과 얼마나 다른지 **교차 엔트로피 손실**(3장)로 잽니다.
6. **역전파** — 손실을 줄이려면 각 가중치를 어느 방향으로 바꿔야 하는지 계산합니다(4장).
7. **갱신** — AdamW 옵티마이저(5장)가 가중치를 조금 움직입니다.

이 ②~⑦을 2,500번 반복합니다. 한 번 반복이 **한 스텝**입니다. 그리고 가끔 학습에 쓰지 않은 데이터로 **모의고사(검증)** 를 봐서, 모델이 진짜 실력을 키우는지 아니면 문제집만 외우는지 확인합니다.

## 24.2 받아쓰기 시험: 정답은 한 칸 밀기 🟢

GPT의 학습 문제는 놀랄 만큼 단순합니다. "지금까지의 글자를 보고 다음 글자 맞히기." 그러면 정답지는 어디서 구할까요? 따로 만들 필요가 없습니다. **입력을 한 칸 밀면 그게 정답**입니다.

![그림 24-2. 입력 x와 정답 y는 한 칸 차이다. 인과 마스크 덕분에 128글자 한 줄이 128개의 문제가 된다.](figures/02-shift-by-one.svg)

"Return a"라는 글에서, "R"을 보고 "e"를, "Re"를 보고 "t"를, "Ret"을 보고 "u"를 맞히는 식입니다. 20.5절의 인과 마스크가 각 위치가 자기 왼쪽만 보게 막아 주므로, 한 번의 계산으로 128개의 받아쓰기 문제를 동시에 채점할 수 있습니다. 사람이 정답을 달아 줄 필요가 없으니 이것을 **자기지도 학습(self-supervised learning)** 이라고 부릅니다. 인터넷의 모든 글이 그대로 문제집이 되는 이유입니다.

## 24.3 데이터 준비 🟡

### 내장 텍스트 모으기

파이썬의 `inspect.getdoc()`은 모듈·클래스·함수의 설명문을 돌려줍니다. 표준 라이브러리 모듈 90개 가까이를 차례로 불러와 80자 넘는 설명문을 모두 모읍니다.

```python
def builtin_corpus():
    docs = []
    for name in MODULES:                      # "os", "re", "json", ... 표준 라이브러리 목록
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        for obj in [mod] + [v for _, v in inspect.getmembers(mod)
                            if inspect.isclass(v) or inspect.isfunction(v)]:
            d = inspect.getdoc(obj)
            if d and len(d) > 80 and d not in docs:
                docs.append(d)
    text = "\n\n".join(docs)
    return "".join(c for c in text if c == "\n" or 32 <= ord(c) < 127)   # ASCII만
```

다른 텍스트로 학습하고 싶다면 `--text 파일.txt`를 주면 됩니다. 한국어로 해 보고 싶다면 한국저작권위원회 '공유마당'의 저작권 만료 문학 작품처럼 이용 조건이 분명한 텍스트를 쓰세요. 한국어는 글자 종류가 수천 개라 어휘가 커지고, 같은 크기 모델에서 손실 숫자도 달라집니다.

### 글자 ↔ 번호, 학습/검증 나누기

```python
chars = sorted(set(text))                      # 등장한 모든 글자 = 어휘
stoi = {c: i for i, c in enumerate(chars)}     # 글자 → 번호
itos = {i: c for c, i in stoi.items()}         # 번호 → 글자
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]      # 앞 90% 학습, 뒤 10% 검증
```

실행해 보면 443,648자, 어휘 96개가 나옵니다. 영어 대소문자·숫자·기호·공백·줄바꿈입니다. 뒤 10%를 검증용으로 떼어 놓았다는 점을 기억해 두세요. 모듈을 차례로 이어 붙였으므로 **검증 데이터는 학습 때 한 번도 보지 못한 모듈들의 설명문**입니다. 24.6절에서 이것이 중요해집니다.

### 배치 만들기

```python
def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - args.ctx - 1, (args.batch,))
    x = torch.stack([src[i:i + args.ctx] for i in ix])
    y = torch.stack([src[i + 1:i + args.ctx + 1] for i in ix])   # 한 칸 밀린 정답
    return x.to(device), y.to(device)
```

텐서 모양은 `x`, `y` 모두 `[B, T] = [48, 128]`입니다.

## 24.4 모델: 지금까지의 부품 총집합 🟡

모델 코드는 20~22장에서 본 것과 거의 같습니다. 이번에는 원조 GPT-2 스타일(LayerNorm, GELU, 학습형 위치)을 따랐습니다. 22장의 RMSNorm·SwiGLU·RoPE로 바꿔 보는 것은 도전 과제로 남깁니다.

```python
class CausalSelfAttention(nn.Module):              # 20장
    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.drop if self.training else 0.0)
        return self.resid_drop(self.proj(y.transpose(1, 2).reshape(B, T, D)))


class Block(nn.Module):                             # 22장 (Pre-LN)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.drop(self.wte(idx) + self.wpe(torch.arange(T, device=idx.device)))  # 21장
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))           # [B, T, 어휘]
        loss = None if targets is None else F.cross_entropy(
            logits.flatten(0, 1), targets.flatten())
        return logits, loss
```

설정은 다음과 같습니다.

| 항목 | 값 | 비고 |
|---|---|---|
| 층 수 | 4 | GPT-2 small은 12 |
| 임베딩 차원 $D$ | 256 | GPT-2 small은 768 |
| 헤드 수 | 4 | 헤드당 64차원 |
| 문맥 길이 $T$ | 128 글자 | |
| 배치 $B$ | 48 | 스텝당 6,144글자 |
| 드롭아웃 | 0.1 | 과적합 억제 |
| 파라미터 | **3,207,680** | 실행 시 출력 |

### 작지만 중요한 세 가지 디테일

1. **임베딩 공유** — `self.head.weight = self.wte.weight`. 입력 임베딩과 출력 헤드가 같은 행렬을 씁니다(22.7절). "글자를 벡터로 바꾸는 사전"과 "벡터를 글자 점수로 바꾸는 사전"을 하나로 묶어 파라미터를 아끼고 학습도 돕습니다.
2. **잔차 투영 초기화** — 잔차 스트림에 더해지는 투영(`proj`) 가중치를 $0.02/\sqrt{2L}$로 작게 시작합니다. 층이 $L$개면 잔차에 $2L$번 더해지므로, 처음에 잔차 스트림이 지나치게 커지지 않게 하려는 GPT-2의 요령입니다[Radford 2019].
3. **장치 자동 선택** — Apple 실리콘의 GPU(MPS) → NVIDIA(CUDA) → CPU 순으로 고릅니다. 코드는 한 줄도 바꿀 필요가 없습니다.

## 24.5 학습 루프 🟡

```python
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95))

def lr_at(step):                                     # 워밍업 + 코사인 감쇠
    if step < warmup:
        return args.lr * (step + 1) / warmup
    t = (step - warmup) / max(1, args.steps - warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

for step in range(args.steps + 1):
    if step % eval_every == 0:
        l = estimate()                               # 학습/검증 손실을 20배치씩 평균
        ...
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = get_batch("train")
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 폭주 방지
    opt.step()
```

거대 모델 학습 레시피(34장)의 축소판이 다 들어 있습니다.

- **AdamW와 가중치 감쇠** — 2차원 이상 가중치(행렬)에만 감쇠를 걸고, 정규화 층의 배율 같은 1차원 파라미터는 뺍니다.
- **워밍업** — 처음 100 스텝(전체의 4%) 동안 학습률을 0에서 천천히 올립니다. 22장 실습에서 본 것처럼 처음부터 큰 걸음을 걸으면 망가질 수 있습니다.
- **코사인 감쇠** — 이후 학습률을 코사인 곡선을 따라 최댓값의 10%까지 서서히 줄입니다. 처음엔 큰 걸음으로 탐색하고, 끝에는 작은 걸음으로 다듬습니다.
- **기울기 자르기** — 기울기 벡터의 전체 크기가 1을 넘으면 1로 줄입니다. 가끔 튀는 배치 하나가 학습을 망치는 것을 막는 안전벨트입니다(32장 손실 스파이크).

## 24.6 실행 결과 읽기 🟡

```bash
cd $BUILDSPACE/tmp && python -I -u chapters/24-nanogpt-from-scratch/code/nanogpt.py
```

필자의 M 시리즈 맥(MPS)에서 실제로 실행한 출력입니다. 다른 작업이 많이 돌던 상태에서 약 5분 걸렸고, 한가한 기기라면 더 빠릅니다.

```text
[데이터] 443,648자, 어휘 96개, 학습 399,283 / 검증 44,365
[모델] 파라미터 3,207,680개, 장치 mps
[시작 전 샘플] 'The PjjHmj6&uhd$OO>lkNkdm/s\nXXAbFjTM&&86u9<M6__czK>8V/;i4M%a,;kcyAV{x:U_/36616g*\nC|"'
step     0 | train 4.521 | val 4.518 | lr 1.00e-05 |    1.8s
step   250 | train 2.192 | val 2.305 | lr 9.91e-04 |   44.6s
step   500 | train 1.560 | val 1.815 | lr 9.40e-04 |   80.6s
step   750 | train 1.342 | val 1.670 | lr 8.47e-04 |  120.7s
step  1000 | train 1.221 | val 1.619 | lr 7.22e-04 |  153.8s
step  1250 | train 1.095 | val 1.618 | lr 5.79e-04 |  181.6s
step  1500 | train 0.991 | val 1.624 | lr 4.34e-04 |  208.8s
step  1750 | train 0.928 | val 1.635 | lr 3.00e-04 |  235.9s
step  2000 | train 0.881 | val 1.621 | lr 1.93e-04 |  263.0s
step  2250 | train 0.831 | val 1.676 | lr 1.24e-04 |  289.2s
step  2500 | train 0.793 | val 1.679 | lr 1.00e-04 |  311.8s
[저장] /Volumes/BuildSpace/tmp/nanogpt/ckpt.pt, loss.csv
[최종 검증 손실] 1.679  (균등 추측이면 ln(96) = 4.564)
```

### ① 출발점: 무작위 추측

0 스텝의 손실 4.52는 우연이 아닙니다. 96개 글자 중 하나를 완전히 무작위로 찍으면 교차 엔트로피는 $\ln 96 = 4.564$입니다. 학습 전 모델은 정확히 "아무것도 모르는" 상태에서 출발한다는 뜻이고, 시작 전 샘플도 `PjjHmj6&uhd$OO>`처럼 엉망입니다. **처음 손실이 $\ln(\text{어휘 크기})$ 근처인지 확인하는 것**은 실전에서도 쓰는 간단한 점검법입니다. 이보다 훨씬 크면 초기화가 잘못된 것입니다.

### ② 학습 곡선과 과적합

![그림 24-3. 실제 실행 기록으로 그린 학습 곡선. 1,250 스텝 이후 검증 손실은 더 내려가지 않고 학습 손실만 계속 내려간다(음영).](figures/04-loss-curve.svg)

처음 1,000 스텝 동안 두 손실이 함께 가파르게 떨어집니다. 모델이 단어의 철자, 공백 규칙, 문서의 형식을 배우는 구간입니다. 그런데 1,250 스텝(검증 1.618)을 지나면 **검증 손실은 멈추고 학습 손실만 계속 내려갑니다.** 최종적으로 학습 0.79, 검증 1.68로 격차가 두 배 넘게 벌어졌습니다.

6장에서 배운 **과적합(overfitting)** 입니다. 40만 자는 320만 파라미터 모델에게 작은 문제집이라, 2,500 스텝 동안 같은 구절을 여러 번 보면서 내용을 외워 버립니다(스텝당 6,144자 × 2,500 = 약 1,500만 자, 즉 데이터를 약 38번 반복). 게다가 검증 데이터는 다른 모듈의 문서이니, 외운 내용이 그대로 통하지 않습니다.

이 그림에서 배울 실전 교훈은 세 가지입니다.

- **검증 손실이 최저일 때의 체크포인트를 쓴다**(조기 종료, early stopping).
- **데이터를 늘린다** — 거대 모델은 보통 데이터를 1~몇 번만 봅니다. 30장의 스케일링 법칙이 "모델 크기와 데이터 양을 함께 키우라"고 말하는 이유입니다.
- **규제를 강화한다** — 드롭아웃을 0.2로 올리거나 모델을 줄여 볼 수 있습니다(도전 과제).

### ③ 생성 결과

학습이 끝난 모델에 "Return the "와 "class "로 시작하는 글을 이어 쓰게 한 실제 출력입니다(온도 0.8, top-k 40).

```text
[생성 1]
Return the string are system.

Classes:

>>> pdb.name
'/bar/foo'
>>> c.value
'/bar/foo/bar/bar/foo/'

Return a command line string are returned immediately returned by the
bounded sequences in file.  If mode is embered syntax by an argument individual
argument set to spaces this to a new combine object to and

[생성 2]
class support for a simply use code
instead of *interval* is the similar to provide types are
passed by action's to the setting streaw file object.

Returns an iterator with a URL thread method on the class differs
provided by place() -- recent
indicates a string mapping a string connect to a string conta
```

글자 96개만 알던 모델이 5분 만에 배운 것들을 살펴봅시다.

- **철자** — `string`, `returned`, `iterator`, `method` 같은 단어를 정확히 씁니다. `embered`, `streaw`처럼 그럴듯한 가짜 단어도 섞여 있습니다.
- **문서 형식** — `Classes:` 같은 제목, 빈 줄로 나뉜 문단, `>>>`로 시작하는 doctest 예제와 그 아래 따옴표로 둘러싼 결과값까지, 파이썬 문서의 **구조**를 흉내 냅니다.
- **문체** — "Returns an iterator with…", "passed by…"처럼 API 문서 특유의 말투가 나옵니다.
- **의미는 없다** — 문법적으로 그럴듯하지만 내용은 말이 되지 않습니다. 320만 파라미터·44만 자로 배울 수 있는 것은 여기까지입니다. 같은 구조를 수천 배 키우고, 수만 배의 데이터를 주면 GPT-2, GPT-3가 됩니다.

> **재현성 메모** — 무작위 시드를 고정했지만, MPS·CUDA·CPU의 연산 순서 차이와 PyTorch 버전에 따라 숫자와 생성 문장은 달라질 수 있습니다. 손실이 4.5 근처에서 출발해 검증 1.6~1.7 근처에 머무는 경향은 같아야 합니다.

## 24.7 생성은 주사위 굴리기 🟡

모델이 내놓는 것은 "다음 글자의 확률 분포"입니다. 실제 글자를 고르려면 그 분포 모양대로 만든 **주사위**를 굴려야 하지요. 주사위 모양을 조절하는 손잡이가 두 개 있습니다.

![그림 24-4. 온도와 top-k. 온도가 높으면 주사위가 평평해져 엉뚱한 글자가 자주 나오고, top-k는 상위 k개 밖의 면을 아예 지운다.](figures/03-sampling-dice.svg)

```python
@torch.no_grad()
def generate(self, idx, n, temperature=0.8, top_k=40):
    for _ in range(n):
        logits, _ = self(idx[:, -self.ctx:])          # 최근 128글자만 본다
        logits = logits[:, -1] / temperature          # 마지막 위치의 점수 ÷ 온도
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")   # top-k 밖은 지움
        idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)], 1)
    return idx
```

- **온도(temperature)** — 점수를 온도로 나눈 뒤 softmax합니다. 온도가 1보다 작으면 1등이 더 두드러지고(보수적), 크면 분포가 평평해집니다(창의적이지만 엉뚱). 온도를 0에 가깝게 하면 늘 1등만 고르는 **탐욕 디코딩**이 되는데, 같은 구절을 무한 반복하는 일이 잦습니다.
- **top-k** — 상위 $k$개 후보만 남깁니다. 확률은 낮지만 0은 아닌 수많은 엉뚱한 후보가 가끔 뽑혀 글을 망치는 것을 막습니다. 누적 확률이 $p$가 될 때까지만 남기는 **top-p(뉴클리어스) 샘플링**[Holtzman 2020]도 널리 쓰입니다.

이 생성 루프는 매 글자마다 전체 문맥을 처음부터 다시 계산합니다. 실제 서비스는 25.3절의 KV 캐시로 이전 계산을 재사용합니다(43장).

## 24.8 연구자 노트: 여기서 GPT-2까지 🔴

- **토크나이저** — 글자 단위 대신 BPE(29장)를 쓰면 같은 문맥 길이에 3~4배 많은 내용이 들어가고, 모델이 철자 대신 의미에 용량을 쓸 수 있습니다. 대신 어휘가 수만 개가 되어 임베딩·출력층이 커집니다.
- **규모** — GPT-2 small(1억 2,400만 파라미터, 12층·768차원)을 OpenWebText로 재현하는 것이 nanoGPT 저장소의 대표 예제입니다. 여기에는 GPU 여러 장으로 수일 단위의 계산이 필요했는데, 이후 커뮤니티의 'speedrun' 시도들은 최적화 기법·구조 개선으로 이 시간을 크게 줄였습니다. 우리 모델보다 약 40배 큰 모델을 수천 배의 데이터로 학습하는 셈입니다.
- **혼합 정밀도와 컴파일** — 실전 학습은 BF16 자동 혼합 정밀도(`torch.autocast`)와 `torch.compile`로 속도를 높입니다(32장). MPS에서는 지원 범위가 CUDA와 다르므로 이 장 코드는 기본 FP32로 두었습니다.
- **평가는 손실만이 아니다** — 검증 손실은 편리한 지표지만, 실제 쓸모는 과제별 벤치마크로 재야 합니다(35장). 손실이 0.1 낮아져도 사람이 느끼는 품질 차이는 과제에 따라 크게 다를 수 있습니다.

## 24.9 실습 정리 💻

| 파일 | 역할 |
|---|---|
| `code/nanogpt.py` | 데이터 수집 → 모델 → 학습 → 저장 → 생성 (단일 파일, 주석 포함 약 250줄) |
| `code/plot_loss_svg.py` | `loss.csv`로 그림 24-3의 학습 곡선 SVG 생성 |

```bash
python nanogpt.py --steps 200                 # 1분 이내의 빠른 확인
python nanogpt.py --dropout 0.2 --layers 3    # 과적합 줄이기 실험
python nanogpt.py --text my_corpus.txt        # 내 텍스트로 학습
python plot_loss_svg.py $BUILDSPACE/tmp/nanogpt/loss.csv curve.svg
```

**도전 과제**

1. (🟢) `--steps 1250`으로 학습해, 검증 손실 최저점에서 멈춘 모델의 생성 결과를 2,500 스텝 모델과 비교하라.
2. (🟡) 22장의 `RMSNorm`, `SwiGLU`, `rope`를 가져와 블록을 '현대식'으로 바꾸고 같은 스텝에서 검증 손실을 비교하라.
3. (🟡) 온도를 0.3, 0.8, 1.5로 바꿔 생성해 보고, 반복·창의성·오타의 변화를 기록하라.
4. (🔴) 25장의 KV 캐시를 `generate`에 구현해 생성 속도를 비교하라.

> 🛡 **안전·보안 박스 — 작은 모델도 외운다, 그리고 체크포인트는 코드다**
>
> 그림 24-3의 과적합 구간에서 모델은 학습 문장을 점점 그대로 외웁니다. 거대 모델도 마찬가지로, 학습 데이터에 섞인 전화번호·주소·비밀 키 같은 정보를 그대로 출력할 수 있다는 것이 여러 연구로 확인되었습니다[Carlini 2021]. 자기 데이터로 모델을 학습할 때는 ① 학습 전에 개인정보·비밀 정보를 걸러 내고, ② 학습 데이터의 구절이 생성 결과에 그대로 나오는지 검사하며, ③ 필요하면 차분 프라이버시 학습(63장)을 고려해야 합니다.
>
> 또 하나, `torch.save`로 저장한 `.pt` 파일은 파이썬 pickle 형식이라 **불러오는 순간 임의 코드가 실행될 수 있습니다.** 출처를 모르는 체크포인트는 `torch.load(..., weights_only=True)`로 열거나, 코드 실행이 불가능한 safetensors 형식을 쓰세요(52장, 62장).

## 정리

- GPT 학습 = 텍스트를 번호로 바꾸고, 한 칸 밀린 정답으로 다음 토큰 맞히기를 수천 번 반복하는 것.
- 모델은 20~22장 부품(인과 어텐션·위치 임베딩·Pre-LN 블록)의 조립이며, 320만 파라미터면 노트북에서 수 분 안에 학습된다.
- 초기 손실은 $\ln(\text{어휘 크기})$ 근처여야 한다. 학습 손실과 검증 손실의 격차로 과적합을 진단하고, 검증 최저점에서 멈춘다.
- 생성은 확률 분포를 주사위로 굴리는 일이며, 온도·top-k·top-p로 주사위 모양을 조절한다.

## 확인 문제

1. (🟢) "입력을 한 칸 밀면 정답이 된다"는 말을 "고양이가 생선을"이라는 예로 설명하라.
2. (🟢) 그림 24-3에서 1,250 스텝 이후 학습 손실과 검증 손실이 다르게 움직이는 이유는 무엇인가?
3. (🟡) 어휘가 2,000자인 한국어 글자 단위 모델이라면 학습 시작 시 손실은 대략 얼마여야 하는가?
4. (🟡) 이 장 모델의 파라미터 3,207,680개를 임베딩·위치 임베딩·블록·최종 정규화로 나눠 직접 계산해 보라(임베딩 공유, 편향 없는 선형층, LayerNorm은 배율·이동 2벡터).
5. (🔴) 스텝당 처리 글자 수, 총 스텝, 데이터 크기로 '에폭 수'를 계산하고, 30장의 관점에서 이 실험이 데이터 대비 모델이 큰지 작은지 논하라.

## 참고문헌

- [Radford 2019] Radford et al. *Language Models are Unsupervised Multitask Learners.* OpenAI 기술 보고서.
- [Loshchilov 2019] Loshchilov, Hutter. *Decoupled Weight Decay Regularization.* ICLR.
- [Holtzman 2020] Holtzman et al. *The Curious Case of Neural Text Degeneration.* ICLR.
- [Carlini 2021] Carlini et al. *Extracting Training Data from Large Language Models.* USENIX Security.
- [Karpathy 2023] Karpathy. *nanoGPT* (GitHub 저장소, 2022–2023) 및 강의 *Let's build GPT: from scratch, in code, spelled out.*
- [Vaswani 2017] Vaswani et al. *Attention Is All You Need.* NeurIPS.
