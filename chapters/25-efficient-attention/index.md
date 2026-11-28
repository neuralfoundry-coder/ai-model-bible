# 25장. 효율적 어텐션 {#ch25}

> **한 줄 요약** — 어텐션의 진짜 병목은 계산이 아니라 **메모리 왕복**이다. FlashAttention은 큰 점수표를 창고에 쓰지 않고 작업대에서 조각조각 계산하고, GQA·MLA는 생성할 때 쌓이는 KV 캐시를 줄이며, 슬라이딩 윈도·희소 어텐션은 아예 볼 칸 수를 줄인다.
>
> 난이도: 🟢 25.1–25.2 누구나 · 🟡 25.3–25.6 대학 · 🔴 25.7 연구자

19장에서 트랜스포머가 병렬성을 얻은 대가로 $O(T^2)$ 계산량을 떠안았다고 했고, 20.7절에서는 128K 토큰이면 점수 행렬만 160억 칸이라고 했습니다. 이 장은 그 숙제를 푸는 세 갈래 길을 다룹니다.

| 문제 | 해결책 | 정확도 |
|---|---|---|
| 점수 행렬을 메모리에 쓰고 읽는 비용 | FlashAttention 1~3 | **정확히 같음** |
| 생성 중 쌓이는 KV 캐시 | MQA, GQA, MLA | 구조 변경(학습 필요) |
| 보는 칸 수 자체가 $T^2$ | 슬라이딩 윈도, 희소 어텐션 | 근사(일부만 봄) |

## 25.1 요리사의 작업대와 창고 🟢

식당 주방을 떠올려 봅시다. 요리사의 **작업대**는 좁지만 손만 뻗으면 재료가 닿습니다. 주방 뒤 **창고**는 넓지만 재료를 가지러 오가는 데 시간이 걸립니다. 요리사가 아무리 칼질이 빨라도, 양파 하나 썰 때마다 창고를 왕복한다면 요리는 느릴 수밖에 없습니다.

![그림 25-1. GPU 메모리 계층. 계산은 작은 SRAM(작업대)에서만 일어나고, 데이터는 큰 HBM(창고)에 산다. 둘의 속도 차이는 10배가 넘는다.](figures/01-memory-hierarchy.svg)

GPU도 똑같습니다. 계산 장치 바로 옆의 **SRAM**은 A100 기준 전체 합쳐 약 20MB밖에 안 되지만 초당 약 19TB를 읽고 씁니다. 모델 가중치와 중간 결과가 사는 **HBM**(우리가 흔히 "GPU 메모리 80GB"라고 부르는 것)은 넓지만 초당 1.5~2.0TB로 10배쯤 느립니다[Dao 2022].

오늘날 GPU는 계산 능력이 메모리 속도보다 훨씬 빠르게 늘어 왔습니다. 그래서 많은 연산이 **계산이 아니라 창고 왕복 때문에** 느립니다. 이런 연산을 '메모리 대역폭에 묶였다(memory-bound)'고 합니다. 일반적인 어텐션이 바로 그렇습니다.

## 25.2 FlashAttention: 표를 만들지 않는 어텐션 🟢→🟡

평범한 어텐션 구현은 세 단계로 창고를 여러 번 왕복합니다. ① $QK^\top$로 $T\times T$ 점수표를 만들어 HBM에 씁니다. ② 그 표를 다시 읽어 softmax를 하고 또 씁니다. ③ 또 읽어 $V$와 곱합니다. 표의 크기가 $T^2$이니, 문장이 길어지면 왕복량이 폭발합니다.

![그림 25-2. 일반 어텐션은 T×T 표를 창고(HBM)에 여러 번 쓰고 읽는다. FlashAttention은 Q·K·V를 조각으로 잘라 작업대(SRAM)에서 끝까지 계산하고, 최종 결과만 창고에 쓴다.](figures/02-flash-tiling.svg)

2022년 스탠퍼드의 트리 다오(Tri Dao) 등이 발표한 **FlashAttention**[Dao 2022]은 발상을 바꿨습니다. "그 큰 표를 아예 만들지 말자."

1. Q를 몇 줄씩, K·V를 몇 줄씩 **조각(tile)** 으로 잘라 작업대에 올립니다.
2. 조각끼리 점수를 계산하고, softmax와 V 곱셈까지 **작업대에서 한 번에** 끝냅니다(커널 융합).
3. 다음 K·V 조각을 가져와 결과를 누적합니다. 최종 결과만 창고에 씁니다.

### 걸림돌: softmax는 전체를 봐야 한다?

softmax는 분모에 "한 줄 전체의 합"이 필요합니다. 조각만 보고는 분모를 모르지요. 해법은 **온라인 소프트맥스(online softmax)** 라는 오래된 요령입니다[Milakov 2018]. 시험 채점에 비유하면, 답안지를 한 묶음씩 채점하면서 "지금까지 최고점"과 "지금까지 합계"만 점수판에 기록해 두다가, 더 높은 점수가 나오면 앞서 계산한 값들을 비율만큼 **보정**하는 것입니다.

$$m^{\text{new}} = \max(m, \max_j s_j),\quad l^{\text{new}} = l\,e^{m - m^{\text{new}}} + \sum_j e^{s_j - m^{\text{new}}},\quad o^{\text{new}} = o\,e^{m - m^{\text{new}}} + \sum_j e^{s_j - m^{\text{new}}} v_j$$

마지막에 $o/l$을 하면 정확히 softmax 결과가 나옵니다. **근사가 아닙니다.** 실습 ①에서 일반 어텐션과의 최대 오차가 $8.88\times10^{-16}$(64비트 부동소수점의 반올림 수준)으로 나오는 것을 확인할 수 있습니다.

효과는 극적이었습니다. 메모리가 $O(T^2)$에서 $O(T)$로 줄었고, 같은 계산을 더 적은 창고 왕복으로 끝내 속도도 빨라졌습니다. 그 결과 긴 문맥 학습이 현실적인 비용이 되었습니다.

### FlashAttention 2와 3

- **FlashAttention-2**[Dao 2024] — 작업 분할 방식을 바꿔 GPU의 병렬 유닛을 더 고르게 쓰고, 행렬 곱이 아닌 연산을 줄였습니다. 1세대보다 약 2배 빨라졌습니다.
- **FlashAttention-3**[Shah 2024] — H100(Hopper) GPU의 새 기능, 즉 데이터 이동과 계산을 **비동기로 겹치기**, 그리고 **FP8 저정밀도** 연산을 활용했습니다. FP16에서 H100 이론 성능의 약 75%까지 끌어올렸다고 보고했습니다.

PyTorch에서는 `F.scaled_dot_product_attention` 한 줄이면 하드웨어에 맞는 융합 커널이 자동 선택됩니다. 20장과 24장의 실습 코드가 이 함수를 쓴 이유입니다.

## 25.3 KV 캐시: 생성할 때 쌓이는 짐 🟡

학습 때와 달리, 글을 **생성**할 때는 한 번에 한 토큰씩 만듭니다. 새 토큰의 Query는 지금까지의 모든 Key·Value를 봐야 하지요. 매번 처음부터 다시 계산하면 낭비이므로, 이미 계산한 K·V를 저장해 두고 재사용합니다. 이것이 **KV 캐시**입니다(자세한 서빙 기법은 43장).

문제는 크기입니다. 토큰 하나당 KV 캐시는

$$2 \times \text{층 수} \times \text{KV 헤드 수} \times \text{헤드 차원} \times \text{바이트}$$

입니다. 32층·32헤드·헤드 차원 128인 모델을 BF16(2바이트)으로 돌리면 토큰당 512KiB, 32K 토큰이면 **16GiB**입니다(실습 ②). 사용자 여러 명을 동시에 받으면 가중치보다 KV 캐시가 GPU 메모리를 더 많이 차지하기도 합니다. 그리고 생성 단계에서는 이 캐시를 매 토큰마다 창고에서 통째로 읽어야 하므로, 캐시 크기가 곧 생성 속도를 결정합니다.

## 25.4 MQA와 GQA: 교과서를 나눠 보기 🟡

멀티헤드 어텐션(20.4절)에서는 헤드마다 Q, K, V를 따로 가집니다. 학생(Query 헤드)마다 교과서(K·V)를 한 권씩 나눠 주는 셈입니다. 그런데 정말 모든 학생에게 자기 교과서가 필요할까요?

![그림 25-3. MHA는 Query 헤드마다 KV를 따로, GQA는 몇 개 헤드가 한 모둠으로 KV를 공유, MQA는 모든 헤드가 KV 하나를 공유한다.](figures/03-gqa-heads.svg)

- **MQA(Multi-Query Attention)**[Shazeer 2019] — 반 전체가 교과서 한 권을 같이 봅니다. Query 헤드는 여러 개지만 K·V 헤드는 하나뿐입니다. KV 캐시가 헤드 수만큼 줄어들어 생성이 매우 빨라지지만, 품질이 떨어지고 학습이 불안정할 수 있습니다.
- **GQA(Grouped-Query Attention)**[Ainslie 2023] — 절충안입니다. 학생들을 모둠으로 나누고 모둠마다 교과서 한 권을 둡니다. 예를 들어 Query 헤드 32개를 8모둠으로 나누면 KV 헤드는 8개, 캐시는 1/4입니다. 품질은 MHA에 거의 가깝게 유지됩니다. 기존 MHA 모델의 KV 헤드를 평균 내어 합친 뒤 짧게 추가 학습(업트레이닝)하는 방법도 제시했습니다.

GQA는 Llama 2 70B에서 쓰인 뒤 사실상 표준이 되었습니다. Llama 3 8B는 Query 32헤드에 KV 8헤드를 씁니다[Grattafiori 2024]. 실습 ②에서 같은 32층 모델의 32K 토큰 캐시가 MHA 16GiB → GQA 4GiB → MQA 0.5GiB로 줄어드는 것을 볼 수 있습니다.

## 25.5 MLA: 압축 파일로 보관하기 🟡

2024년 DeepSeek은 다른 길을 택했습니다. 교과서 수를 줄이는 대신, **교과서를 압축 파일로 보관**하는 것입니다. 이것이 **MLA(Multi-head Latent Attention)** 입니다[DeepSeek-AI 2024].

![그림 25-4. MLA. 토큰마다 작은 잠재 벡터 c 하나만 캐시에 저장하고, 필요할 때 모든 헤드의 K·V로 풀어 쓴다.](figures/04-mla-zip.svg)

1. 토큰 표현 $h$를 작은 **잠재 벡터** $c$로 압축합니다(DeepSeek-V2/V3에서 512차원).
2. KV 캐시에는 $c$만 저장합니다.
3. 어텐션할 때 $c$를 행렬로 '풀어' 모든 헤드의 K와 V를 만듭니다. 수학적 요령으로 이 풀기 행렬을 Query·출력 행렬에 미리 합쳐 두면, 실제로 풀지 않고도 계산할 수 있습니다.

한 가지 걸림돌은 21장의 RoPE였습니다. RoPE는 위치마다 다른 회전을 K에 곱하므로, '풀기 행렬을 미리 합치는' 요령과 충돌합니다. 그래서 MLA는 위치 정보만 담는 작은 키(64차원)를 따로 두는 **분리 RoPE**를 씁니다(21.7절).

DeepSeek-V2는 MLA로 DeepSeek 67B 대비 KV 캐시를 93.3% 줄이면서 성능은 오히려 높였다고 보고했습니다. 실습 ②의 단순 비교(같은 32층 가정)에서도 토큰당 36KiB로, GQA(128KiB)보다 작습니다. 다만 실제 DeepSeek 모델은 헤드 수·층 수가 달라 이 숫자를 그대로 비교할 수는 없습니다. MLA는 DeepSeek-V3·R1을 통해 널리 알려졌고(48장), 기존 GQA 모델을 MLA로 바꾸는 연구들도 이어지고 있습니다.

## 25.6 볼 칸 줄이기: 슬라이딩 윈도와 희소 어텐션 🟡

FlashAttention과 GQA는 $T^2$이라는 계산량 자체는 그대로 둡니다. 아예 **보는 칸 수를 줄이는** 방법도 있습니다. 회의에서 모든 사람이 모든 사람의 말을 다 들을 필요는 없다는 발상이지요.

![그림 25-5. 대표적인 희소 어텐션 패턴. 색칠된 칸만 계산한다.](figures/05-sparse-patterns.svg)

- **슬라이딩 윈도(sliding window)** — 각 토큰이 최근 $W$개만 봅니다. 계산량이 $O(T\cdot W)$로 줄고 KV 캐시도 $W$개만 유지하면 됩니다. 그러면 멀리 있는 정보는 영영 못 볼까요? 아닙니다. 층을 쌓으면 정보가 한 층에 $W$칸씩 '릴레이'로 전달됩니다. Mistral 7B는 $W=4096$, 32층으로 이론상 약 13만 토큰까지 정보가 닿는다고 설명했습니다[Jiang 2023]. Gemma 2·3처럼 슬라이딩 윈도 층과 전체 어텐션 층을 번갈아 쌓는 설계도 널리 쓰입니다.
- **어텐션 싱크 유지** — 20.7절에서 본 것처럼 모델은 첫 토큰들에 큰 가중치를 몰아주는 습관이 있습니다. 슬라이딩 윈도로 이 토큰들을 잘라 내면 성능이 무너지므로, 맨 앞 몇 토큰을 항상 남겨 두면 무한히 긴 스트리밍 입력도 안정적으로 처리할 수 있습니다[Xiao 2024].
- **고정 희소 패턴** — Sparse Transformer[Child 2019], Longformer[Beltagy 2020], BigBird[Zaheer 2020]는 지역 윈도에 띄엄띄엄 보는 칸·전역 토큰을 섞은 패턴을 제안했습니다.
- **학습된 블록 선택** — 최근에는 어느 블록을 볼지를 모델이 스스로 고르는 방식이 주목받습니다. DeepSeek의 Native Sparse Attention(NSA)[Yuan 2025]은 압축된 거친 요약·선택된 세부 블록·슬라이딩 윈도 세 갈래를 조합하고, 하드웨어 친화적으로 설계해 학습 단계부터 쓸 수 있게 했습니다.

희소 어텐션은 계산을 줄이는 대신 **볼 수 있는 정보를 포기**하는 근사입니다. 긴 문서에서 정확한 한 문장을 찾아와야 하는 과제에서 전체 어텐션보다 불리할 수 있어, 최신 모델들은 전체 어텐션 층을 일부 남기는 혼합 설계를 많이 씁니다. 같은 고민이 27장의 하이브리드 모델로 이어집니다.

## 25.7 연구자 노트 🔴

- **산술 강도(arithmetic intensity)** — 바이트당 연산 수입니다. 학습·프리필(prefill) 단계의 어텐션은 행렬 곱이 커서 계산에 묶이기 쉽고, 생성(decode) 단계는 한 토큰의 Query로 거대한 캐시를 읽어야 해서 메모리에 묶입니다. GQA·MLA가 생성 속도를 높이는 이유는 계산이 아니라 **읽을 바이트**를 줄이기 때문입니다.
- **긴 문맥의 분산 처리** — 한 GPU에 다 들어가지 않는 긴 시퀀스는 여러 GPU에 나눠 K·V 조각을 고리 모양으로 돌리며 FlashAttention처럼 누적하는 링 어텐션[Liu 2023] 같은 시퀀스 병렬 기법을 씁니다(31장).
- **페이지 단위 관리** — KV 캐시를 운영체제의 가상 메모리처럼 고정 크기 페이지로 나눠 관리하면 메모리 조각화를 줄일 수 있습니다(PagedAttention, 43장).
- **KV 캐시 양자화와 축출** — 캐시를 8비트·4비트로 줄이거나, 중요도가 낮은 토큰의 K·V를 버리는 연구도 활발합니다. 버린 정보는 되돌릴 수 없으므로 과제별 검증이 필요합니다(42장).

## 25.8 실습: 온라인 소프트맥스와 KV 캐시 계산 💻

`code/efficient_attention.py`는 ① FlashAttention의 핵심 수학인 온라인 소프트맥스를 20줄로 구현해 일반 어텐션과 결과를 비교하고, ② 헤드 공유 방식별 KV 캐시 크기를 계산하고, ③ 슬라이딩 윈도 마스크를 그립니다. GPU 커널은 아니므로 속도 이득은 없고, **같은 답을 $T\times T$ 표 없이 얻는다**는 원리를 확인하는 것이 목적입니다.

```python
for j in range(0, T, block):
    kj, vj = k[j:j + block], v[j:j + block]     # 작업대(SRAM)에 올린 한 조각
    s = q @ kj.T / math.sqrt(d)
    m_new = torch.maximum(m, s.max(-1, keepdim=True).values)
    p = torch.exp(s - m_new)
    scale = torch.exp(m - m_new)                # 예전 결과를 새 기준으로 보정
    l = l * scale + p.sum(-1, keepdim=True)
    out = out * scale + p @ vj
    m = m_new
return out / l
```

실제 실행 결과입니다.

```text
① 타일 어텐션 vs 일반 어텐션: 최대 오차 8.88e-16
   일반: 점수 행렬 256×256 = 65,536칸 저장 / 타일: 조각 256×32 = 8,192칸만 작업

② KV 캐시 메모리 (32층, 헤드 차원 128, BF16, 토큰 32,768개 기준)
   MHA  (KV 헤드 32): 토큰당    512 KiB, 32K 토큰 16.00 GiB
   GQA  (KV 헤드 8) : 토큰당    128 KiB, 32K 토큰  4.00 GiB
   MQA  (KV 헤드 1) : 토큰당     16 KiB, 32K 토큰  0.50 GiB
   MLA  (잠재 512+64)  : 토큰당     36 KiB, 32K 토큰  1.12 GiB  (같은 32층으로 가정)

③ 슬라이딩 윈도 마스크 (T=10, 창 W=4)
   ■ · · · · · · · · ·
   ■ ■ · · · · · · · ·
   ■ ■ ■ · · · · · · ·
   ■ ■ ■ ■ · · · · · ·
   · ■ ■ ■ ■ · · · · ·
   · · ■ ■ ■ ■ · · · ·
   · · · ■ ■ ■ ■ · · ·
   · · · · ■ ■ ■ ■ · ·
   · · · · · ■ ■ ■ ■ ·
   · · · · · · ■ ■ ■ ■
    1층을 쌓으면 마지막 토큰이 간접적으로 닿는 거리 ≈ 4
    8층을 쌓으면 마지막 토큰이 간접적으로 닿는 거리 ≈ 25
   32층을 쌓으면 마지막 토큰이 간접적으로 닿는 거리 ≈ 97  (Mistral 7B: W=4096, 32층 → 이론상 약 131,072 토큰)
```

**도전 과제**: ① `tiled_attention`에 인과 마스크를 추가하라. 힌트: 대각선보다 완전히 오른쪽에 있는 K 조각은 건너뛰어도 된다(FlashAttention이 인과 어텐션에서 약 2배 빠른 이유). ② 여러분이 쓰는 오픈 모델의 `config.json`에서 `num_key_value_heads`, `num_hidden_layers`, `head_dim`을 찾아 128K 토큰 KV 캐시 크기를 계산하라.

> 🛡 **안전·보안 박스 — 공유 캐시는 정보가 새는 통로가 될 수 있다**
>
> 서빙 시스템은 속도를 위해 여러 요청이 같은 앞부분(시스템 프롬프트 등)의 KV 캐시를 공유하는 **프리픽스 캐싱**을 씁니다. 이때 캐시 적중 여부에 따라 응답 시간이 달라지므로, 다른 사용자가 어떤 프롬프트를 보냈는지 시간 차이로 추정하는 **타이밍 사이드 채널**이 가능하다는 연구가 보고되었습니다. 방어는 캐시 공유 범위를 같은 사용자·조직 단위로 제한하고, 민감한 프롬프트는 캐시에서 제외하며, 응답 시간의 차이를 측정하기 어렵게 만드는 것입니다. 또 근사 기법(희소 어텐션, KV 축출)은 긴 입력 속 안전 지침을 '못 보게' 만들 수 있으므로, 안전에 중요한 지시는 항상 보이는 위치에 두고 장문 입력에서 별도로 평가해야 합니다(60장).

## 정리

- 어텐션은 계산보다 HBM 왕복 때문에 느리다. FlashAttention은 타일링과 온라인 소프트맥스로 $T\times T$ 표 없이 **정확한** 어텐션을 계산해 메모리를 $O(T)$로 줄인다.
- 생성 시 KV 캐시가 메모리·속도의 병목이다. MQA·GQA는 KV 헤드를 공유하고, MLA는 KV를 저차원 잠재 벡터로 압축한다.
- 슬라이딩 윈도·희소 어텐션은 볼 칸 수 자체를 줄이는 근사로, 층을 쌓으면 정보가 릴레이로 전달된다.
- 최신 모델은 이 기법들을 섞어 쓴다: FlashAttention 커널 + GQA/MLA + 일부 층의 윈도 어텐션.

## 확인 문제

1. (🟢) 요리사의 작업대와 창고 비유에서 FlashAttention이 바꾼 것은 무엇인가?
2. (🟢) GQA에서 Query 헤드는 줄이지 않고 KV 헤드만 줄이는 이유를 교과서 비유로 설명하라.
3. (🟡) 온라인 소프트맥스에서 새 조각의 최댓값이 더 클 때, 이전 누적값에 $e^{m-m^\text{new}}$를 곱하는 이유를 설명하라.
4. (🟡) 80층, KV 헤드 8, 헤드 차원 128, BF16 모델의 128K 토큰 KV 캐시 크기는?
5. (🔴) 생성 단계에서 배치 크기 1일 때 어텐션의 산술 강도를 대략 계산하고, 왜 GQA가 속도를 높이는지 설명하라.

## 참고문헌

- [Milakov 2018] Milakov, Gimelshein. *Online Normalizer Calculation for Softmax.* arXiv:1805.02867.
- [Child 2019] Child, Gray, Radford, Sutskever. *Generating Long Sequences with Sparse Transformers.* arXiv:1904.10509.
- [Shazeer 2019] Shazeer. *Fast Transformer Decoding: One Write-Head is All You Need.* arXiv:1911.02150.
- [Beltagy 2020] Beltagy, Peters, Cohan. *Longformer: The Long-Document Transformer.* arXiv:2004.05150.
- [Zaheer 2020] Zaheer et al. *Big Bird: Transformers for Longer Sequences.* NeurIPS.
- [Dao 2022] Dao, Fu, Ermon, Rudra, Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS.
- [Ainslie 2023] Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP.
- [Jiang 2023] Jiang et al. *Mistral 7B.* arXiv:2310.06825.
- [Liu 2023] Liu, Zaharia, Abbeel. *Ring Attention with Blockwise Transformers for Near-Infinite Context.* arXiv:2310.01889.
- [Dao 2024] Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* ICLR.
- [Shah 2024] Shah et al. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision.* NeurIPS.
- [Xiao 2024] Xiao et al. *Efficient Streaming Language Models with Attention Sinks.* ICLR.
- [DeepSeek-AI 2024] DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* arXiv:2405.04434.
- [Grattafiori 2024] Grattafiori et al. *The Llama 3 Herd of Models.* arXiv:2407.21783.
- [Yuan 2025] Yuan et al. *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention.* ACL.
