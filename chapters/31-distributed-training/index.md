# 31장. 분산 학습 {#ch31}

> **한 줄 요약** — 수천억 개 파라미터 모델은 GPU 한 장에 들어가지도, 한 장으로 끝나지도 않는다. 데이터, 파라미터, 층, 시퀀스, 전문가를 GPU 수천 장에 어떻게 나누고 어떻게 다시 합치느냐가 분산 학습의 전부다.
>
> 난이도: 🟢 31.1 · 🟡 31.2–31.7 · 🔴 31.8

## 31.1 1만 쪽짜리 번역 프로젝트 🟢

1만 쪽짜리 책을 한 달 안에 번역해야 한다고 해 봅시다. 혼자서는 불가능하니 번역가 100명을 모읍니다. 나누는 방법은 여러 가지입니다.

- **쪽을 나눈다** — 각자 100쪽씩 맡습니다. 모두 같은 용어집을 들고 있어야 하고, 하루가 끝나면 "오늘 고친 용어"를 서로 맞춥니다. → **데이터 병렬**
- **용어집이 너무 두꺼우면** — 용어집을 100권으로 나눠 각자 한 권만 들고, 필요할 때 빌려 봅니다. → **완전 샤딩(FSDP/ZeRO)**
- **한 문장도 너무 어려우면** — 한 문장을 네 명이 동시에 나눠 번역하고 즉석에서 합칩니다. 옆자리에 앉아야 할 만큼 대화가 잦습니다. → **텐서 병렬**
- **공정을 나눈다** — 1팀은 초벌 번역, 2팀은 교정, 3팀은 편집. 컨베이어 벨트처럼 흘러갑니다. → **파이프라인 병렬**
- **분야별 전문가** — 법률 문장은 법률 전문가에게, 의학 문장은 의학 전문가에게 보냅니다. → **전문가 병렬**

실제 거대 모델 학습은 이 모든 방법을 동시에 씁니다. Meta는 Llama 3 405B를 H100 GPU 최대 16,384장에서 학습하면서 텐서·컨텍스트·파이프라인·데이터 병렬을 겹친 '4D 병렬'을 썼고[Grattafiori 2024], DeepSeek-V3은 H800 2,048장에서 파이프라인·전문가·데이터 병렬을 조합했습니다[DeepSeek-AI 2024]. 이 장은 각 방법이 무엇을 나누고, 어떤 통신을 대가로 치르는지 정리합니다.

## 31.2 왜 한 장으로는 안 되는가: 메모리 계산 🟡

혼합 정밀도(32장)로 Adam을 쓰면 파라미터 하나당 다음 메모리가 필요합니다.

| 항목 | 바이트/파라미터 |
|---|---|
| BF16/FP16 파라미터 | 2 |
| BF16/FP16 기울기 | 2 |
| FP32 마스터 가중치 | 4 |
| Adam 1차 모멘트(FP32) | 4 |
| Adam 2차 모멘트(FP32) | 4 |
| **합계** | **16** |

70B 모델이면 $70\times10^9\times16 = 1.12$ TB입니다. 80GB H100 열네 장 분량이 '모델 상태'만으로 사라지고, 여기에 **활성화(activation)** 메모리가 더해집니다. 활성화는 배치 크기 × 시퀀스 길이 × 은닉 차원 × 층 수에 비례해, 긴 문맥에서는 모델 상태보다 커지기도 합니다. 계산량도 문제입니다. 405B 모델을 15.6조 토큰 학습하는 데 약 $3.8\times10^{25}$ FLOPs가 들었는데[Grattafiori 2024], H100 한 장이 초당 약 400 TFLOPS를 낸다고 쳐도 3천 년이 걸립니다.

그래서 분산 학습에는 두 가지 목표가 있습니다. **메모리를 나누는 것**과 **계산을 나누는 것**. 그리고 나눈 만큼 GPU 사이에 **통신**이 생깁니다.

## 31.3 집합 통신: 분산 학습의 어휘 🟡

모든 병렬화 기법은 몇 가지 **집합 통신(collective communication)** 연산의 조합입니다. NVIDIA GPU에서는 NCCL, CPU에서는 gloo 라이브러리가 이를 구현합니다.

| 연산 | 동작 | 쓰이는 곳 |
|---|---|---|
| **all-reduce** | 모든 랭크의 텐서를 더해 모두에게 결과 | DDP 기울기 동기화, 텐서 병렬 |
| **all-gather** | 각자 가진 조각을 모아 모두가 전체를 가짐 | FSDP 순전파 전 파라미터 복원 |
| **reduce-scatter** | 더한 결과를 조각내 각자 한 조각씩 | FSDP 기울기 샤딩 |
| **broadcast** | 한 랭크의 값을 모두에게 | 초기 가중치 동기화 |
| **all-to-all** | 각자 모두에게 서로 다른 조각 전송 | 전문가 병렬, 시퀀스 병렬 |
| **send/recv** | 일대일 | 파이프라인 병렬 |

중요한 사실 하나: **all-reduce = reduce-scatter + all-gather** 입니다. 링(ring) 알고리즘에서 크기 $M$인 텐서를 $N$개 랭크가 all-reduce하면 각 랭크는 약 $2M(N-1)/N$을 보내는데, 이는 $N$이 커져도 $2M$에 수렴합니다. GPU를 늘려도 랭크당 통신량이 거의 늘지 않는다는 것이 데이터 병렬이 잘 확장되는 이유입니다(대신 지연 시간은 늘어납니다).

## 31.4 데이터 병렬: DDP 🟡

**분산 데이터 병렬(DDP, Distributed Data Parallel)** 은 가장 기본입니다. 각 GPU가 모델 전체 사본을 갖고, 서로 다른 미니배치로 순전파·역전파를 한 뒤 기울기를 all-reduce로 평균내어 똑같이 업데이트합니다. 수학적으로는 배치 크기 $B\times N$으로 단일 GPU에서 학습한 것과 같습니다.

PyTorch DDP의 핵심 최적화는 **통신-계산 중첩(overlap)** 입니다. 역전파는 출력층부터 입력층 쪽으로 진행되므로, 뒤쪽 층의 기울기가 계산되는 즉시 **버킷(bucket, 기본 25MB)** 단위로 all-reduce를 시작해[Li 2020], 앞쪽 층의 역전파 계산과 통신이 동시에 일어나게 합니다.

DDP의 한계는 분명합니다. 모든 GPU가 16바이트/파라미터를 통째로 들고 있어야 하므로, 모델이 한 장에 들어가야만 쓸 수 있습니다.

## 31.5 메모리 샤딩: ZeRO와 FSDP 🟡

Rajbhandari 등은 DDP에서 모든 GPU가 같은 옵티마이저 상태를 중복 저장하는 것이 낭비라고 지적하고 **ZeRO(Zero Redundancy Optimizer)** 를 제안했습니다[Rajbhandari 2020]. 세 단계가 있습니다.

- **ZeRO-1** — 옵티마이저 상태(12바이트/파라미터)를 $N$개 GPU에 나눠 저장. 각자 자기 몫의 파라미터만 업데이트하고 all-gather로 공유합니다.
- **ZeRO-2** — 기울기도 샤딩. all-reduce 대신 reduce-scatter로 각자 자기 몫 기울기만 받습니다.
- **ZeRO-3** — 파라미터까지 샤딩. 층을 계산하기 직전에 all-gather로 그 층의 파라미터를 모으고, 쓰고 나면 바로 버립니다.

![그림 31-2. ZeRO 단계별 GPU당 모델 상태 메모리. ZeRO 논문의 7.5B 모델, GPU 64장 예시를 다시 계산했다.](figures/02-zero-memory.svg)

파라미터 수 $\Psi$, GPU 수 $N_d$일 때 GPU당 메모리는 DDP $16\Psi$ → ZeRO-1 $4\Psi + 12\Psi/N_d$ → ZeRO-2 $2\Psi+14\Psi/N_d$ → ZeRO-3 $16\Psi/N_d$입니다. ZeRO-1·2는 통신량이 DDP와 같고, ZeRO-3은 순전파와 역전파 때 파라미터를 다시 모아야 하므로 약 1.5배가 됩니다.

PyTorch의 **FSDP(Fully Sharded Data Parallel)** 는 ZeRO-3을 PyTorch에 내장한 구현입니다[Zhao 2023]. 모델을 '유닛'(보통 트랜스포머 블록 하나)으로 감싸고, 유닛 단위로 all-gather → 계산 → 해제를 반복하며, 다음 유닛의 all-gather를 미리 시작(prefetch)해 통신을 숨깁니다. 최신 버전인 FSDP2(`fully_shard`)는 각 파라미터를 `DTensor`로 표현해 다른 병렬화와 조합하기 쉬워졌습니다. 한 노드 안에서만 샤딩하고 노드 간에는 복제하는 **HSDP(hybrid sharding)** 는 노드 간 통신을 줄이는 절충안입니다.

## 31.6 모델 병렬: 텐서, 파이프라인, 시퀀스, 전문가 🟡

모델 상태를 샤딩해도 한 층의 계산 자체가 너무 크거나, 활성화가 너무 크면 모델 자체를 나눠야 합니다.

### 텐서 병렬(TP)

Megatron-LM[Shoeybi 2019]이 제안한 방식으로, 트랜스포머 MLP $Y=\text{GeLU}(XA)B$에서 첫 행렬 $A$를 **열 방향**으로, 둘째 행렬 $B$를 **행 방향**으로 나눕니다.

$$A=[A_1, A_2],\quad B=\begin{bmatrix}B_1\\B_2\end{bmatrix}\ \Rightarrow\ Y=\text{GeLU}(XA_1)B_1+\text{GeLU}(XA_2)B_2$$

각 GPU는 자기 조각만 계산하고, 마지막에 부분합을 **all-reduce 한 번**으로 더합니다. GeLU가 원소별 연산이라 열 분할 사이에 통신이 필요 없다는 것이 핵심입니다. 어텐션은 헤드 단위로 나눕니다. 순전파·역전파마다 층당 all-reduce가 몇 번씩 필요해 통신이 매우 잦으므로, TP는 NVLink로 연결된 **한 서버 안의 GPU 8장 이내**로 제한하는 것이 일반적입니다.

### 파이프라인 병렬(PP)

층을 단계(stage)로 나눠 GPU마다 배정합니다. 통신은 단계 경계에서 활성화 하나를 넘기는 것뿐이라 서버 간에도 쓸 수 있습니다. 문제는 **파이프라인 버블(bubble)** 입니다. 단계 0이 계산하는 동안 단계 3은 놀고 있습니다. GPipe[Huang 2019]는 미니배치를 $m$개 마이크로배치로 나눠 흘려보내 버블 비율을 $(p-1)/(m+p-1)$로 줄였고($p$: 단계 수), **1F1B** 스케줄은 순전파와 역전파를 번갈아 처리해 활성화 메모리를 줄였습니다[Narayanan 2021]. **인터리브드(interleaved) 1F1B**는 GPU마다 연속되지 않은 여러 층 묶음을 맡겨 버블을 더 줄입니다. DeepSeek-V3의 **DualPipe**는 양방향에서 마이크로배치를 넣고 순전파·역전파의 계산과 통신을 겹쳐 버블을 크게 줄였다고 보고했습니다[DeepSeek-AI 2024].

### 시퀀스·컨텍스트 병렬(SP/CP)

문맥이 128K 토큰이면 한 시퀀스의 활성화만으로도 GPU 메모리를 넘깁니다. **시퀀스 병렬**은 LayerNorm·드롭아웃처럼 TP가 나누지 못한 부분을 시퀀스 차원으로 나눕니다[Korthikanti 2023]. **컨텍스트 병렬**은 어텐션까지 시퀀스 차원으로 나눕니다. 링 어텐션(Ring Attention)[Liu 2023]은 각 GPU가 자기 쿼리 블록을 들고, 키·값 블록을 링을 따라 돌려 가며 어텐션을 누적 계산합니다. Llama 3은 장문맥 학습 단계에서 컨텍스트 병렬을 켰습니다[Grattafiori 2024].

### 전문가 병렬(EP)

전문가 혼합(MoE, 26장) 모델은 토큰마다 일부 전문가만 활성화됩니다. 전문가를 GPU마다 나눠 두고, 라우터가 정한 대로 토큰을 **all-to-all**로 해당 전문가 GPU에 보냈다가 결과를 다시 all-to-all로 돌려받습니다. 통신량이 토큰 수에 비례하고 부하가 쏠리면 특정 GPU가 병목이 되므로, 부하 균형이 핵심 과제입니다. DeepSeek-V3은 전문가 병렬 64로 8개 노드에 전문가를 흩고, 토큰이 최대 4개 노드로만 가도록 제한해 노드 간 통신을 줄였습니다[DeepSeek-AI 2024].

## 31.7 3D(4D, 5D) 병렬 조합하기 🟡

![그림 31-1. GPU 16장을 DP 2 × PP 2 × TP 4로 배치한 3D 병렬. TP는 통신이 가장 잦아 같은 서버 안에 둔다.](figures/01-parallel-grid.svg)

실전에서는 GPU 전체 수 $= \text{DP}\times\text{PP}\times\text{TP}\times\text{CP}$(+EP)가 되도록 격자를 짭니다[Narayanan 2021]. 원칙은 **통신이 잦은 차원일수록 대역폭이 높은 연결 안쪽에 둔다**는 것입니다.

1. **TP** — 서버 내부 NVLink(GPU 8장)
2. **CP** — 서버 내부 또는 인접 서버
3. **PP** — 서버 간(활성화만 오감)
4. **DP/FSDP** — 가장 바깥(스텝당 한 번, 통신을 계산 뒤에 숨기기 쉬움)

### 실제 사례

| 모델 | GPU | 병렬 구성(보고서 기준) | 비고 |
|---|---|---|---|
| Llama 3 405B | H100 8,192~16,384장 | TP 8 · PP 16 · DP(FSDP) 64~128, 장문맥 단계에서 CP 16 | BF16 MFU 약 38~43% |
| DeepSeek-V3 671B (활성 37B) | H800 2,048장 | PP 16 · EP 64 · ZeRO-1 DP, **TP 없음** | DualPipe, FP8 학습 |
| OLMo 2 7B·13B | H100 클러스터 | PyTorch FSDP 기반 | 학습 코드·로그 공개 |

**MFU(Model FLOPs Utilization)** 는 '모델이 이론적으로 필요한 FLOPs ÷ (GPU 수 × 피크 FLOPs × 시간)'으로, 하드웨어를 얼마나 알뜰하게 쓰는지를 나타냅니다. 거대 학습에서 40% 안팎이면 좋은 편입니다. DeepSeek-V3이 TP를 쓰지 않은 것은 H800의 GPU 간 대역폭이 H100보다 낮은 제약 속에서 통신을 최소화하려는 설계로 해석됩니다(보고서는 메모리 최적화로 TP 없이도 학습할 수 있었다고 설명합니다).

### 조합을 고르는 순서(경험칙)

1. 모델이 GPU 한 장에 들어가면 → **DDP**.
2. 안 들어가면 → **FSDP/ZeRO-3**. 수백억 파라미터까지는 이것만으로도 충분한 경우가 많습니다.
3. 층 하나가 너무 크거나 FSDP 통신이 병목이면 → 서버 안에서 **TP** 추가.
4. 수천 장 규모에서 DP 차원이 너무 커져 배치가 지나치게 커지면 → **PP** 추가.
5. 문맥이 길면 → **CP**. MoE면 → **EP**.

## 31.8 실습: 노트북 한 대에서 torchrun으로 분산 학습 💻

GPU가 없어도 분산 학습의 핵심은 체험할 수 있습니다. `code/dist_train.py`는 `torchrun`으로 프로세스 두 개를 띄우고 CPU용 gloo 백엔드로 통신합니다. 실행 명령은 다음과 같습니다.

```bash
torchrun --nproc_per_node=2 dist_train.py
# macOS에서 호스트 이름 조회로 멈추면:
GLOO_SOCKET_IFNAME=lo0 torchrun --nnodes=1 --nproc_per_node=2 \
  --master_addr=127.0.0.1 --master_port=29511 dist_train.py
```

`torchrun`은 프로세스마다 `RANK`, `WORLD_SIZE`, `MASTER_ADDR` 환경 변수를 넣어 주고, 스크립트는 `dist.init_process_group("gloo")` 한 줄로 서로를 찾습니다. GPU 클러스터에서는 `"nccl"`로 바꾸고 `--nnodes`, `--rdzv-endpoint`를 지정하면 같은 코드가 여러 서버에서 돕니다.

DDP와 FSDP 부분의 핵심은 단 두 줄입니다.

```python
model = DDP(make_model())                         # 2) 데이터 병렬

for layer in m:                                   # 3) FSDP2: 층마다 샤딩 유닛
    if isinstance(layer, nn.Linear): fully_shard(layer, mesh=mesh)
fully_shard(m, mesh=mesh)
```

텐서 병렬은 라이브러리 없이 직접 짰습니다.

```python
W1_local = W1[:, rank*cols:(rank+1)*cols]          # 열 분할
W2_local = W2[rank*cols:(rank+1)*cols, :]          # 행 분할
partial = torch.relu(X @ W1_local) @ W2_local
out = partial.clone(); dist.all_reduce(out)        # 부분합 → 완성
```

실제 출력(경고 줄 제외)입니다.

```text
=== 1. 집합 통신 ===
[rank0] 내 값 [1.0, 1.0, 1.0, 1.0] | all_reduce [3.0, 3.0, 3.0, 3.0] | all_gather [1.0, 2.0] | reduce_scatter [0.0, 3.0]
[rank1] 내 값 [2.0, 2.0, 2.0, 2.0] | all_reduce [3.0, 3.0, 3.0, 3.0] | all_gather [1.0, 2.0] | reduce_scatter [6.0, 9.0]

=== 2. DDP (데이터 병렬) ===
[rank0] step   0 지역 손실 0.4672
[rank1] step   0 지역 손실 0.5350
...
[rank0] step 199 지역 손실 0.1642
[rank1] step 199 지역 손실 0.1535
[rank0] DDP 4.5s, 랭크0과 가중치 최대 차이 = 0.00e+00
[rank1] DDP 4.5s, 랭크0과 가중치 최대 차이 = 0.00e+00

=== 3. FSDP (완전 샤딩 데이터 병렬) ===
[rank0] 전체 파라미터 74,497개 중 이 랭크가 보유 37,377개 (50%), 최종 지역 손실 0.1642
[rank1] 전체 파라미터 74,497개 중 이 랭크가 보유 37,120개 (50%), 최종 지역 손실 0.1535

=== 4. 텐서 병렬 ===
[rank0] W1 조각 (8, 16), W2 조각 (16, 8) → 단일 계산과 최대 오차 1.91e-06
[rank1] W1 조각 (8, 16), W2 조각 (16, 8) → 단일 계산과 최대 오차 1.91e-06
```

결과를 해석해 봅시다.

- **집합 통신** — reduce-scatter 입력은 랭크0이 `[0,1,2,3]`, 랭크1이 `[0,2,4,6]`입니다. 합 `[0,3,6,9]`를 반으로 나눠 랭크0은 `[0,3]`, 랭크1은 `[6,9]`를 받았습니다. 이것이 ZeRO-2/FSDP가 기울기를 나누는 방식입니다.
- **DDP** — 두 랭크는 서로 다른 데이터를 보므로 지역 손실은 다르지만, 200스텝 뒤 가중치 차이는 정확히 0입니다. 매 스텝 기울기를 평균내 같은 업데이트를 했기 때문입니다.
- **FSDP** — 각 랭크는 파라미터의 절반만 보유합니다(홀수 크기 텐서는 앞 랭크가 한 원소씩 더 가져 37,377 대 37,120). 그런데 최종 손실이 DDP와 **소수점 넷째 자리까지 똑같습니다.** FSDP는 메모리 배치만 바꿀 뿐 수학적으로 DDP와 같은 계산이기 때문입니다. 실무에서 FSDP로 바꾼 뒤 손실 곡선이 달라졌다면 설정 버그를 의심해야 합니다.
- **텐서 병렬** — 행렬을 절반씩 나눠 계산하고 all-reduce 한 번으로 합친 결과가 단일 계산과 $10^{-6}$ 수준(부동소수점 덧셈 순서 차이)까지 일치합니다.

> GPU 서버가 있다면 `"gloo"`를 `"nccl"`로, `init_device_mesh("cpu", ...)`를 `"cuda"`로 바꾸고 `torch.cuda.set_device(local_rank)`를 추가하세요. 실전 TP는 `torch.distributed.tensor.parallel`의 `ColwiseParallel`, `RowwiseParallel` 또는 Megatron-LM을 씁니다.

## 31.9 연구자 노트: 통신을 숨기고 줄이는 기법들 🔴

- **활성화 재계산(activation checkpointing)** — 순전파 때 일부 활성화만 저장하고 역전파 때 다시 계산합니다. 계산을 약 30% 더 쓰고 메모리를 크게 아낍니다. 선택적 재계산은 어텐션처럼 메모리는 크고 계산은 싼 부분만 다시 계산합니다[Korthikanti 2023].
- **통신 압축** — 기울기를 저정밀도로 보내거나(FP8 all-reduce), 일부만 보내는(top-k) 방법. DeepSeek-V3은 MoE 디스패치 통신에 FP8을 썼다고 밝혔습니다[DeepSeek-AI 2024].
- **지역 SGD와 DiLoCo** — 각 워커가 수백 스텝을 독립적으로 학습하고 가끔만 동기화해, 데이터센터 사이처럼 느린 연결에서도 학습할 수 있게 합니다[Douillard 2023]. 여러 데이터센터에 걸친 학습이 현실이 되면서 주목받습니다.
- **자동 병렬화** — Alpa, GSPMD처럼 컴파일러가 최적 분할을 탐색하는 접근도 있습니다. JAX/TPU 진영은 `jit` + 샤딩 주석(`NamedSharding`)으로 병렬화를 선언적으로 표현합니다.

> 🛡 **안전·보안 박스 — 분산 학습 클러스터의 위험**
>
> - **무인증 통신 포트**: `torch.distributed`의 랑데부 저장소와 gloo/NCCL 포트는 인증이 없습니다. 외부에서 접근 가능한 네트워크에 열어 두면 학습 프로세스 조작이나 정보 노출로 이어질 수 있으니 격리된 내부망에서만 쓰세요.
> - **체크포인트 역직렬화**: 분산 체크포인트를 `torch.load`로 읽을 때 pickle 기반 임의 코드 실행 위험이 있습니다. `weights_only=True`나 safetensors를 쓰세요(72장).
> - **조용한 불일치(silent divergence)**: 랭크 간 난수 시드나 데이터 샤드가 어긋나면 에러 없이 학습이 망가집니다. 실습처럼 주기적으로 랭크 간 가중치 체크섬을 비교하는 것이 좋습니다.

## 정리

- 거대 모델은 모델 상태(혼합 정밀도 Adam 기준 16바이트/파라미터)와 활성화 때문에 GPU 한 장에 들어가지 않고, 계산량 때문에 한 장으로 끝나지도 않는다.
- DDP는 기울기를 all-reduce하는 복제 방식, ZeRO/FSDP는 옵티마이저·기울기·파라미터를 샤딩해 메모리를 $1/N$로 줄인다.
- 텐서 병렬은 층 내부 행렬을, 파이프라인 병렬은 층 묶음을, 컨텍스트 병렬은 시퀀스를, 전문가 병렬은 MoE 전문가를 나눈다.
- 통신이 잦은 차원일수록 대역폭 높은 연결 안쪽에: TP(서버 내) → PP → DP(가장 바깥).
- 실습: DDP와 FSDP는 수학적으로 같은 결과를 내고(손실 일치), 텐서 병렬은 all-reduce 한 번으로 단일 계산을 재현한다.

## 확인 문제

1. (🟢) 번역 프로젝트 비유에서 '텐서 병렬 팀이 옆자리에 앉아야 하는 이유'를 통신 관점에서 설명하라.
2. (🟡) 13B 모델을 GPU 8장에서 ZeRO-1, ZeRO-2, ZeRO-3으로 학습할 때 GPU당 모델 상태 메모리를 계산하라.
3. (🟡) 파이프라인 단계 8개, 마이크로배치 32개일 때 GPipe의 버블 비율은?
4. (🟡) 실습에서 `world_size`를 4로 늘려 실행하고(`--nproc_per_node=4`), FSDP가 보유하는 파라미터 비율과 텐서 병렬 조각 모양이 어떻게 바뀌는지 확인하라.
5. (🔴) MLP의 두 행렬을 모두 열 방향으로 나누면 어떤 통신이 추가로 필요한가? Megatron 방식이 왜 '열 → 행' 순서인지 설명하라.
6. (🔴) GPU 1,024장, TP 8, PP 8일 때 DP 차원은? 전역 배치 1,024 시퀀스, 마이크로배치 1이면 파이프라인당 마이크로배치는 몇 개이고 버블 비율은 얼마인가?

## 참고문헌

- [DeepSeek-AI 2024] DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437.
- [Douillard 2023] Douillard et al. *DiLoCo: Distributed Low-Communication Training of Language Models.* arXiv:2311.08105.
- [Grattafiori 2024] Grattafiori et al. *The Llama 3 Herd of Models.* arXiv:2407.21783.
- [Huang 2019] Huang et al. *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism.* NeurIPS.
- [Korthikanti 2023] Korthikanti et al. *Reducing Activation Recomputation in Large Transformer Models.* MLSys.
- [Li 2020] Li et al. *PyTorch Distributed: Experiences on Accelerating Data Parallel Training.* VLDB.
- [Liu 2023] Liu, Zaharia & Abbeel. *Ring Attention with Blockwise Transformers for Near-Infinite Context.* ICLR 2024.
- [Narayanan 2021] Narayanan et al. *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM.* SC21.
- [Rajbhandari 2020] Rajbhandari et al. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.* SC20.
- [Shoeybi 2019] Shoeybi et al. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism.* arXiv:1909.08053.
- [Zhao 2023] Zhao et al. *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel.* VLDB.
