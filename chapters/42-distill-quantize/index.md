# 42장. 증류·양자화·가지치기 — 지식 증류, GPTQ, AWQ, GGUF, 투기적 디코딩 {#ch42}

> **한 줄 요약** — 다 배운 큰 모델을 더 작고 빠르고 싸게 만드는 기술들: 큰 모델의 지식을 작은 모델에 옮기고(증류), 숫자를 더 적은 비트로 적고(양자화), 덜 중요한 연결을 잘라 내고(가지치기), 작은 모델에게 초안을 맡긴다(투기적 디코딩).
>
> 난이도: 🟢 42.1 · 🟡 42.2–42.6 · 🔴 42.7

## 42.1 두꺼운 백과사전을 문고판으로 🟢

열 권짜리 백과사전을 여행 가방에 넣을 수는 없습니다. 출판사는 몇 가지 방법으로 문고판을 만듭니다.

- **요약본 쓰기** — 박식한 선생님이 핵심만 골라 얇은 책을 새로 씁니다. 선생님은 정답뿐 아니라 "이건 저것과 비슷하다"는 뉘앙스까지 전해 줍니다. → **지식 증류**
- **작은 글씨로 인쇄** — 내용은 그대로 두고 글자를 작게, 종이를 얇게 합니다. 너무 작으면 읽을 수 없게 됩니다. → **양자화**
- **덜 중요한 쪽 빼기** — 거의 아무도 읽지 않는 부록과 중복 설명을 덜어 냅니다. → **가지치기**
- **조수가 미리 읽어 주기** — 빠른 조수가 다음 문장을 짐작해 읽고, 선생님은 맞는지만 확인합니다. → **투기적 디코딩**

1부터 41장까지 우리는 모델을 **크게, 잘** 만드는 법을 배웠습니다. 이 장은 그 반대편, 모델을 **작게, 빠르게** 만드는 법입니다. 사용자가 실제로 만나는 모델, 즉 노트북의 로컬 모델이나 휴대폰 속 모델, 저렴한 API 뒤의 모델은 거의 모두 이 장의 기술을 거친 것들입니다.

## 42.2 왜 추론은 메모리가 병목인가 🟡

언어 모델이 토큰 하나를 생성할 때마다 **모든 가중치를 메모리에서 한 번씩 읽어야** 합니다. 7B 모델을 FP16(파라미터당 2바이트)으로 두면 토큰 하나에 약 14GB를 읽습니다. 메모리 대역폭이 초당 1TB인 GPU라도 이론적 상한은 초당 약 70토큰입니다. 이때 계산 장치는 대부분 놀고 있습니다. 배치가 작은 생성 단계는 **메모리 대역폭에 묶인(memory-bound)** 작업이기 때문입니다(43장).

그래서 가중치를 4비트로 줄이면 읽을 양이 1/4로 줄고, 생성 속도가 거의 그만큼 빨라집니다. 메모리에 들어가지 않던 모델이 들어가게 되는 것은 덤입니다. 양자화가 로컬 LLM 생태계의 핵심 기술이 된 이유입니다.

| 모델 크기 | FP16 | INT8 | 4비트 |
|---|---|---|---|
| 7~8B | 약 14~16GB | 약 7~8GB | 약 4~5GB |
| 70B | 약 140GB | 약 70GB | 약 35~40GB |

(가중치만의 대략치. 스케일 저장, KV 캐시, 활성화 메모리는 별도.)

## 42.3 지식 증류 🟡

### 소프트 타깃

힌턴 등[Hinton 2015]의 **지식 증류(knowledge distillation)**는 작은 학생 모델이 정답 라벨(원-핫) 대신 **교사 모델의 확률 분포 전체**를 따라 하게 합니다. "이 사진은 고양이 0.9, 호랑이 0.08, 자동차 0.0001"이라는 분포에는 "고양이는 호랑이와 비슷하고 자동차와는 다르다"는 **암흑 지식(dark knowledge)**이 담겨 있습니다.

$$\mathcal{L}_{\text{KD}} = T^2 \cdot \mathbb{D}_{\text{KL}}\Big(\text{softmax}(z_t/T)\ \Big\|\ \text{softmax}(z_s/T)\Big)$$

$z_t, z_s$는 교사와 학생의 로짓, $T$는 분포를 부드럽게 펴는 온도입니다. $T^2$는 기울기 크기를 맞추는 보정입니다. DistilBERT[Sanh 2019]는 이 방식으로 BERT를 40% 작게, 60% 빠르게 만들면서 성능의 97%를 유지했다고 보고했습니다.

### LLM 시대의 증류: 세 가지 형태

1. **로짓 증류** — 위 식을 토큰마다 적용합니다. 교사와 학생의 **어휘가 같아야** 하므로 같은 계열 안에서 씁니다. 구글의 Gemma 2[Gemma Team 2024]는 작은 모델을 사전학습할 때 다음 토큰 정답 대신 큰 모델의 분포를 학습 목표로 썼다고 밝혔습니다.
2. **시퀀스 증류(데이터 증류)** — 교사가 생성한 **텍스트**로 학생을 SFT합니다[Kim 2016]. 어휘가 달라도 되고 API로만 접근 가능한 교사도 쓸 수 있습니다. Alpaca·Orca(36장), 그리고 DeepSeek-R1의 소형 증류 모델(41장)이 이 방식입니다. R1 논문은 소형 모델에 직접 RL을 하는 것보다 큰 추론 모델의 풀이를 증류하는 편이 더 효과적이었다고 보고했습니다.
3. **온-정책 증류** — 학생이 **스스로 생성한** 텍스트에 대해 교사가 토큰별 분포를 알려 줍니다. 교사의 텍스트만 흉내 내면 학생은 자기가 실수한 뒤의 상황을 본 적이 없어 오류가 누적되는데(노출 편향, 36장), 온-정책 증류는 이를 해결합니다. GKD[Agarwal 2024]가 대표적이며, 이 KL은 정방향($\text{KL}(p_t\|p_s)$, 모든 모드를 덮으려 함)과 역방향($\text{KL}(p_s\|p_t)$, 한 모드에 집중) 중 무엇을 쓰느냐에 따라 학생의 성향이 달라집니다.

TRL에도 증류용 트레이너가 있으며(이 책의 1.19 기준 `trl.experimental`의 GKD 등), 41장의 R1 증류처럼 단순 SFT로 하는 시퀀스 증류가 실무에서 가장 흔합니다.

> ⚖ **약관 주의** — 상용 API의 출력으로 경쟁 모델을 학습하는 것은 많은 서비스 약관에서 금지됩니다. 증류용 교사 모델은 라이선스를 확인하세요(52장).

## 42.4 양자화 🟡

![그림 42-1. 대칭 RTN 양자화. 스케일 하나를 행 전체에 쓰면 이상치 때문에 눈금이 넓어지고, 그룹마다 스케일을 두면 이 피해가 그룹 안에 갇힌다.](figures/01-quant-grid.svg)

### 기본: 눈금에 맞추기

$b$비트 대칭 양자화는 실수 $w$를 $2^b$개 정수 중 하나로 바꿉니다.

$$s = \frac{\max|w|}{2^{b-1}-1},\qquad q = \text{round}(w/s),\qquad \hat w = q\cdot s$$

가장 단순한 이 방법을 **RTN(round-to-nearest)**이라 합니다. 설계 선택지는 이렇습니다.

- **무엇을**: 가중치만(W4A16, 가장 흔함) / 가중치와 활성화 모두(W8A8, 처리량 중시 서버) / KV 캐시(43장)
- **스케일 단위**: 텐서 전체 / 출력 채널(행)별 / **그룹별**(보통 32~128개 묶음). 작을수록 정확하지만 스케일 저장 비용이 듭니다.
- **언제**: 학습 후 양자화(post-training quantization, PTQ) / 양자화를 고려한 학습(quantization-aware training, QAT)
- **형식**: 정수(INT8, INT4) / 부동소수(FP8, FP4) / NF4(37장 QLoRA의 정규분포 분위수 눈금)

### 이상치 문제

LLM 양자화가 CNN보다 어려운 이유는 **이상치(outlier)**입니다. LLM.int8()[Dettmers 2022]은 6.7B 이상 규모의 모델에서 특정 은닉 차원의 활성화가 다른 값보다 수십 배 큰 '창발적 이상치 특징'이 나타나 단순 INT8 양자화를 망친다는 것을 보였고, 이상치 차원만 FP16으로 따로 계산하는 혼합 정밀도로 해결했습니다. SmoothQuant[Xiao 2023]는 활성화의 이상치를 수학적으로 등가인 변환으로 가중치 쪽에 옮겨 W8A8을 가능하게 했습니다.

### GPTQ와 AWQ: 4비트를 가능하게 한 두 방법

**GPTQ**[Frantar 2022]는 가중치를 한 열씩 양자화하면서, 생긴 오차를 **아직 양자화하지 않은 열들에 보정**해 나갑니다. 소량의 보정 데이터로 계산한 2차 정보(헤시안 근사)를 이용해 "이 열의 오차를 어느 가중치가 메꾸면 출력이 가장 덜 변하는가"를 계산합니다. 175B 모델을 GPU 한 장에서 몇 시간 만에 3~4비트로 양자화하면서 정확도 손실을 작게 유지했다고 보고했습니다.

**AWQ**[Lin 2023]는 관찰에서 출발합니다. **활성화가 큰 입력 채널에 연결된 약 1%의 가중치**가 특히 중요하다는 것입니다. 이 채널만 FP16으로 남기는 대신, 양자화 전에 그 채널을 스케일 업(활성화 쪽은 스케일 다운)해 상대적 양자화 오차를 줄입니다. 하드웨어 친화적이고 보정 데이터 과적합이 적어 널리 쓰입니다.

| 방법 | 대상 | 핵심 아이디어 | 주 사용처 |
|---|---|---|---|
| RTN | 가중치 | 반올림 | 기준선, 8비트 |
| LLM.int8() | W8A8 | 이상치 차원 FP16 분리 | bitsandbytes 8bit |
| SmoothQuant | W8A8 | 활성화 이상치를 가중치로 이동 | 서버 처리량 |
| GPTQ | 가중치 3~4비트 | 2차 정보로 오차 보정 | GPU 추론 |
| AWQ | 가중치 4비트 | 중요 채널 스케일 보호 | GPU 추론, vLLM |
| NF4 | 가중치 4비트 | 정규분포 분위수 눈금 | QLoRA 학습(37장) |
| GGUF k-quants | 가중치 2~8비트 | 블록·초블록 스케일, 층별 혼합 | llama.cpp, CPU/Mac |

### GGUF와 로컬 실행

**GGUF**는 llama.cpp 프로젝트의 모델 파일 형식으로, 가중치·토크나이저·메타데이터를 한 파일에 담습니다. `Q4_K_M`, `Q5_K_S`, `Q8_0` 같은 이름은 양자화 방식을 뜻하는데, 'K' 계열은 블록 단위 스케일을 다시 상위 블록에서 양자화하는 계층 구조를 쓰고, 'M/S/L'은 층마다 비트를 얼마나 섞는지를 나타냅니다. Ollama, LM Studio 같은 도구가 이 형식을 써서 노트북에서 LLM을 돌립니다. 실무에서 `Q4_K_M`이 크기와 품질의 균형점으로 많이 쓰입니다.

### FP8과 학습 단계의 저정밀도

양자화는 추론만의 이야기가 아닙니다. 최신 GPU는 FP8 연산을 지원하고, DeepSeek-V3는 대규모 사전학습 자체를 FP8 혼합 정밀도로 수행했다고 보고했습니다(48장). 추론 쪽에서는 FP8 W8A8이 품질 손실이 거의 없는 '안전한 기본값'으로 자리 잡았고, 더 낮은 FP4 형식도 하드웨어 지원이 늘고 있습니다.

## 42.5 가지치기 🟡

**가지치기(pruning)**는 가중치 일부를 0으로 만들어 제거합니다.

- **비구조적 가지치기** — 개별 가중치를 0으로. SparseGPT[Frantar 2023]는 GPTQ와 같은 2차 보정으로 대형 LLM의 가중치 50%를 재학습 없이 제거했고, Wanda[Sun 2023]는 "가중치 크기 × 입력 활성화 크기"라는 단순한 점수만으로 비슷한 결과를 냈습니다. 문제는 **불규칙한 0은 일반 하드웨어에서 속도 이득이 거의 없다**는 것입니다.
- **반구조적(2:4) 희소성** — 4개 중 2개를 0으로 만드는 패턴은 NVIDIA Ampere 이후 GPU가 하드웨어로 가속합니다.
- **구조적 가지치기** — 어텐션 헤드, FFN 뉴런, 층 전체를 제거해 실제로 작은 밀집 모델을 만듭니다. 품질 손실이 커서 **증류와 함께** 씁니다. NVIDIA의 Minitron[Muralidharan 2024]은 큰 모델을 폭·깊이 방향으로 가지치기한 뒤 증류로 회복시켜, 작은 모델을 처음부터 학습하는 것보다 훨씬 적은 토큰으로 경쟁력 있는 모델을 만들었다고 보고했습니다.

## 42.6 실습: 직접 만든 양자화로 크기와 품질 재기 💻

bitsandbytes는 CUDA 전용이라 Mac에서는 쓸 수 없습니다. 대신 RTN 양자화를 직접 구현해 **양자화 → 즉시 복원**하는 '가짜 양자화(fake quantization)'로 품질 변화를 재고, 크기는 이론값으로 계산합니다. 실제 4비트 커널은 아니므로 속도 이득은 없지만, 어떤 설정이 품질을 지키는지는 정확히 볼 수 있습니다. 대상은 SmolLM2-135M-Instruct의 모든 선형층이고, 품질 지표는 코드에 내장한 영어 문단의 **퍼플렉서티(PPL, 낮을수록 좋음)**와 짧은 질문에 대한 생성입니다.

```python
def fake_quant(w, bits, group):
    qmax = 2 ** (bits - 1) - 1
    g = w.reshape(-1, group) if group else w.reshape(w.shape[0], -1)   # 그룹 또는 행 단위
    s = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax       # 스케일
    q = (g / s).round().clamp(-qmax - 1, qmax)                          # 정수 눈금
    return (q * s).reshape(w.shape)                                     # 복원
```

실제 실행 결과입니다(MPS).

```text
전체 파라미터 134.5M, 그중 양자화 대상 선형층 106.2M (임베딩은 lm_head와 공유되어 제외)

설정                         선형층 크기(MB)      PPL  생성
원본 (FP16 크기 기준)                 212.3    18.01  'The capital of France is Paris.'
INT8 채널별                        106.5    17.99  'The capital of France is Paris.'
INT4 채널별                         53.4    41.90  'The capital of France is Paris, France, with the French people welcoming you warmly.'
INT4 그룹128                       54.7    30.43  'Paris is the capital of France.'
INT3 채널별                         40.1 24617.78  '...\n.\n.\n\n.\n.\n.\n. A whole (You Two (.&'
INT3 그룹128                       41.5   466.76  '(Is for a 1000\n\n(  (  (  (  (  (  ('

이상치 없음      : 4비트 평균 오차  행 전체 스케일 0.00288 / 그룹128 0.00210
이상치 있음(1.0) : 4비트 평균 오차  행 전체 스케일 0.01572 / 그룹128 0.00253
```

**INT8은 공짜에 가깝다.** 크기는 절반, PPL은 18.01 → 17.99로 사실상 같습니다(측정 잡음 수준의 차이). 8비트 가중치 양자화가 '안전한 기본값'인 이유입니다.

**INT4는 그룹 단위가 결정적이다.** 행 단위 4비트는 PPL이 41.90으로 두 배 넘게 나빠졌고, 생성도 "Paris, France, with the French people welcoming you warmly"처럼 군더더기가 붙었습니다. 그룹 128 단위로 바꾸면 스케일 저장에 1.3MB만 더 쓰고 PPL이 30.43으로 크게 회복됩니다. 그래도 원본보다 나쁩니다. 단순 RTN의 한계이며, 바로 이 격차를 줄이려고 GPTQ·AWQ가 존재합니다. 또 135M처럼 작은 모델은 파라미터 하나하나의 몫이 커서 큰 모델보다 양자화에 민감한 편입니다. 7B 이상 모델에서 GPTQ/AWQ 4비트의 손실이 작다는 보고들을 이 작은 모델의 숫자로 반박할 수는 없습니다.

**INT3에서는 무너진다.** PPL이 수백~수만으로 치솟고 생성은 무의미한 기호 열이 됩니다. 단순 RTN으로 3비트는 불가능하고, 이 영역은 GPTQ 같은 오차 보정이나 QAT가 있어야 들어갈 수 있습니다.

**이상치 실험이 그 이유를 보여 준다.** 4,096개 가중치(표준편차 0.02)에 값 1.0인 이상치 하나를 넣자, 행 전체에 스케일 하나를 쓰는 경우 평균 오차가 0.00288 → 0.01572로 5배 넘게 커졌습니다. 이상치 하나가 눈금 간격을 넓혀 나머지 4,095개를 모두 거칠게 만든 것입니다(그림 42-1). 그룹 128 단위에서는 이상치가 속한 그룹만 손해를 보므로 0.00253으로 거의 그대로입니다.

### 투기적 디코딩도 재 보았다

`--spec` 옵션은 투기적 디코딩을 시험합니다. 결과를 이해하려면 원리부터 봅시다.

![그림 42-2. 투기적 디코딩. 작은 초안 모델이 k개 토큰을 제안하고, 큰 목표 모델이 한 번의 순전파로 검증한다.](figures/02-speculative.svg)

**투기적 디코딩(speculative decoding)**[Leviathan 2023; Chen 2023]은 작은 **초안 모델**이 토큰 $k$개를 빠르게 생성하면, 큰 **목표 모델**이 그 $k$개 위치를 **한 번의 순전파로 병렬 검증**합니다. 목표 모델의 확률 $p$와 초안의 확률 $q$를 비교해 $\min(1, p/q)$ 확률로 수락하고, 처음 거절된 위치에서는 보정된 분포로 다시 뽑습니다. 이 규칙 덕분에 **출력 분포는 목표 모델 단독과 수학적으로 똑같습니다**. 품질 손실 없는 가속이지요. 생성 단계가 메모리 대역폭에 묶여 있어 $k$개 위치를 검증하는 비용이 1개를 생성하는 비용과 거의 같다는 점(42.2절)을 이용합니다. 초안 모델 대신 목표 모델에 여러 개의 예측 헤드를 붙이는 Medusa[Cai 2024], 특징 수준에서 초안을 만드는 EAGLE[Li 2024] 같은 변형도 있습니다.

SmolLM2-360M-Instruct를 목표, 135M을 초안으로 Hugging Face의 assisted generation을 돌린 실제 결과입니다.

```text
=== 투기적 디코딩 (assisted generation) ===
  목표 모델 단독 (360M)        96토큰 2.41s (39.8 tok/s)  앞부분: 'The sky is blue because of a phenomenon known as Rayleigh scattering. This occurs when sunlight enters Earth'
  + 초안 135M              96토큰 6.89s (13.9 tok/s)  앞부분: 'The sky is blue because of a phenomenon known as Rayleigh scattering. This occurs when sunlight enters Earth'
```

**출력은 똑같지만 3배 가까이 느려졌습니다.** 실패한 실험이 아니라 중요한 교훈입니다. 투기적 디코딩이 이득을 보려면 (1) 목표 모델이 충분히 커서 생성이 메모리 대역폭에 묶여 있어야 하고, (2) 초안 모델이 목표보다 **훨씬** 작아야(보통 수십 분의 1) 하며, (3) 초안의 수락률이 높아야 합니다. 360M 모델은 MPS에서 이미 빠르고, 135M 초안은 목표의 3분의 1 크기라 초안 생성 비용이 큰 데다, 두 모델을 번갈아 호출하는 파이썬·커널 실행 오버헤드가 이득을 압도합니다. 70B 목표 + 1B 초안 같은 조합에서 2~3배 가속이 보고되는 것과는 조건이 전혀 다릅니다. 최적화 기법은 **항상 자기 환경에서 재 보아야** 합니다.

> 🧪 **해 볼 것** — (1) 그룹 크기를 32, 64로 줄여 INT4 PPL이 어디까지 회복되는지, 그리고 크기가 얼마나 늘어나는지 표로 만들어 보세요. (2) `lm_head`(임베딩과 공유됨)까지 양자화하면 어떻게 되는지 보세요. (3) CUDA 환경이라면 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")`로 실제 4비트 모델을 불러 같은 PPL을 재 보세요.

## 42.7 연구자 노트: 몇 비트까지 내려갈 수 있나 🔴

- **비트당 성능 스케일링**: Dettmers와 Zettlemoyer[Dettmers 2023b]는 다양한 모델 크기와 비트 수를 비교해, **같은 메모리 예산이라면 4비트 큰 모델이 16비트 작은 모델보다 낫다**는 결과를 보고했습니다. 이후 실무의 기본 선택이 '큰 모델을 4비트로'가 된 근거입니다.
- **1비트 근처**: BitNet b1.58[Ma 2024]은 가중치를 {−1, 0, +1}의 세 값(약 1.58비트)으로 제한한 채 **처음부터 학습**하면 일정 규모 이상에서 FP16 모델에 근접한다고 보고했습니다. PTQ로는 불가능한 영역을 QAT로 연 셈입니다.
- **과학습 모델은 양자화가 어렵다**: 같은 크기에서 더 많은 토큰으로 학습한 모델일수록 학습 후 양자화의 손실이 커진다는 연구[Kumar 2024]가 있습니다. 가중치에 정보가 빽빽하게 담길수록 반올림의 피해가 크다는 직관과 맞습니다. 최신 소형 모델(수조~수십조 토큰 학습)을 양자화할 때 주의할 점입니다.
- **양자화와 안전**: 양자화가 모델의 안전 행동이나 다국어 성능에 불균등한 영향을 줄 수 있다는 보고가 있어, 양자화 후에는 영어 벤치마크뿐 아니라 한국어·안전 평가를 다시 돌려야 합니다.

> 🛡 **안전·보안 박스 — 작게 만든 모델의 위험**
>
> - **양자화 백도어**: FP16에서는 정상으로 동작하다가 **양자화하면 악성 행동이 나타나도록** 설계된 모델이 가능하다는 연구[Egashira 2024]가 있습니다. 원본 모델을 평가했다고 양자화본이 안전한 것은 아닙니다. 배포하는 바로 그 파일을 평가하세요.
> - **파일 형식의 위험**: 모델 파일은 실행 코드가 될 수 있습니다. PyTorch의 pickle 기반 파일은 로드만 해도 임의 코드가 실행될 수 있으므로 safetensors를 쓰고, GGUF 파서 같은 네이티브 코드의 취약점도 꾸준히 보고되므로 로더를 최신으로 유지하세요(72장).
> - **증류로 안전장치 벗기기**: 정렬된 모델의 출력만 증류하면 거절 행동은 데이터에서 빠지기 쉬워 학생 모델의 안전성이 낮아질 수 있습니다. 증류 데이터에 안전 예시를 의도적으로 포함하세요.

## 정리

- LLM 생성은 메모리 대역폭에 묶여 있어, 가중치 비트를 줄이면 크기와 속도가 함께 개선된다.
- 증류: 로짓(같은 어휘), 시퀀스(교사의 텍스트로 SFT), 온-정책(학생의 텍스트에 교사가 지도). 소형 추론 모델은 대부분 시퀀스 증류로 만든다.
- 양자화: INT8은 거의 무손실, 4비트는 그룹 스케일과 GPTQ·AWQ 같은 오차 보정이 필요, 3비트 이하는 특수 기법이나 QAT의 영역. 이상치가 핵심 난제다.
- 가지치기는 하드웨어 친화적 구조(2:4, 구조적)여야 속도 이득이 있고, 구조적 가지치기는 증류와 짝을 이룬다.
- 투기적 디코딩은 출력 분포를 바꾸지 않는 가속이지만, 모델 크기 비율과 환경이 맞아야 이득이 난다. 실습에서는 오히려 2.9배 느려졌다.

## 확인 문제

1. (🟢) 백과사전 비유의 네 가지 방법을 이 장의 기술 이름과 짝지어라.
2. (🟡) 13B 모델을 4비트(그룹 128, FP16 스케일)로 양자화하면 가중치는 대략 몇 GB인가? 스케일 저장 비용을 포함해 계산하라.
3. (🟡) 실습에서 이상치 하나가 행 단위 양자화 오차를 5배로 키운 이유를 스케일 식으로 설명하라.
4. (🟡) 투기적 디코딩이 출력 분포를 바꾸지 않는다는 것은 무슨 뜻이며, greedy 생성에서 두 출력 문자열이 같은 이유는?
5. (🔴) 실습의 투기적 디코딩을 빠르게 만들려면 어떤 조건을 바꿔야 하는가? 초안 크기, 수락률, k의 관점에서 간단한 속도 모델을 세워 보라.

## 참고문헌

- [Hinton 2015] Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531.
- [Kim 2016] Kim, Rush. *Sequence-Level Knowledge Distillation.* EMNLP.
- [Sanh 2019] Sanh et al. *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
- [Agarwal 2024] Agarwal et al. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD).* ICLR.
- [Gemma Team 2024] Gemma Team. *Gemma 2: Improving Open Language Models at a Practical Size.* arXiv:2408.00118.
- [Dettmers 2022] Dettmers et al. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS.
- [Dettmers 2023b] Dettmers, Zettlemoyer. *The case for 4-bit precision: k-bit Inference Scaling Laws.* ICML.
- [Xiao 2023] Xiao et al. *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models.* ICML.
- [Frantar 2022] Frantar et al. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* ICLR 2023.
- [Lin 2023] Lin et al. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* MLSys 2024.
- [Frantar 2023] Frantar, Alistarh. *SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot.* ICML.
- [Sun 2023] Sun et al. *A Simple and Effective Pruning Approach for Large Language Models (Wanda).* ICLR 2024.
- [Muralidharan 2024] Muralidharan et al. *Compact Language Models via Pruning and Knowledge Distillation.* NeurIPS.
- [Ma 2024] Ma et al. *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits.* arXiv:2402.17764.
- [Kumar 2024] Kumar et al. *Scaling Laws for Precision.* ICLR 2025.
- [Leviathan 2023] Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML.
- [Chen 2023] Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv:2302.01318.
- [Cai 2024] Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.* ICML.
- [Li 2024] Li et al. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty.* ICML.
- [Egashira 2024] Egashira et al. *Exploiting LLM Quantization.* NeurIPS.
