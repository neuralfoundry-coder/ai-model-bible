# 37장. LoRA·QLoRA 파인튜닝 실전 {#ch37}

> **한 줄 요약** — 수십억 개의 가중치는 그대로 얼려 두고, 그 옆에 붙인 아주 작은 행렬 두 개만 학습해 모델을 내 목적에 맞게 바꾸는 기술.
>
> 난이도: 🟢 37.1 · 🟡 37.2–37.5 · 🔴 37.6

## 37.1 두꺼운 교과서에 포스트잇 붙이기 🟢

1,000쪽짜리 교과서를 내 시험 범위에 맞게 고치고 싶다고 해 봅시다. 책 전체를 다시 쓰는 것(전체 미세조정)은 비싸고, 원래 내용을 망칠 위험도 있습니다. 대신 필요한 쪽마다 **포스트잇**을 붙여 보충 설명을 적으면 어떨까요? 책은 그대로이고, 포스트잇만 떼면 원래 책으로 돌아갑니다. 시험이 바뀌면 다른 포스트잇 묶음을 붙이면 되고요.

**LoRA(Low-Rank Adaptation)** [Hu 2021]가 바로 이 포스트잇입니다. 2021년 마이크로소프트 연구진이 제안한 이 방법은 오늘날 오픈 모델 커스터마이징의 사실상 표준이 되었고, 이미지 생성 모델(Stable Diffusion 계열)의 "스타일 LoRA" 생태계로도 퍼졌습니다.

## 37.2 왜 '저랭크'로 충분한가 🟡

미세조정으로 생기는 가중치 변화 $\Delta W$는 거대한 $d\times d$ 행렬이지만, 연구에 따르면 그 '본질적 차원'은 매우 낮습니다[Aghajanyan 2020]. 말투를 바꾸거나 특정 형식을 익히는 정도의 변화는 몇 개의 방향만으로 표현된다는 뜻이죠. 그래서 $\Delta W$를 두 개의 얇은 행렬의 곱으로 근사합니다.

$$h = Wx + \Delta W x = Wx + \frac{\alpha}{r} B A x,\qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times d},\ r \ll d$$

![그림 37-1. LoRA의 저랭크 분해. d=4096, r=16이면 학습 파라미터가 층당 0.8%로 줄어든다.](figures/01-lora-decomp.svg)

설계상 두 가지 요령이 있습니다.

- **B를 0으로 초기화** — 학습 시작 시 $BA=0$이므로 모델은 원래 모델과 정확히 같습니다. 학습이 안정적으로 출발합니다.
- **$\alpha/r$ 스케일** — 랭크 $r$을 바꿔도 학습률을 다시 튜닝하지 않도록 크기를 맞춥니다. 실무 기본값은 $\alpha = 2r$.

학습이 끝나면 $W' = W + \frac{\alpha}{r}BA$로 **병합**할 수 있어 추론 속도 손해가 전혀 없습니다. 병합하지 않으면 하나의 베이스 모델 위에 고객별 어댑터 수백 개를 바꿔 끼우며 서빙할 수도 있습니다(S-LoRA, vLLM multi-LoRA).

## 37.3 QLoRA: 4비트로 얼리고 16비트로 배우기 🟡

LoRA를 써도 베이스 모델 가중치 자체는 메모리에 올라가야 합니다. 2023년 워싱턴대 연구진의 **QLoRA**[Dettmers 2023]는 얼려 둔 가중치를 **4비트**로 저장해 이 부담마저 줄였습니다. 65B 모델을 48GB GPU 한 장에서 미세조정한 것이 당시 큰 화제였습니다.

![그림 37-2. 7B 모델 기준 메모리 비교(배치·활성화 제외 대략치).](figures/02-qlora-memory.svg)

QLoRA의 세 가지 핵심:

1. **NF4(4-bit NormalFloat)** — 신경망 가중치가 정규분포를 따른다는 점을 이용해, 16개의 양자화 구간을 정규분포의 분위수에 맞춰 배치합니다.
2. **이중 양자화** — 양자화 스케일 상수까지 다시 8비트로 양자화해 파라미터당 약 0.37비트를 더 아낍니다.
3. **페이지드 옵티마이저** — 메모리가 순간적으로 넘칠 때 옵티마이저 상태를 CPU 메모리로 넘겨 OOM을 피합니다.

계산할 때는 4비트 가중치를 BF16으로 즉석 복원(dequantize)해 곱하고, 기울기는 LoRA 행렬에만 흐릅니다.

## 37.4 LoRA 가족 한눈에 보기 🟡

| 기법 | 핵심 아이디어 | 언제 쓰나 |
|---|---|---|
| **LoRA** [Hu 2021] | $\Delta W = BA$ | 기본값 |
| **QLoRA** [Dettmers 2023] | 4bit 베이스 + LoRA | GPU 메모리가 부족할 때 |
| **DoRA** [Liu 2024] | 가중치를 크기·방향으로 분해해 방향만 LoRA | 전체 미세조정 품질에 더 가깝게 |
| **rsLoRA** [Kalajdzievski 2023] | 스케일을 $\alpha/\sqrt{r}$로 | 큰 랭크에서 안정성 |
| **LoRA+** [Hayou 2024] | A와 B의 학습률을 다르게 | 수렴 가속 |
| **PiSSA** [Meng 2024] | 주성분(SVD)으로 A·B 초기화 | 빠른 수렴 |
| **VeRA, LoRA-FA** | 행렬 공유·동결로 파라미터 추가 절감 | 초대형 다중 어댑터 |

## 37.5 실습: 소형 LLM에 '선생님 말투' 가르치기 💻

![그림 37-3. 실습 워크플로.](figures/03-workflow.svg)

`code/lora_finetune.py`는 두 부분으로 되어 있습니다.

**(1) LoRA를 처음부터** — 핵심은 겨우 몇 줄입니다.

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)                    # ❄ 얼림
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))  # 0에서 출발
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + x @ self.A.T @ self.B.T * self.scale
```

**(2) Hugging Face PEFT로 실제 LLM** — 기본값은 CPU에서도 도는 SmolLM2-135M-Instruct이고, `--model`로 Qwen·Llama·EXAONE 등 같은 구조의 모델로 바꿀 수 있습니다.

```python
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, cfg)
model.print_trainable_parameters()
# trainable params: 4,884,480 || all params: 139,399,488 || trainable%: 3.50
```

데이터는 채팅 템플릿으로 감싸고, **프롬프트 토큰의 라벨을 −100으로 마스킹**해 답변 부분에만 손실이 걸리게 합니다. 이를 빼먹으면 모델이 질문을 따라 하는 법까지 배워 버립니다.

실무에서는 같은 일을 TRL 라이브러리의 `SFTTrainer`가 대신해 줍니다.

```python
from trl import SFTConfig, SFTTrainer
trainer = SFTTrainer(model=model_name, train_dataset=ds, peft_config=cfg,
                     args=SFTConfig(output_dir="out", num_train_epochs=3,
                                    per_device_train_batch_size=4, learning_rate=2e-4,
                                    completion_only_loss=True, bf16=True))
trainer.train()
```

실제 실행 결과(Apple M 시리즈 MPS, 60스텝, 약 1분)는 이렇습니다.

```text
[scratch] 학습 파라미터 8,192 / 전체 262,656 (3.1%)
  step   0  mse 5.07628   →  step 300  mse 0.00004
  병합 후 오차: 0.0045
trainable params: 4,884,480 || all params: 139,399,488 || trainable%: 3.5039
  step   0  loss 1.867
  step  20  loss 0.170
  step  59  loss 0.002
Q: 임베딩이 뭐야?
A: 문장 속 단어들이 서로를 얼마나 참 ...
```

손실은 0.002까지 떨어졌지만, **처음 보는 질문("임베딩")에도 어텐션의 답을 그대로 외워 내놓습니다.** 데이터 6개로 60스텝을 돌리면 생기는 전형적인 과적합입니다. 말투는 배웠지만 일반화는 못 한 셈이지요. 데이터를 수백 개로 늘리고, 검증 세트로 손실을 지켜보며, 스텝 수나 학습률을 줄여 보세요. (답이 중간에 끊긴 것은 `max_new_tokens=40` 때문입니다. 한국어는 토큰을 많이 쓰므로 29장을 참고하세요.)

GPU가 있다면 `--qlora` 옵션으로 4bit NF4 베이스를 사용합니다.

### 하이퍼파라미터 출발점

| 항목 | 권장 출발값 | 메모 |
|---|---|---|
| r / α | 16 / 32 | 복잡한 도메인 지식이면 64/128 |
| target_modules | 모든 선형층 | 어텐션만 대상으로 하면 품질 손해가 크다[Dettmers 2023] |
| 학습률 | 1e-4 ~ 2e-4 | 전체 미세조정보다 약 10배 크게 |
| 에폭 | 1~3 | 소규모 데이터는 과적합 주의 |
| 데이터 | 품질 > 양 | 고품질 1,000개로 충분한 경우가 많다[Zhou 2023, LIMA] |

## 37.6 연구자 노트: LoRA는 무엇을 배우고, 무엇을 잊는가 🔴

- **"LoRA Learns Less and Forgets Less"** [Biderman 2024] — 코드·수학처럼 새로운 지식을 대량으로 넣는 작업에서는 전체 미세조정보다 성능이 낮지만, 원래 능력은 더 잘 보존합니다. 말투·형식·도메인 적응에 강하고, 새 지식 주입에는 계속 사전학습(continued pretraining)이 더 낫습니다.
- **RL에서의 LoRA** — 최근 연구들은 강화학습 단계의 업데이트가 특히 저랭크라 랭크 1~수십의 LoRA로도 전체 미세조정에 근접한 결과를 보고합니다(41장).
- **국내 사례** — 공개된 한국어 오픈 모델(EXAONE, Kanana, Solar 계열 등) 위에 기관별 문서로 LoRA를 학습해 사내 비서를 만드는 방식이 공공·금융권에서 널리 쓰입니다. 데이터 반출이 어려운 환경에서 '모델은 공개, 어댑터는 사내'라는 구조가 잘 맞기 때문입니다.

> 🛡 **안전·보안 박스 — 파인튜닝은 안전장치도 바꾼다**
>
> - **안전 정렬의 손상**: 겉보기에 무해한 데이터 수십~수백 개로 미세조정해도 모델의 거절 행동이 크게 약해질 수 있다는 연구가 있습니다[Qi 2023]. 미세조정 후에는 반드시 안전성 평가(60장)를 다시 돌리세요.
> - **악성 어댑터**: 공개 저장소의 어댑터에 백도어가 숨어 있을 수 있습니다(62장). 출처를 확인하고, 가중치는 `pickle`이 아닌 **safetensors** 형식만 받으세요(72장).
> - **데이터 유출**: 어댑터도 학습 데이터를 암기합니다. 개인정보가 포함된 데이터는 비식별화하고, 필요하면 DP-SGD(63장)를 고려하세요.

## 정리

- LoRA: $W$는 얼리고 $\Delta W = BA$만 학습. B=0 초기화, $\alpha/r$ 스케일, 병합하면 추론 비용 0.
- QLoRA: NF4 4bit 베이스 + 이중 양자화 + 페이지드 옵티마이저로 메모리를 약 1/4로.
- 모든 선형층에 붙이고, 답변 토큰에만 손실을 주고, 미세조정 후 안전성을 다시 평가한다.

## 확인 문제

1. (🟢) 포스트잇 비유에서 '포스트잇을 떼는 것'은 LoRA의 어떤 성질에 해당하는가?
2. (🟡) $d=4096$, $r=8$일 때 한 선형층의 LoRA 파라미터 수는?
3. (🟡) B 대신 A를 0으로 초기화하면 어떤 문제가 생기는가? (힌트: 기울기)
4. (🔴) NF4의 16개 구간 값을 정규분포 분위수로 직접 계산해 보라.

## 참고문헌

- [Aghajanyan 2020] Aghajanyan et al. *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* ACL 2021.
- [Hu 2021] Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- [Dettmers 2023] Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
- [Zhou 2023] Zhou et al. *LIMA: Less Is More for Alignment.* NeurIPS.
- [Qi 2023] Qi et al. *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* ICLR 2024.
- [Kalajdzievski 2023] *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA.* arXiv:2312.03732.
- [Liu 2024] Liu et al. *DoRA: Weight-Decomposed Low-Rank Adaptation.* ICML.
- [Hayou 2024] Hayou et al. *LoRA+: Efficient Low Rank Adaptation of Large Models.* ICML.
- [Meng 2024] Meng et al. *PiSSA: Principal Singular Values and Singular Vectors Adaptation.* NeurIPS.
- [Biderman 2024] Biderman et al. *LoRA Learns Less and Forgets Less.* TMLR.
