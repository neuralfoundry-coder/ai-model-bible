# 36장. 지시 따르기 SFT {#ch36}

> **한 줄 요약** — 인터넷 글을 이어 쓰던 모델에게 "질문을 받으면 이렇게 답한다"는 모범 답안 수천~수십만 개를 보여 주어, 말을 알아듣는 조수로 바꾸는 첫 번째 사후학습 단계.
>
> 난이도: 🟢 36.1 · 🟡 36.2–36.6 · 🔴 36.7

## 36.1 책을 다 읽은 신입 사원에게 업무 매뉴얼 주기 🟢

도서관의 책을 모두 읽은 신입 사원이 있다고 해 봅시다. 아는 것은 엄청나게 많지만, 상사가 "이 보고서 세 줄로 요약해 줘"라고 하면 엉뚱하게 보고서의 다음 쪽을 이어서 써 버립니다. 책을 읽는 동안 배운 것은 '글이 어떻게 이어지는가'였지, '부탁을 받으면 어떻게 응하는가'가 아니었기 때문입니다.

이 사원에게 필요한 것은 새 지식이 아니라 **업무 매뉴얼과 모범 답안집**입니다. "요약해 달라는 요청에는 이렇게", "모르는 것을 물으면 이렇게", "위험한 부탁에는 이렇게" 같은 사례를 수천 개 보여 주면, 사원은 이미 아는 지식을 올바른 형식으로 꺼내 쓰는 법을 금세 익힙니다.

사전학습을 마친 언어 모델이 바로 이 신입 사원입니다. 2~11장과 22~35장에서 본 것처럼, 사전학습은 수조 개의 토큰으로 **다음 토큰 예측**만 학습합니다. 그 결과 모델은 문법, 사실, 추론의 재료를 풍부하게 갖지만, "프랑스의 수도는?"이라고 물으면 "독일의 수도는? 이탈리아의 수도는?"처럼 퀴즈 목록을 이어 쓰기도 합니다. 인터넷에는 그런 목록이 흔하니까요.

**지도 미세조정(supervised fine-tuning, SFT)**, 또는 **지시 미세조정(instruction tuning)**은 (지시, 모범 응답) 쌍을 모아 모델을 한 번 더 학습시키는 단계입니다. 손실 함수는 사전학습과 똑같은 교차엔트로피이지만, 데이터가 '사람이 원하는 대화'로 바뀝니다. 이 장에서는 SFT가 무엇을 바꾸고 무엇을 바꾸지 못하는지, 데이터는 어디서 오는지, 채팅 템플릿과 손실 마스크 같은 실무 세부를 다루고, TRL의 `SFTTrainer`로 직접 실험합니다.

## 36.2 역사: GPT-3에서 InstructGPT, FLAN까지 🟡

2020년 GPT-3는 몇 개의 예시를 프롬프트에 넣는 **퓨샷(few-shot)** 방식으로 놀라운 능력을 보였지만, 지시를 그냥 문장으로 주면 자주 엇나갔습니다. 이 간극을 메운 연구가 2021~2022년에 두 갈래로 등장합니다.

**FLAN 계열 — 공개 과제를 지시문으로 바꾸기.** 구글의 FLAN[Wei 2021]은 번역, 감성 분류, 자연어 추론 같은 기존 NLP 데이터셋 60여 개를 "다음 문장이 긍정인지 부정인지 답하라" 같은 자연어 지시 템플릿으로 감쌌습니다. 이렇게 학습한 모델은 **학습 때 보지 못한 종류의 과제**에서도 제로샷 성능이 크게 올랐습니다. 지시를 따르는 능력 자체가 일반화된다는 증거였죠. 같은 시기 BigScience의 T0[Sanh 2021]도 비슷한 결론을 냈고, 이후 Flan-T5/Flan-PaLM[Chung 2022]은 과제 수를 1,800여 개로 늘리고 사고 사슬(chain-of-thought) 예시를 섞으면 추론 성능까지 좋아진다는 것을 보였습니다.

**InstructGPT — 사람이 직접 쓴 시범.** OpenAI의 InstructGPT[Ouyang 2022]는 실제 API 사용자가 보낸 프롬프트에 라벨러가 직접 모범 답안을 쓰게 했습니다. SFT 데이터는 약 1.3만 개 프롬프트 규모였고, 이 SFT 모델이 다음 단계인 보상 모델과 PPO(38장)의 출발점이 되었습니다. 논문의 유명한 결과는, 1.3B 크기의 InstructGPT 출력을 사람들이 175B GPT-3 출력보다 더 선호했다는 것입니다. 규모보다 '정렬'이 체감 품질에 더 큰 영향을 줄 수 있음을 보여 준 사건이었습니다.

**합성 데이터의 시대.** 2022년 말 ChatGPT 이후 오픈 진영은 사람 라벨링 비용을 줄이려 **모델이 만든 지시 데이터**로 눈을 돌립니다. Self-Instruct[Wang 2022]는 사람이 쓴 씨앗 과제 175개에서 출발해 모델이 새 지시와 답을 스스로 생성하고 걸러 내는 방법을 제안했고, 스탠퍼드의 Alpaca[Taori 2023]는 이 방법으로 5.2만 개 데이터를 만들어 LLaMA 7B를 미세조정했습니다. 이후 Vicuna(실제 사용자 대화 공유 데이터), Orca[Mukherjee 2023](강한 모델의 단계별 설명을 모방), UltraChat 등으로 이어졌습니다.

**양보다 질.** 메타의 LIMA[Zhou 2023]는 엄선한 1,000개의 예시만으로 SFT한 65B 모델이 당대 상용 모델과 견줄 만한 응답을 낸다고 보고하며 **표면 정렬 가설(superficial alignment hypothesis)**을 제안했습니다. 모델의 지식과 능력은 거의 전부 사전학습에서 오고, 정렬은 그중 어떤 '형식과 스타일'로 꺼낼지를 가르칠 뿐이라는 주장입니다. 이 가설은 지나치게 단순하다는 반론도 있지만, "SFT 데이터는 많을수록 좋다"는 직관을 바로잡는 데 큰 역할을 했습니다.

![그림 36-2. 사후학습 파이프라인에서 SFT의 위치. SFT 모델은 이후 선호 학습의 출발점(참조 모델)이 된다.](figures/02-sft-pipeline.svg)

## 36.3 SFT의 수식과 '손실 마스크' 🟡

데이터 한 개는 프롬프트 $x$(시스템 지시 + 사용자 메시지)와 응답 $y = (y_1, \dots, y_T)$로 이루어집니다. SFT는 응답의 로그 우도를 최대화합니다.

$$\mathcal{L}_{\text{SFT}}(\theta) = -\,\mathbb{E}_{(x,y)\sim\mathcal{D}} \left[ \frac{1}{T}\sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}) \right]$$

사전학습 손실과 다른 점은 단 하나, **합이 응답 토큰에 대해서만** 이루어진다는 것입니다. 구현에서는 입력 전체 `input_ids`를 그대로 넣되, 라벨 텐서에서 프롬프트 위치를 `-100`으로 바꿉니다. PyTorch의 `CrossEntropyLoss`는 기본적으로 `ignore_index=-100`인 위치를 무시하므로, 프롬프트 토큰은 **맥락으로는 쓰이되 예측 대상은 아니게** 됩니다.

![그림 36-1. 채팅 템플릿으로 감싼 학습 예시와 손실 마스크. 회색 구간은 라벨 −100, 초록 구간만 손실에 기여한다.](figures/01-sft-masking.svg)

왜 프롬프트를 가릴까요? 세 가지 이유가 있습니다.

1. **학습 신호의 낭비** — 프롬프트는 사용자가 쓰는 것이므로 모델이 그것을 생성할 일은 없습니다. 프롬프트가 길고 응답이 짧은 데이터(요약, 분류)에서는 손실의 대부분이 엉뚱한 곳에 쓰입니다.
2. **잘못된 행동 학습** — 시스템 프롬프트나 사용자 질문을 '따라 쓰는' 경향이 생길 수 있습니다.
3. **템플릿 토큰의 과적합** — 모든 예시에 똑같이 들어가는 시스템 프롬프트를 수천 번 외우는 것은 의미가 없습니다.

다만 연구 결과는 생각만큼 일방적이지 않습니다. 응답이 아주 짧은 데이터에서는 프롬프트에도 약한 손실을 주는 것이 도움이 된다는 보고도 있습니다[Shi 2024]. 기본값은 마스킹, 예외는 실험으로 확인한다고 기억하면 됩니다.

### 여러 턴 대화와 패킹

여러 턴 대화에서는 **모든 assistant 턴**에 손실을 걸고, user 턴과 시스템 메시지는 가립니다. TRL에서는 데이터가 `messages` 형식일 때 `assistant_only_loss=True`, `prompt`/`completion` 형식일 때 `completion_only_loss=True`(기본값)가 이 역할을 합니다.

짧은 예시가 많으면 GPU가 패딩 토큰을 계산하느라 시간을 낭비합니다. **패킹(packing)**은 여러 예시를 한 시퀀스에 이어 붙여 길이를 꽉 채우는 기법입니다. 이때 앞 예시의 토큰을 뒷 예시가 어텐션으로 '엿보지' 않도록, 예시 경계마다 위치 ID를 다시 0부터 세고 블록 대각 어텐션 마스크(FlashAttention의 가변 길이 커널)를 쓰는 것이 정석입니다. 마스크 없이 단순히 이어 붙이면 문맥 오염이 생기지만, 대규모 학습에서는 그 영향이 작다고 보고 단순 패킹을 쓰는 경우도 있습니다.

## 36.4 채팅 템플릿: 보이지 않는 문법 🟡

언어 모델에는 '사용자'나 '조수'라는 개념이 없습니다. 오직 토큰 열만 있을 뿐이죠. 그래서 역할을 구분하는 **특수 토큰과 서식**, 즉 **채팅 템플릿(chat template)**이 필요합니다. 실습에 쓰는 SmolLM2는 OpenAI가 공개했던 ChatML 형식을 따릅니다. 실제 토크나이저가 만들어 낸 문자열은 다음과 같습니다(실행 결과 그대로).

```text
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
{"country": "France", "capital": "Paris"}<|im_end|>
```

사용자가 시스템 메시지를 넣지 않았는데도 기본 시스템 프롬프트가 자동으로 붙은 것에 주의하세요. 이것도 템플릿(Jinja2 코드로 `tokenizer_config.json`에 저장됨)의 일부입니다. 모델 계열마다 형식이 다릅니다.

| 계열 | 턴 시작/끝 표지(개략) | 특징 |
|---|---|---|
| ChatML (Qwen, SmolLM 등) | `<|im_start|>역할` … `<|im_end|>` | 가장 널리 쓰이는 형식 |
| Llama 3 | `<|start_header_id|>역할<|end_header_id|>` … `<|eot_id|>` | 헤더 토큰으로 역할 구분 |
| Gemma | `<start_of_turn>user` … `<end_of_turn>` | 별도 system 역할 없음 |
| 추론 모델 | `<think>` … `</think>` 후 최종 답 | 사고 과정 구간을 따로 둠(41장) |

실무에서 가장 흔한 버그는 **학습과 추론의 템플릿 불일치**입니다. 학습은 직접 만든 문자열 포맷으로 하고 서빙은 `apply_chat_template`으로 하면, 모델은 한 번도 본 적 없는 서식을 받게 되어 품질이 크게 떨어집니다. 또 응답 끝의 종료 토큰(`<|im_end|>`)에 손실을 걸지 않으면 모델이 **멈추는 법을 배우지 못해** 끝없이 생성합니다. 아래 실습 출력에서 손실 대상 토큰에 `<|im_end|>`가 포함된 것을 확인할 수 있습니다.

> 💡 **베이스 모델에 SFT를 처음 할 때** 템플릿의 특수 토큰이 어휘에 없다면 추가해야 하고, 새 토큰의 임베딩은 학습되지 않은 상태이므로 기존 임베딩 평균으로 초기화하는 것이 안전합니다. 반대로 이미 instruct 버전인 모델을 추가 학습할 때는 원래 템플릿을 그대로 쓰는 것이 원칙입니다.

## 36.5 SFT 데이터 설계 🟡

### 데이터는 어디서 오나

| 원천 | 예 | 장점 | 단점 |
|---|---|---|---|
| 사람 작성 | InstructGPT, LIMA, Dolly | 품질·의도 통제 | 비싸고 느림 |
| 기존 과제 변환 | FLAN, T0, Super-NaturalInstructions | 다양성, 정답 존재 | 대화 스타일이 딱딱함 |
| 실제 사용 로그 | ShareGPT류, WildChat | 실제 분포 반영 | 개인정보·라이선스·품질 문제 |
| 강한 모델로 합성 | Self-Instruct, Alpaca, Orca, UltraChat | 싸고 대량 | 원 모델의 오류·약관 문제 승계 |
| 검증 가능한 합성 | 코드 실행·수학 정답 검사로 필터 | 정확성 보장 | 영역이 제한됨 |

최근 공개된 대형 오픈 모델의 사후학습 보고서(예: AI2의 Tülu 3[Lambert 2024], 메타의 Llama 3[Dubey 2024])를 보면, SFT 데이터는 대부분 합성되며 그 위에 **품질 필터·중복 제거·난이도 조절·정답 검증**을 여러 겹 거칩니다. 사람은 데이터를 직접 쓰기보다 기준을 정하고 샘플을 검수하는 쪽으로 역할이 옮겨 갔습니다.

### 좋은 SFT 데이터의 조건

- **다양성**: 같은 과제라도 질문 표현, 길이, 난이도, 언어를 섞습니다. 실습에서 질문 템플릿을 3개로 만든 이유입니다.
- **정확성**: 모델은 틀린 답도 충실히 배웁니다. 특히 모델이 사전학습에서 알지 못하는 사실을 SFT로 억지로 가르치면 **환각이 늘어난다**는 연구가 있습니다[Gekhman 2024]. 모델은 '새 사실'보다 '모르는 것도 아는 척 답하는 습관'을 배우기 쉽습니다.
- **일관된 스타일**: 한 데이터셋 안에서 말투, 마크다운 사용, 거절 방식이 제각각이면 모델 행동도 흔들립니다.
- **안전 데이터 포함**: 위험한 요청에 대한 바람직한 거절·안내 예시를 일정 비율 섞습니다. 반대로 거절 예시가 너무 많으면 무해한 질문까지 거절하는 **과잉 거절(over-refusal)**이 생깁니다.
- **오염 방지**: 벤치마크 문제가 학습 데이터에 섞이면 평가가 무의미해집니다(60장). n-그램 중복 검사로 걸러 냅니다.

### 하이퍼파라미터 출발점

| 항목 | 전체 미세조정 | LoRA(37장) |
|---|---|---|
| 학습률 | 1e-5 ~ 2e-5 (소형은 ~5e-5) | 1e-4 ~ 2e-4 |
| 에폭 | 1~3 | 1~3 |
| 스케줄 | 웜업 3% + 코사인 | 동일 |
| 유효 배치 | 64~512 시퀀스 | 16~128 |
| 최대 길이 | 데이터 99분위 길이에 맞춤 | 동일 |

실무 팁 하나: SFT 손실은 금방 매우 낮아집니다. **훈련 손실이 아니라 생성 결과를 평가**해야 합니다. 손실 0.05인 모델이 손실 0.3인 모델보다 실제 대화에서 더 나쁠 수 있습니다. 소량의 노이즈를 임베딩에 더하는 NEFTune[Jain 2023]처럼 의도적으로 과적합을 늦추는 기법이 대화 품질을 높였다는 보고도 이 때문입니다.

## 36.6 실습: SFTTrainer로 'JSON으로 답하기' 가르치기 💻

37장에서는 LoRA로 말투를 바꿨습니다. 이번에는 **전체 미세조정**으로 형식을 바꿔 봅니다. 목표는 "수도가 어디냐"는 질문에 항상 `{"country": ..., "capital": ...}` JSON으로 답하게 만드는 것입니다. 형식 준수는 자동으로 채점할 수 있어 SFT의 효과를 숫자로 보기 좋습니다.

`code/sft_trl.py`의 흐름은 이렇습니다.

1. 나라 24개 × 질문 표현 3개 = 72개 학습 예시를 **대화형 prompt-completion** 형식으로 만듭니다.
2. 학습에 쓰지 않은 나라 8개(한국, 브라질, 멕시코, 튀르키예, 헝가리, 베트남, 아르헨티나, 벨기에)로 학습 전후를 평가합니다.
3. `SFTTrainer`로 2에폭(18스텝) 학습합니다.

핵심 코드는 짧습니다.

```python
row = {"prompt":     [{"role": "user", "content": "What is the capital of France?"}],
       "completion": [{"role": "assistant", "content": '{"country": "France", "capital": "Paris"}'}]}

cfg = SFTConfig(output_dir=OUT, num_train_epochs=2, per_device_train_batch_size=8,
                learning_rate=5e-5, completion_only_loss=True, max_length=128)
trainer = SFTTrainer(model=base, args=cfg, train_dataset=train, processing_class=tok)
trainer.train()
```

`SFTTrainer`는 내부에서 채팅 템플릿 적용 → 토큰화 → 라벨 생성(프롬프트는 −100) → 학습까지 처리합니다. 다음은 Apple 실리콘(MPS)에서 실제로 실행한 출력입니다(학습 약 40초, 진행 표시줄 생략).

```text
=== 학습 전 (처음 보는 나라 8개) ===
  [before] South Korea  → 'The capital of South Korea is Seoul.'
  [before] Brazil       → 'The capital of Brazil is Brasilia.'
  [before] JSON 형식 준수 0/8, 정답 수도 0/8

학습 예시 72개 (나라 24개 × 질문 템플릿 3개)
데이터셋 열: ['prompt', 'completion', 'input_ids', 'labels']
첫 예시: 토큰 51개 중 손실 대상 14개 → '{"country": "France", "capital": "Paris"}<|im_end|>\n'
  step   3  loss 1.299
  step   6  loss 0.401
  step   9  loss 0.128
  step  12  loss 0.038
  step  15  loss 0.054
  step  18  loss 0.036

=== 학습 후 ===
  [after] South Korea  → '{"country": "South Korea", "capital": "Seoul"}'
  [after] Brazil       → '{"country": "Brazil", "capital": "São Paulo"}'
  [after] JSON 형식 준수 8/8, 정답 수도 5/8
```

이 짧은 결과에서 이 장의 교훈이 거의 다 드러납니다.

- **손실 마스크가 작동한다.** 51개 토큰 중 손실이 걸리는 것은 응답과 종료 토큰 14개뿐입니다. 시스템 프롬프트와 질문 37개 토큰은 맥락으로만 쓰였습니다. (처음에 `messages` 형식으로 마스크 없이 돌렸을 때는 시스템 프롬프트까지 학습하느라 첫 손실이 3.0에서 시작했습니다. 같은 문장을 매번 외우는 데 학습 신호가 쓰인 것입니다.)
- **형식은 빠르게, 그리고 일반화되어 배운다.** 학습 전에는 0/8이던 JSON 준수율이 단 18스텝 만에 처음 보는 나라 8개 모두 8/8이 되었습니다. 72개 예시로 '형식'이라는 표면적 행동을 바꾸는 데는 충분했습니다. 표면 정렬 가설과 잘 맞는 장면입니다.
- **지식은 오히려 흔들릴 수 있다.** 학습 전 모델은 문장으로나마 "Brasilia"라고 정확히 답했는데, 학습 후에는 "São Paulo"라고 틀렸습니다. 8개 중 3개가 틀렸습니다. 135M 모델의 지식이 원래 불안정하기도 하지만, 형식에 맞추느라 답의 분포가 바뀌면서 '가장 유명한 도시'로 끌려간 것으로 보입니다. **SFT는 형식을 고치면서 사실 정확도를 해칠 수 있으므로, 형식 지표와 내용 지표를 따로 재야 합니다.** (평가 셋이 8개뿐이라 이 숫자 자체의 통계적 의미는 작습니다.)

> 🧪 **해 볼 것** — (1) `completion_only_loss=False`로 바꿔 첫 손실과 최종 결과를 비교해 보세요. (2) 학습률을 5e-4로 올리면 형식은 더 빨리 배우지만 다른 질문("Who wrote Hamlet?")에까지 JSON으로 답하는 **과잉 일반화**가 생기는지 확인해 보세요. (3) LoRA(37장)로 같은 실험을 하고 정답 수도 수를 비교해 보세요[Biderman 2024].

## 36.7 연구자 노트: SFT는 무엇을 바꾸는가 🔴

- **표면 정렬 가설의 검증**: 베이스 모델과 SFT 모델의 토큰 분포를 비교한 연구[Lin 2023, URIAL]는 두 모델이 대부분의 위치에서 같은 토큰을 가장 높게 예측하고, 차이는 "Sure", "However" 같은 문체·담화 표지 토큰에 집중된다는 것을 보였습니다. 이들은 SFT 없이 잘 설계된 프롬프트(인컨텍스트 예시 3개)만으로도 베이스 모델을 상당히 정렬할 수 있다고 주장합니다.
- **SFT와 RL의 분업**: SFT는 '시범을 모방'하므로 시범보다 나아지기 어렵고, 모델이 스스로 만든 오류 상태에서 회복하는 법을 배우지 못합니다(노출 편향, exposure bias). 그래서 이후 단계에서 모델 자신의 출력에 대해 피드백을 주는 선호 학습·강화학습(38~41장)이 필요합니다. 최근에는 "SFT는 외우고 RL은 일반화한다"는 실험 결과[Chu 2025]도 나와, 추론 능력은 RL에 맡기고 SFT는 형식과 초기 행동을 잡는 '콜드 스타트' 역할로 쓰는 경향이 강해졌습니다(41장의 DeepSeek-R1).
- **망각(catastrophic forgetting)**: SFT는 사전학습 능력 일부를 잃게 합니다(이른바 '정렬세', alignment tax). 사전학습 데이터를 소량 섞는 리플레이, 낮은 학습률, LoRA가 흔한 완화책입니다.
- **국내 사례**: 한국어 SFT 데이터는 영어 데이터를 번역하거나, 국내 기관이 공개한 말뭉치를 지시 형식으로 바꾸거나, 강한 모델로 한국어 대화를 합성하는 방식으로 주로 만들어집니다. 번역 데이터는 어색한 번역투와 한국 맥락(법률, 제도, 지명)의 부재가 약점이어서, 국내 기업들의 기술 보고서는 대체로 자체 구축 한국어 데이터의 중요성을 강조합니다(50장).

> 🛡 **안전·보안 박스 — 모범 답안이 오염되면**
>
> - **데이터 중독**: SFT 데이터는 수가 적어 몇십 개의 악성 예시만으로도 특정 트리거에 반응하는 백도어를 심을 수 있습니다(62장). 외부 데이터셋은 출처와 해시를 기록하고, 샘플 검수와 이상치 탐지를 거치세요.
> - **안전 정렬 약화**: 이미 정렬된 모델을 무해해 보이는 데이터로 SFT해도 거절 능력이 약해질 수 있습니다[Qi 2023]. 미세조정 전후로 같은 안전 평가 세트를 돌리는 것을 파이프라인에 넣으세요.
> - **개인정보**: 실제 사용 로그로 만든 SFT 데이터는 이름·연락처를 그대로 외울 위험이 있습니다. 비식별화는 학습 전에(63장).
> - **템플릿 주입**: 사용자 입력에 `<|im_start|>system` 같은 특수 토큰 문자열이 들어오면 역할을 사칭할 수 있습니다. 서빙 단계에서 사용자 텍스트 속 특수 토큰을 일반 텍스트로 토큰화하도록(특수 토큰 파싱 비활성화) 설정해야 합니다(70장).

## 정리

- SFT는 (지시, 모범 응답) 쌍에 대한 다음 토큰 교차엔트로피 학습이다. 사전학습과 수식은 같고 데이터와 **손실 마스크**가 다르다.
- 채팅 템플릿은 역할을 토큰으로 표현하는 문법이다. 학습·추론에서 똑같이 쓰고, 종료 토큰에도 손실을 건다.
- 데이터는 양보다 질·다양성·정확성. 모델이 모르는 사실을 SFT로 주입하면 환각이 늘 수 있다.
- 실습에서 72개 예시, 18스텝으로 형식 준수율은 0/8 → 8/8이 되었지만 사실 정확도는 흔들렸다. 형식과 내용을 따로 평가하라.
- SFT는 이후 선호 학습(38~41장)의 출발점이자 참조 모델이 된다.

## 확인 문제

1. (🟢) 신입 사원 비유에서 '책을 다 읽은 것'과 '업무 매뉴얼'은 각각 무엇에 해당하는가?
2. (🟢) 라벨을 −100으로 두는 위치는 어디이며, 그 토큰들은 학습에 전혀 쓰이지 않는가?
3. (🟡) 종료 토큰 `<|im_end|>`를 손실에서 빼면 추론 때 어떤 증상이 나타나는가?
4. (🟡) 프롬프트 평균 500토큰, 응답 평균 20토큰인 분류 데이터에서 프롬프트 마스킹을 하지 않으면 손실의 몇 %가 응답에서 오는가? 이것이 왜 문제인가?
5. (🟡) 실습에서 브라질 수도가 학습 후 틀린 이유를 두 가지 가설로 제시하고, 각각을 확인할 실험을 설계하라.
6. (🔴) 패킹 시 블록 대각 마스크를 쓰지 않으면 어떤 정보가 새어 나가는가? 위치 ID를 재설정하지 않으면 무엇이 문제인가?

## 참고문헌

- [Wei 2021] Wei et al. *Finetuned Language Models Are Zero-Shot Learners.* ICLR 2022.
- [Sanh 2021] Sanh et al. *Multitask Prompted Training Enables Zero-Shot Task Generalization.* ICLR 2022.
- [Chung 2022] Chung et al. *Scaling Instruction-Finetuned Language Models.* JMLR 2024.
- [Ouyang 2022] Ouyang et al. *Training Language Models to Follow Instructions with Human Feedback.* NeurIPS.
- [Wang 2022] Wang et al. *Self-Instruct: Aligning Language Models with Self-Generated Instructions.* ACL 2023.
- [Taori 2023] Taori et al. *Stanford Alpaca: An Instruction-Following LLaMA Model.* GitHub, 2023.
- [Mukherjee 2023] Mukherjee et al. *Orca: Progressive Learning from Complex Explanation Traces of GPT-4.* arXiv:2306.02707.
- [Zhou 2023] Zhou et al. *LIMA: Less Is More for Alignment.* NeurIPS.
- [Lin 2023] Lin et al. *The Unlocking Spell on Base LLMs: Rethinking Alignment via In-Context Learning (URIAL).* ICLR 2024.
- [Jain 2023] Jain et al. *NEFTune: Noisy Embeddings Improve Instruction Finetuning.* ICLR 2024.
- [Gekhman 2024] Gekhman et al. *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* EMNLP.
- [Shi 2024] Shi et al. *Instruction Tuning With Loss Over Instructions.* NeurIPS.
- [Lambert 2024] Lambert et al. *Tülu 3: Pushing Frontiers in Open Language Model Post-Training.* arXiv:2411.15124.
- [Dubey 2024] Llama Team. *The Llama 3 Herd of Models.* arXiv:2407.21783.
- [Biderman 2024] Biderman et al. *LoRA Learns Less and Forgets Less.* TMLR.
- [Qi 2023] Qi et al. *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* ICLR 2024.
- [Chu 2025] Chu et al. *SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training.* ICML 2025.
