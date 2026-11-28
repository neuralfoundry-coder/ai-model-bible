# 52장. 오픈소스 생태계 {#ch52}

> **한 줄 요약** — 모델 가중치·데이터·도구가 공유되는 거대한 공용 작업장. Hugging Face 허브를 중심으로 한 유통 구조, "오픈"의 법적 의미를 정하는 라이선스, 그리고 모델의 신분증인 모델 카드를 이해하고, 오픈 모델을 안전하게 받아 쓰는 법을 익힌다.
>
> 난이도: 🟢 52.1 · 🟡 52.2–52.7 · 🔴 52.8

이 장의 라이선스 해설은 일반적 설명이며 법률 자문이 아니다. 실제 상업 이용 전에는 해당 모델의 라이선스 원문과 사내 법무 검토를 거쳐야 한다. 실습 출력은 2026년 11월 실제 실행 결과다.

## 52.1 동네 공구 도서관 🟢

어떤 동네에 공구 도서관이 있습니다. 전동 드릴, 사다리, 재봉틀을 빌려 쓰고, 내가 만든 지그(jig)나 개조한 공구를 기증할 수도 있습니다. 각 공구에는 **사용 설명서**(무엇에 쓰는지, 무엇에 쓰면 안 되는지)와 **대여 규칙**(상업적 사용 가능 여부, 출처 표시 의무)이 붙어 있습니다. 가끔 누군가 고장 난 공구나, 심지어 일부러 위험하게 개조한 공구를 반납하기도 하니, 빌릴 때 점검은 필수입니다.

AI 오픈소스 생태계가 이 공구 도서관입니다. **허브**(Hugging Face 등)는 도서관 건물, **모델 카드**는 사용 설명서, **라이선스**는 대여 규칙, 그리고 **safetensors 검사·출처 확인**은 대여 전 점검입니다. 44~51장에서 본 수많은 모델이 이 도서관을 통해 전 세계로 퍼졌습니다.

![그림 52-1. 오픈소스 AI 생태계 계보도. 도구·허브, 데이터셋, 공개 모델, 라이선스·표준의 흐름.](figures/01-lineage.svg)

## 52.2 Hugging Face: 허브와 라이브러리 🟡

Hugging Face는 2016년 뉴욕에서 10대용 챗봇 앱 회사로 출발했지만, 2018년 BERT를 PyTorch로 옮긴 라이브러리(pytorch-pretrained-bert)가 인기를 끌면서 오픈 AI 인프라 회사로 변신했습니다.

| 구성 요소 | 공개 | 역할 |
|---|---|---|
| `transformers` | 2018–2019 | 수백 종 모델 구조를 통일된 API(`AutoModel`)로 제공[Wolf 2020] |
| Model Hub | 2019– | git 기반 모델 저장소, 모델 카드·라이선스 메타데이터 |
| `datasets` | 2020 | 데이터셋 허브와 스트리밍 로더[Lhoest 2021] |
| `tokenizers` | 2020 | Rust 기반 고속 토크나이저 |
| `accelerate`, `peft`, `trl` | 2021–2023 | 분산 학습, LoRA류 효율 미세조정, SFT·DPO·GRPO 학습기 |
| `safetensors` | 2022 | pickle 없는 안전한 텐서 직렬화 형식 |
| Spaces | 2021– | 데모 앱 호스팅(Gradio·Streamlit) |
| Open LLM Leaderboard | 2023–2025 | 오픈 모델 공개 평가(벤치마크 포화·오염 문제로 2025년 운영 종료) |
| BigScience, BigCode | 2021–2023 | BLOOM(49장), StarCoder 등 공동 연구 프로젝트 |
| SmolLM, FineWeb | 2024– | 소형 오픈 모델과 공개 사전학습 데이터 |

허브의 핵심 설계는 **모든 것이 git 저장소**라는 점입니다. 모델 가중치, 설정, 토크나이저, 모델 카드(README.md)가 한 저장소에 있고, 커밋 해시로 정확한 버전을 고정할 수 있습니다. 재현성을 위해서는 `from_pretrained(repo, revision="<커밋 해시>")`처럼 버전을 고정하는 습관이 중요합니다.

허브 외에도 ModelScope(알리바바, 중국 생태계의 주 허브), Kaggle Models, Ollama 라이브러리, GitHub 릴리스 등이 함께 쓰입니다.

## 52.3 오픈 생태계를 받치는 도구들 🟡

| 영역 | 대표 도구 | 이 책의 장 |
|---|---|---|
| 학습 프레임워크 | PyTorch, JAX | 1부 |
| 대규모 학습 | Megatron-LM, DeepSpeed(ZeRO), PyTorch FSDP, torchtitan | 26장 |
| 미세조정 | PEFT, TRL, Axolotl, Unsloth, LLaMA-Factory | 36~41장 |
| 추론·서빙 | vLLM, SGLang, TGI, TensorRT-LLM | 42장 |
| 로컬 실행 | llama.cpp(GGUF), Ollama, MLX(애플 실리콘), LM Studio | 42장 |
| 평가 | lm-evaluation-harness, lighteval, OLMES, HELM | 32장 |
| 데이터 처리 | datatrove, Dolma toolkit, NeMo Curator | 31장 |

특히 **llama.cpp**(2023.3)와 그 파일 형식 **GGUF**는 오픈 모델을 노트북·스마트폰에서 돌리는 문화를 만들었습니다. 4비트 이하 양자화(Q4_K_M 등)로 7B 모델을 수 GB 메모리에서 실행합니다(28장).

## 52.4 공개 데이터셋의 계보 🟡

오픈 모델의 성능은 결국 오픈 데이터에 달려 있습니다.

| 데이터셋 | 공개 | 규모 | 특징 |
|---|---|---|---|
| C4 | 2019 | 약 750GB | T5용 정제 Common Crawl(45장) |
| The Pile | 2020 | 825GB | 22개 출처 혼합, EleutherAI[Gao 2020] |
| ROOTS | 2022 | 1.6TB | BLOOM용 46개 언어 |
| RefinedWeb | 2023 | 공개분 6,000억 토큰 | 웹만으로도 충분함을 보임(49장) |
| RedPajama | 2023 | v2 30조 토큰(원천) | LLaMA 데이터 재현 |
| Dolma | 2024 | 3조 토큰 | OLMo용, 완전 공개 도구 포함[Soldaini 2024] |
| FineWeb / FineWeb-Edu | 2024 | 15조 토큰 / 교육성 필터 1.3조 | 공개 웹 데이터의 사실상 표준[Penedo 2024] |
| Common Pile | 2025 | 약 8TB | 공개 라이선스·퍼블릭 도메인 텍스트만 모음 |

**FineWeb-Edu**는 Llama 3 70B로 "교육적 가치" 점수를 매긴 주석 데이터로 소형 분류기를 학습해 웹 문서를 걸러 낸 방법으로, "LLM으로 데이터 품질을 판정한다"는 오늘날 데이터 파이프라인의 표준을 보여 줬습니다(31장). 한국어의 경우 AI 허브(한국지능정보사회진흥원), 국립국어원 모두의 말뭉치 등 공공 데이터가 중요한 기반입니다(50장).

## 52.5 라이선스: "오픈"의 법적 의미 🟡

### 소프트웨어 라이선스와 모델 라이선스의 차이

전통적 오픈소스 정의(OSI)는 **소스 코드**를 대상으로 합니다. 그런데 모델은 코드(구조), 가중치(학습 결과), 데이터(원재료)로 나뉘고, 대부분의 "오픈 모델"은 가중치만 공개합니다. 2024년 10월 OSI는 **오픈소스 AI 정의(OSAID) 1.0**을 발표해, 오픈소스 AI라면 (1) 모델을 재현할 수 있을 만큼 상세한 **데이터 정보**, (2) 학습·실행 **코드**, (3) **가중치**를 OSI 승인 조건으로 제공해야 한다고 정했습니다. 이 기준에 따르면 Llama는 물론 많은 Apache 2.0 오픈웨이트 모델도 "오픈소스 AI"가 아니라 **오픈웨이트**입니다.

### 주요 라이선스 유형

| 유형 | 예 | 상업 이용 | 주의점 |
|---|---|---|---|
| 허용형(permissive) | Apache 2.0(Qwen3, Mistral 대부분, Gemma 4, gpt-oss, K-EXAONE 2.0), MIT(DeepSeek, GLM-5, 믿:음 2.0) | 가능 | Apache 2.0은 특허 조항·고지 의무 포함 |
| 커스텀 커뮤니티 | Llama Community License | 조건부 | 월 활성 사용자 7억 명 초과 시 별도 허가, 허용 사용 정책(AUP), 파생 모델 이름에 "Llama" 표기 등 |
| 커스텀 상용 | Gemma Terms(1~3), Kanana Open License, HyperCLOVA X SEED 라이선스 등 | 조건부 | 금지 용도 목록, 재배포 시 조건 승계 |
| 책임 있는 AI 라이선스 | OpenRAIL-M(BLOOM, Stable Diffusion) | 가능 | 사용 제한 조항이 파생물에 승계 |
| 비상업 | CC-BY-NC(Cohere Command), EXAONE 3.x~4.0 연구 라이선스 | 불가 | 사내 PoC도 "상업 목적"인지 검토 필요 |

### 실무 점검 질문

1. 가중치 라이선스와 **코드** 라이선스가 다른가? (예: 코드 Apache, 가중치 커스텀)
2. 미세조정한 **파생 모델**에도 같은 조건이 승계되는가?
3. 모델 **출력**으로 다른 모델을 학습하는 것이 허용되는가? (일부 라이선스·이용약관은 경쟁 모델 학습 목적의 출력 사용을 제한)
4. 사용자 수, 지역, 용도 제한이 있는가?
5. 학습 데이터의 라이선스 문제(저작권 소송 등)가 모델 이용자에게 전가될 위험은?

국내 사례로, LG EXAONE은 3.x~4.0까지 비상업 라이선스였다가 K-EXAONE 2.0(2026.7)에서 Apache 2.0으로 전환했습니다. 구글 Gemma도 4세대에서 Apache 2.0을 채택했습니다. 2025~2026년 중국 오픈 모델이 관대한 라이선스로 확산되면서, 경쟁상 라이선스를 완화하는 흐름이 뚜렷합니다(48장).

## 52.6 모델 카드와 데이터 문서화 🟡

**모델 카드**[Mitchell 2019]는 모델의 신분증입니다. 원 논문이 제안한 항목은 모델 정보, 의도된 용도, 영향 요인, 평가 지표, 평가·학습 데이터, 정량 분석(하위 집단별 성능), 윤리적 고려, 주의 사항입니다. 데이터 쪽에는 **데이터시트**[Gebru 2021]가 대응합니다.

허브의 모델 카드는 **YAML 메타데이터 + 마크다운 본문**입니다.

```yaml
---
license: apache-2.0
language: [ko, en]
base_model: org/base-model-7b      # 파생 관계 추적
datasets: [org/my-sft-data]
pipeline_tag: text-generation
tags: [korean, instruct]
---
# 모델 이름
## 모델 요약 / 의도된 용도 / 사용 금지 용도
## 학습 데이터와 절차 / 평가 결과(버전·프롬프트 명시)
## 한계·편향·위험 / 라이선스 / 인용
```

`base_model` 메타데이터는 허브가 **모델 계보 트리**(어떤 모델이 어떤 모델에서 파생되었는가)를 자동으로 그리는 데 쓰입니다. 50장의 "독자성" 논쟁처럼 출처가 중요해진 시대에 이 필드는 단순한 장식이 아닙니다.

규제 측면에서 EU AI Act는 범용 AI(GPAI) 모델 제공자에게 2025년 8월부터 기술 문서, 학습 데이터 요약 공개, 저작권 정책 등을 요구합니다. 오픈소스 GPAI는 일부 의무가 면제되지만 "시스템적 위험"이 있는 모델은 면제되지 않습니다. 한국 인공지능기본법(2026.1 시행)도 생성형 AI 표시 등 투명성 의무를 둡니다(66장).

![그림 52-2. 오픈 모델의 공개·사용 파이프라인. 공개자는 문서화·라이선스·안전 형식을, 사용자는 점검·버전 고정·재평가를 책임진다.](figures/02-pipeline.svg)

## 52.7 실습: 받기 전에 점검하기 🟡

`code/inspect_open_model.py`는 네 단계를 수행합니다. (1) 허브 메타데이터로 라이선스·게이트·파일 형식 확인, (2) 모델 카드 구조 확인, (3) **safetensors 헤더만 읽어** 텐서 목록과 파라미터 수 검사, (4) 135M 소형 모델로 생성.

safetensors 파일은 처음 8바이트가 헤더 길이, 이어서 JSON 헤더(텐서 이름 → dtype·모양·오프셋), 그 뒤가 원시 텐서 바이트입니다. 실행 가능한 코드가 들어갈 자리가 없으므로 pickle과 달리 **불러오는 행위만으로 코드가 실행되지 않습니다**(72장).

```python
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]   # 헤더 길이
    header = json.loads(f.read(n))          # 이름 → {dtype, shape, data_offsets}
```

실제 실행 결과(MPS, 2026년 11월):

```text
=== 1) Hub 메타데이터 점검 ===
- HuggingFaceTB/SmolLM2-135M-Instruct
    license=apache-2.0  gated=False  safetensors=1  pickle계열=1
- Qwen/Qwen3-0.6B
    license=apache-2.0  gated=False  safetensors=1  pickle계열=0
- allenai/OLMo-2-0425-1B
    license=apache-2.0  gated=False  safetensors=2  pickle계열=0
- meta-llama/Llama-3.2-1B
    license=llama3.2  gated=manual  safetensors=1  pickle계열=1

=== 2) 모델 카드 구조: HuggingFaceTB/SmolLM2-135M-Instruct ===
메타데이터 키: ['base_model', 'language', 'library_name', 'license', 'pipeline_tag', 'tags']

=== 3) safetensors 헤더 검사 (가중치 미적재) ===
텐서 272개, 총 파라미터 134,515,008, dtype 분포 {'BF16': 272}, 메타데이터 {'format': 'pt'}
  예: model.embed_tokens.weight BF16 [49152, 576]

=== 4) 소형 모델 생성 ===
[mps, 3.3s] A model card is a type of card that is designed to be played on a computer
or console, allowing players to create and play games with a variety of cards.
```

읽을거리가 많은 결과입니다.

- **같은 저장소에 pickle 파일도 있다** — SmolLM2와 Llama 3.2 저장소에는 safetensors와 함께 pickle 계열 파일(예: 이전 형식의 `.bin`/`.pth`)이 남아 있습니다. `use_safetensors=True`로 형식을 강제하면 실수로 pickle을 불러오는 일을 막을 수 있습니다.
- **게이트 모델** — Llama 3.2는 `gated=manual`로, 라이선스 동의와 승인 후에만 내려받을 수 있습니다. 메타데이터 조회는 가능하지만 가중치는 받을 수 없습니다.
- **헤더만으로 파라미터 수 확인** — 1.3억 개(이름의 "135M")가 전부 BF16임을 가중치를 메모리에 올리지 않고 확인했습니다. 모델 카드의 주장과 실제 파일이 일치하는지 점검하는 가장 싼 방법입니다.
- **소형 모델의 환각** — 135M 모델은 "모델 카드"를 게임 카드로 설명했습니다. 문법은 완벽하지만 내용은 틀렸습니다. 작은 오픈 모델은 특정 과제에 미세조정해 쓰는 부품이지, 범용 지식원으로 쓰면 안 된다는 점을 보여 줍니다(37장).

## 52.8 연구자 노트: 오픈 생태계의 구조적 문제 🔴

1. **평가의 붕괴와 재건** — 공개 리더보드는 상위권 모델이 벤치마크에 과적합되면서 신뢰를 잃었습니다(Open LLM Leaderboard 종료, Llama 4의 LMArena 논란, 50장의 벤치맥싱 논쟁). 대안은 비공개 평가셋, 동적으로 갱신되는 벤치마크(LiveBench 등), 사용자 선호 기반 평가의 통계적 보정입니다(32·60장).
2. **데이터 투명성의 후퇴** — 저작권 소송이 늘면서 많은 기업이 학습 데이터 정보를 줄였습니다. 반대로 Common Pile, Apertus처럼 "공개 라이선스 데이터만으로" 학습하려는 시도도 늘고 있습니다. 성능 차이를 얼마나 좁힐 수 있는지가 연구 질문입니다.
3. **파생 모델의 폭발과 출처 추적** — 허브에는 병합(merge)·양자화·미세조정 파생 모델이 셀 수 없이 많습니다. `base_model` 메타데이터는 자율 신고이므로, 가중치 유사도 기반 **모델 지문**(fingerprinting) 연구가 출처 검증의 대안으로 연구되고 있습니다.
4. **오픈웨이트의 위험 평가** — 오픈웨이트는 회수할 수 없으므로, 공개 전 "악의적 미세조정 후 최악의 역량"을 평가하는 방법론(44장 gpt-oss 사례)이 표준으로 자리 잡는 중입니다.

> 🛡 **안전·보안 박스 — 오픈 모델 공급망 체크리스트**
>
> - **형식**: safetensors·GGUF만 받고, pickle(`.bin`, `.pt`, `.pkl`)은 신뢰할 수 있는 출처라도 피합니다. `torch.load`는 `weights_only=True`로(72장).
> - **원격 코드**: `trust_remote_code=True`가 필요한 저장소는 모델링 코드를 직접 읽고, 커밋 해시를 고정한 뒤 실행합니다.
> - **출처**: 공식 조직 계정인지, 이름을 흉내 낸 저장소(타이포스쿼팅)는 아닌지 확인합니다.
> - **백도어**: 공개 어댑터·병합 모델에는 특정 트리거에 반응하는 백도어가 숨어 있을 수 있습니다. 자체 평가셋과 안전 평가를 다시 돌립니다(62장).
> - **라이선스 승계**: 파생 모델을 공개할 때 원 모델의 라이선스 조건(AUP, 표기 의무)을 모델 카드에 명시합니다.

## 정리

- Hugging Face는 `transformers`·Hub·`datasets`·`safetensors`·`peft`·`trl`로 오픈 생태계의 표준 인프라가 되었다. 허브의 모든 것은 git 저장소이며 커밋 해시로 버전을 고정한다.
- 오픈 데이터셋은 C4 → The Pile → RefinedWeb → Dolma → FineWeb → Common Pile로 발전했다.
- OSI의 오픈소스 AI 정의(2024.10)에 따르면 대부분의 "오픈 모델"은 오픈소스가 아니라 오픈웨이트다.
- 라이선스는 허용형(Apache·MIT), 커스텀 커뮤니티(Llama), 책임 있는 AI(OpenRAIL), 비상업(CC-BY-NC)으로 나뉘며, 2025~2026년에는 허용형으로의 전환이 뚜렷하다.
- 모델 카드(YAML 메타데이터 + 본문)는 용도·한계·평가·계보를 기록하는 신분증이며, `base_model`로 계보가 추적된다.
- 오픈 모델을 쓸 때는 형식(safetensors), 원격 코드, 출처, 백도어, 라이선스 승계를 점검한다.

## 확인 문제

1. (🟢) 공구 도서관 비유에서 "모델 카드", "라이선스", "safetensors 검사"는 각각 무엇에 해당하는가?
2. (🟡) "오픈웨이트"와 OSI 기준 "오픈소스 AI"의 차이를 세 가지 구성 요소로 설명하라.
3. (🟡) Llama Community License의 조건 중 스타트업에 실질적으로 영향을 줄 수 있는 것은 무엇인가?
4. (🟡) 실습의 safetensors 헤더 검사로 확인할 수 있는 것과 확인할 수 없는 것을 구분하라.
5. (🔴) 가중치 유사도 기반 모델 지문 기법을 설계한다면 미세조정·병합·양자화에 견고하게 만들기 위해 무엇을 고려해야 하는가?

## 참고문헌

- [Wolf 2020] Wolf et al. *Transformers: State-of-the-Art Natural Language Processing.* EMNLP 2020 Demos.
- [Lhoest 2021] Lhoest et al. *Datasets: A Community Library for Natural Language Processing.* EMNLP 2021 Demos.
- [Mitchell 2019] Mitchell et al. *Model Cards for Model Reporting.* FAT* 2019.
- [Gebru 2021] Gebru et al. *Datasheets for Datasets.* Communications of the ACM 64(12).
- [Gao 2020] Gao et al. *The Pile: An 800GB Dataset of Diverse Text for Language Modeling.* arXiv:2101.00027.
- [Soldaini 2024] Soldaini et al. *Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research.* ACL 2024.
- [Penedo 2024] Penedo et al. *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.* NeurIPS 2024 Datasets & Benchmarks.
- [Kandpal 2025] Kandpal et al. *The Common Pile v0.1: An 8TB Dataset of Public Domain and Openly Licensed Text.* arXiv:2506.05209.
- [Le Scao 2022] BigScience Workshop. *BLOOM: A 176B-Parameter Open-Access Multilingual Language Model.* arXiv:2211.05100.
- [Allal 2025] Allal et al. *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model.* arXiv:2502.02737.
- Open Source Initiative. *The Open Source AI Definition 1.0* (2024.10).
- Hugging Face. *safetensors* 형식 문서; *Model Cards* 문서.
- European Union. *Regulation (EU) 2024/1689 (AI Act)*, 범용 AI 모델 의무(2025.8.2 적용).
