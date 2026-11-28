# 45장. Google·DeepMind {#ch45}

> **한 줄 요약** — 트랜스포머·BERT·T5·스케일링 최적점(Chinchilla)·MoE 같은 현대 AI의 부품 대부분을 발명하고, 2023년 두 연구 조직을 합쳐 자체 TPU 위에서 네이티브 멀티모달 Gemini와 오픈웨이트 Gemma, 그리고 AlphaFold 같은 과학 AI를 함께 키워 온 연구 제국.
>
> 난이도: 🟢 45.1 · 🟡 45.2–45.7 · 🔴 45.8

이 장의 수치는 Google Research·Google DeepMind의 논문, 기술보고서, 공식 블로그(blog.google, deepmind.google)에 근거한다. Gemini 계열의 파라미터 수와 학습 토큰 수는 Nano를 제외하면 공개되지 않았다.

## 45.1 부품 공장이자 완성차 회사 🟢

자동차 산업을 떠올려 봅시다. 엔진, 변속기, 브레이크를 발명해 특허까지 공개한 부품 회사가 있는데, 정작 완성차 시장에서는 후발주자가 먼저 히트작을 냅니다. 부품 회사는 뒤늦게 공장을 통합하고, 자기만의 엔진 생산 설비(TPU)를 앞세워 완성차 경쟁에 뛰어듭니다.

Google의 AI 역사가 대체로 이렇습니다. 2017년 트랜스포머 논문[Vaswani 2017]은 이 책의 거의 모든 장이 기대는 부품이고, BERT, T5, 혼합 전문가(MoE), 사고의 사슬 프롬프팅, 지시 미세조정(FLAN), Chinchilla 스케일링 법칙도 모두 Google 계열 연구실에서 나왔습니다. 그러나 대중적 챗봇은 OpenAI가 먼저 내놓았고, Google은 2023년 4월 Google Brain과 DeepMind를 **Google DeepMind**로 통합한 뒤 Gemini로 반격했습니다.

![그림 45-1. Google·DeepMind 모델 계보도. 위 두 레인은 언어 모델, 아래는 오픈웨이트와 과학·게임 AI.](figures/01-lineage.svg)

## 45.2 트랜스포머에서 T5까지: 부품의 시대 (2017–2020) 🟡

### Transformer (2017년 6월)

「Attention Is All You Need」[Vaswani 2017]는 기계 번역용으로 순환 신경망 없이 셀프 어텐션만 쌓은 인코더-디코더를 제안했습니다. 기본 모델 6+6층, $d_{model}=512$, 8개 헤드. WMT14 영-독 번역에서 당시 최고 BLEU를 더 적은 학습 비용으로 달성했습니다. 이 구조는 20~24장에서 자세히 다뤘습니다.

### BERT (2018년 10월)

「BERT: Pre-training of Deep Bidirectional Transformers」[Devlin 2019]는 인코더만 사용하고, 입력 토큰 15%를 가린 뒤 맞히는 **마스크 언어 모델(MLM)**과 다음 문장 예측(NSP)으로 사전학습했습니다. BERT-Base 110M, BERT-Large 340M 파라미터. 11개 NLP 과제에서 최고 성능을 갱신했고, 2019년 Google 검색에 적용되었습니다. 생성 대신 "이해"에 최적화된 인코더 계보는 오늘날 임베딩·검색 모델(RAG, 43장)로 이어집니다.

### T5 (2019년 10월)

「Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer」[Raffel 2020]는 **모든 과제를 "텍스트 입력 → 텍스트 출력"으로 통일**했습니다. 번역은 "translate English to German: …", 분류는 정답 레이블 단어를 생성하는 식입니다. 정제한 웹 코퍼스 **C4**(Colossal Clean Crawled Corpus, 약 750GB)를 공개했고, 최대 11B 모델까지 체계적인 소거 실험(ablation)을 수행했습니다. 이 논문의 실험 설계 방식(목적 함수, 데이터, 크기를 하나씩 바꿔 보는 것)은 이후 대형 모델 기술보고서의 모범이 되었습니다.

### 그 밖의 부품들

| 기법 | 문헌 | 의의 |
|---|---|---|
| 희소 게이트 MoE | [Shazeer 2017] | 조건부 연산으로 파라미터 확장 |
| Switch Transformer | [Fedus 2021] | top-1 라우팅, 1.6T 파라미터 |
| GLaM | [Du 2022] | 1.2T MoE, GPT-3 대비 학습 에너지 1/3 |
| FLAN(지시 미세조정) | [Wei 2022a] | 다양한 과제를 지시문으로 미세조정 → 제로샷 향상 |
| 사고의 사슬 프롬프팅 | [Wei 2022b] | 풀이 과정 예시로 추론 성능 향상 |
| Self-Consistency | [Wang 2023] | 여러 추론 경로 다수결 |
| ViT | [Dosovitskiy 2021] | 이미지 패치를 토큰으로 |

## 45.3 대형 모델 경쟁: LaMDA, Gopher, Chinchilla, PaLM (2021–2022) 🟡

이 시기는 Google Brain과 DeepMind가 **각자** 대형 언어 모델을 만든 시기입니다.

- **LaMDA**(Google, 2021 발표·2022 논문)[Thoppilan 2022] — 대화 특화 137B 디코더, 1.56조 단어의 공개 대화·웹 문서로 사전학습. 안전성·사실성(근거성) 지표를 별도로 정의하고 미세조정했습니다. 2023년 2월 공개된 챗봇 Bard의 첫 엔진입니다.
- **Gopher**(DeepMind, 2021.12)[Rae 2021] — 280B 파라미터, 3,000억 토큰, 152개 과제 평가. "크기를 키우면 지식 과제는 좋아지지만 논리·수학은 덜 좋아진다"는 분석을 남겼습니다.
- **Chinchilla**(DeepMind, 2022.3)[Hoffmann 2022] — 400개 이상 모델을 학습해 **연산 최적 비율이 파라미터 1개당 약 20토큰**임을 보였습니다. 같은 연산으로 70B 모델을 1.4조 토큰 학습한 Chinchilla가 280B Gopher를 이겼습니다. 이후 거의 모든 회사가 "모델은 덜 키우고 데이터를 더 넣는" 방향으로 전환했고, 현재는 추론 비용 때문에 Chinchilla 비율보다 **훨씬 많은 토큰**으로 작은 모델을 "과학습"하는 것이 표준입니다(25장).
- **PaLM**(Google, 2022.4)[Chowdhery 2022] — 540B 밀집 디코더, 7,800억 토큰, TPU v4 6,144개를 두 개의 Pod에 걸쳐 학습한 **Pathways** 시스템의 첫 대형 시연. SwiGLU, 병렬 어텐션+FFN 블록, 다중 쿼리 어텐션(MQA), RoPE를 함께 썼고 모델 FLOPs 활용률(MFU) 46.2%를 보고했습니다.
- **Flamingo**(DeepMind, 2022.4)[Alayrac 2022] — 얼린 언어 모델에 비전 인코더를 게이트 교차 어텐션으로 연결한 퓨샷 시각-언어 모델(55장).
- **PaLM 2**(2023.5)[Anil 2023] — 크기는 공개하지 않았으나 "PaLM보다 작지만 더 많은 연산으로 학습"했다고 밝혔고, 다국어 데이터 비중을 크게 늘렸습니다.

## 45.4 Gemini: 처음부터 멀티모달 (2023–2026) 🟡

### Gemini 1.0 (2023년 12월 6일)

「Gemini: A Family of Highly Capable Multimodal Models」[Gemini Team 2023]은 Ultra·Pro·Nano 세 크기를 발표했습니다. 핵심 주장은 **네이티브 멀티모달**입니다. 텍스트 모델에 비전 모듈을 나중에 붙인 것이 아니라, 처음부터 텍스트·이미지·오디오·비디오가 섞인 데이터로 함께 사전학습했다는 것입니다. 디코더 전용 트랜스포머, 32K 문맥, TPU v4·v5e에서 학습. 공개된 크기는 Nano-1 1.8B, Nano-2 3.25B(대형 모델에서 증류)뿐이며, Ultra와 Pro의 크기는 공개되지 않았습니다. Ultra는 MMLU에서 처음으로 인간 전문가 수준(90.0%, CoT@32 설정)을 넘었다고 보고했습니다.

### Gemini 1.5 (2024년 2월)

Gemini 1.5 보고서[Gemini Team 2024a]의 두 가지 키워드는 **희소 MoE**와 **긴 문맥**입니다. 1.5 Pro는 MoE 트랜스포머이며, 일반 제공 문맥 100만 토큰(이후 200만), 연구 환경에서 최대 1,000만 토큰까지 거의 완벽한 "건초더미 속 바늘" 검색을 보였습니다. 문맥 안에 문법책과 사전만 넣고 화자가 약 200명인 칼라망어(Kalamang) 번역을 배우는 실험은 "문맥 내 학습의 극한"을 보여 준 사례로 자주 인용됩니다.

### Gemini 2.0·2.5 (2024.12–2025)

- **Gemini 2.0 Flash**(2024.12) — 이미지·오디오 네이티브 출력과 도구 사용을 내세운 "에이전트 시대" 모델.
- **Gemini 2.5 Pro**(2025.3) — 응답 전에 사고하는 **사고 모델(thinking model)**. 기술보고서[Gemini Team 2025]는 2.5 계열이 희소 MoE이며 TPU v5p로 학습했다고 밝히고, "사고 예산(thinking budget)"으로 추론 길이를 조절하게 했습니다.
- **Deep Think** — 여러 가설을 병렬로 탐색하는 추론 모드. 2025년 7월 이 모드의 Gemini가 국제수학올림피아드(IMO)에서 자연어로 6문제 중 5문제를 풀어 **금메달 수준** 점수(35점)를 받았다고 DeepMind가 발표했습니다(IMO 측 채점 확인).

### Gemini 3 계열 (2025.11–2026)

| 모델 | 공개 | 공식 발표의 핵심 |
|---|---|---|
| Gemini 3 Pro | 2025.11.18 | 추론·멀티모달 이해·에이전트 코딩. 개발 환경 Antigravity 동시 공개 |
| Gemini 3 Flash | 2025.12 | 저지연 고효율 |
| Gemini 3.5 Flash | 2026.5(I/O 2026) | 에이전트·코딩 중심, Gemini 앱 기본 모델, 개인 에이전트 기능의 엔진 |
| Gemini 3.5 Pro | 2026 중반 파트너 테스트 | 2026년 7월 기준 정식 출시 전(이후 상태는 공식 블로그 확인 필요) |

모든 Gemini 3.x 모델의 파라미터 수, 학습 토큰, 전문가 수는 **공개되지 않았습니다**. 공식 발표는 사이버·CBRN 보호 장치를 강화하는 동시에 민감 질문을 일률 거절하지 않도록 보정했다고 설명합니다. 2026년 7월 보도에 따르면 DeepMind는 Gemini 4를 위한 사전학습에 착수했다고 밝혔습니다.

![그림 45-2. Gemini 계열의 학습 파이프라인(공개된 서술 수준). 네이티브 멀티모달 사전학습 → 지시·선호 학습 → 사고(추론) RL.](figures/02-pipeline.svg)

## 45.5 오픈웨이트 Gemma 🟡

Gemma는 "Gemini와 같은 연구·기술로 만든" 경량 오픈웨이트 계열입니다.

| 세대 | 공개 | 크기 | 학습 토큰(공개분) | 특징 |
|---|---|---|---|---|
| Gemma 1 | 2024.2 | 2B, 7B | 2B 3T(보고서 기준), 7B 6T | 256K 어휘(Gemini 토크나이저) |
| Gemma 2 | 2024.6 | 2B, 9B, 27B | 2B 2T, 9B 8T, 27B 13T | 국소·전역 어텐션 교대, 소형은 **지식 증류**로 학습, 로짓 소프트캡 |
| Gemma 3 | 2025.3 | 1B, 4B, 12B, 27B | 1B 2T, 4B 4T, 12B 12T, 27B 14T | 국소:전역 5:1, 128K 문맥, 4B 이상 이미지 입력 |
| Gemma 4 | 2026.4.2 | E2B, E4B, 26B MoE(활성 3.8B), 31B 밀집 | 공개 자료 확인 필요 | Apache 2.0로 라이선스 전환, 엣지 모델 오디오 입력, 최대 256K |

근거: [Gemma Team 2024a], [Gemma Team 2024b], [Gemma Team 2025], Google 블로그(2026.4.2).

Gemma 2의 **증류 학습**은 중요한 교훈입니다. 작은 모델을 다음 토큰 정답(원-핫)으로만 학습하는 대신, 큰 교사 모델의 확률 분포 전체를 맞히게 하면 같은 토큰 수로 더 많은 정보를 얻습니다. Gemma 1~3은 별도의 "Gemma 사용 약관"이었으나 Gemma 4는 Apache 2.0을 채택해 상업적 활용 제약이 크게 줄었습니다(52장). 파생 모델로 의료(MedGemma), 안전 분류기(ShieldGemma), 해석가능성 도구(Gemma Scope, 61장) 등이 공개되었습니다.

## 45.6 과학과 게임: Alpha 시리즈 🟡

DeepMind는 언어 모델 이전부터 강화학습과 과학 AI로 유명했습니다.

| 연도 | 시스템 | 핵심 |
|---|---|---|
| 2013/2015 | DQN | 아타리 게임을 픽셀에서 학습[Mnih 2015] |
| 2016 | AlphaGo | 이세돌 9단에게 4:1 승리[Silver 2016] |
| 2017 | AlphaGo Zero / AlphaZero | 사람 기보 없이 자기 대국만으로[Silver 2017] |
| 2019 | AlphaStar | 스타크래프트 II 그랜드마스터 |
| 2020 | AlphaFold 2 | CASP14에서 단백질 구조 예측 정확도 획기적 향상[Jumper 2021] |
| 2022 | AlphaCode, AlphaTensor | 경진 프로그래밍, 행렬 곱 알고리즘 발견 |
| 2023 | GNoME, GraphCast | 신소재 220만 개 예측, 기상 예측 |
| 2024 | AlphaFold 3 | 단백질-리간드·핵산 복합체까지, 확산 기반[Abramson 2024] |
| 2024 | AlphaProof·AlphaGeometry 2 | IMO 은메달 수준(28점) |
| 2024 | 노벨 화학상 | Demis Hassabis·John Jumper(AlphaFold), David Baker와 공동 |
| 2025 | AlphaEvolve | LLM + 진화 탐색으로 알고리즘 개선 |
| 2025 | Genie 3 | 실시간 상호작용 가능한 월드 모델(57장) |

AlphaGo가 한국에서 열린 대국이었다는 점은 국내 AI 투자 붐의 계기로도 자주 언급됩니다(50장).

## 45.7 Google 방식의 특징 🟡

1. **TPU 수직 통합** — Transformer부터 Gemini까지 자체 TPU(v2~v5p, Trillium, Ironwood)와 JAX·Pathways 스택으로 학습합니다. GPU 수급 경쟁에서 상대적으로 자유롭습니다.
2. **논문 공개의 감소** — PaLM까지는 아키텍처·데이터 구성을 상세 공개했지만 Gemini부터는 OpenAI처럼 크기·데이터를 비공개로 바꿨습니다. 대신 Gemma 보고서가 기술적 창 역할을 합니다.
3. **프론티어 안전 프레임워크(FSF)** — 2024년 5월 처음 발표된 위험 역량 임계치(CCL) 기반 평가 체계로, 모델 카드에 평가 결과를 싣습니다(60장).
4. **워터마킹** — 생성 텍스트·이미지에 SynthID 워터마크를 넣고 텍스트 워터마킹 방법을 공개했습니다[Dathathri 2024](65장).

## 45.8 연구자 노트: Chinchilla 이후의 계산 🔴

Chinchilla의 근사식은 $C \approx 6ND$ (학습 FLOPs)와 최적점 $D^* \approx 20N^*$입니다. 예를 들어 Gemma 3 27B를 14T 토큰으로 학습했다면 토큰/파라미터 비율은 약 519로, Chinchilla 최적의 약 26배입니다. 이것은 오류가 아니라 **추론 비용까지 포함한 최적화**입니다. 배포 후 수조 번 호출될 모델이라면, 학습 때 연산을 더 써서 작은 모델을 강하게 만드는 편이 총비용이 싸기 때문입니다[Sardana 2024].

$$C_{train} \approx 6 \times 27\times10^9 \times 14\times10^{12} \approx 2.3\times10^{24}\ \text{FLOPs}$$

이 값은 공개된 크기·토큰으로 계산한 근사이며, Google이 공식 발표한 학습 연산량은 아닙니다.

> 🛡 **안전·보안 박스 — 과학 AI의 이중 용도**
>
> - AlphaFold 3는 공개 초기에 서버 형태로만 제공됐고, 이후 학술용 가중치를 제한적으로 공개했습니다. 단백질·리간드 설계 능력은 신약 개발과 동시에 생물 위험의 우려를 낳기 때문입니다(58장).
> - Gemini 모델 카드는 FSF의 CBRN·사이버·유해 조작·기계학습 R&D 영역 평가 결과를 함께 공개합니다. 오픈웨이트 Gemma는 공개 전 같은 영역의 평가와 ShieldGemma 같은 안전 분류기를 함께 배포합니다.
> - SynthID 같은 워터마크는 생성물 탐지에 도움이 되지만, 의역·재생성으로 약화될 수 있어 "증거"가 아니라 "신호"로 다뤄야 합니다.

## 정리

- Transformer(2017), BERT(2018), T5(2019), MoE, FLAN, CoT, Chinchilla(2022) 등 현대 LLM 부품의 다수가 Google·DeepMind 연구에서 나왔다.
- PaLM(540B, 780B 토큰, TPU v4 6,144개)까지는 세부를 공개했고, Gemini부터는 크기·데이터를 비공개로 전환했다.
- Gemini 1.0은 네이티브 멀티모달, 1.5는 MoE와 100만 토큰 문맥, 2.5는 사고 모델, 3.x는 에이전트 코딩이 핵심이다.
- Gemma는 증류·국소/전역 어텐션 등 공개 기술의 창이며, Gemma 4(2026.4)는 Apache 2.0을 채택했다.
- AlphaGo·AlphaFold·AlphaProof로 이어지는 과학·게임 AI는 2024년 노벨 화학상으로 결실을 맺었다.

## 확인 문제

1. (🟢) 트랜스포머 논문은 원래 어떤 과제를 위해 제안되었나?
2. (🟡) BERT의 MLM과 GPT의 다음 토큰 예측은 각각 어떤 과제에 유리한가?
3. (🟡) Chinchilla 법칙에 따르면 $C=10^{23}$ FLOPs에서 최적 $N$, $D$는 대략 얼마인가? ($C=6ND$, $D=20N$)
4. (🟡) Gemma 2가 소형 모델에 지식 증류를 쓴 이유를 "토큰당 정보량" 관점에서 설명하라.
5. (🔴) 100만 토큰 문맥에서 "건초더미 속 바늘" 검색이 잘 된다는 것이 곧 긴 문서 추론을 잘한다는 뜻은 아닌 이유를 논하라.

## 참고문헌

- [Vaswani 2017] Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
- [Devlin 2019] Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
- [Raffel 2020] Raffel et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* JMLR 2020.
- [Shazeer 2017] Shazeer et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR 2017.
- [Fedus 2021] Fedus, Zoph, Shazeer. *Switch Transformers.* JMLR 2022.
- [Du 2022] Du et al. *GLaM: Efficient Scaling of Language Models with Mixture-of-Experts.* ICML 2022.
- [Wei 2022a] Wei et al. *Finetuned Language Models Are Zero-Shot Learners.* ICLR 2022.
- [Wei 2022b] Wei et al. *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* NeurIPS 2022.
- [Wang 2023] Wang et al. *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR 2023.
- [Dosovitskiy 2021] Dosovitskiy et al. *An Image is Worth 16x16 Words.* ICLR 2021.
- [Thoppilan 2022] Thoppilan et al. *LaMDA: Language Models for Dialog Applications.* arXiv:2201.08239.
- [Rae 2021] Rae et al. *Scaling Language Models: Methods, Analysis & Insights from Training Gopher.* arXiv:2112.11446.
- [Hoffmann 2022] Hoffmann et al. *Training Compute-Optimal Large Language Models.* NeurIPS 2022.
- [Chowdhery 2022] Chowdhery et al. *PaLM: Scaling Language Modeling with Pathways.* JMLR 2023.
- [Alayrac 2022] Alayrac et al. *Flamingo: a Visual Language Model for Few-Shot Learning.* NeurIPS 2022.
- [Anil 2023] Anil et al. *PaLM 2 Technical Report.* arXiv:2305.10403.
- [Gemini Team 2023] *Gemini: A Family of Highly Capable Multimodal Models.* arXiv:2312.11805.
- [Gemini Team 2024a] *Gemini 1.5: Unlocking Multimodal Understanding across Millions of Tokens of Context.* arXiv:2403.05530.
- [Gemini Team 2025] *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities.* arXiv:2507.06261.
- [Gemma Team 2024a] *Gemma: Open Models Based on Gemini Research and Technology.* arXiv:2403.08295.
- [Gemma Team 2024b] *Gemma 2: Improving Open Language Models at a Practical Size.* arXiv:2408.00118.
- [Gemma Team 2025] *Gemma 3 Technical Report.* arXiv:2503.19786.
- [Mnih 2015] Mnih et al. *Human-level control through deep reinforcement learning.* Nature 518.
- [Silver 2016] Silver et al. *Mastering the game of Go with deep neural networks and tree search.* Nature 529.
- [Silver 2017] Silver et al. *Mastering the game of Go without human knowledge.* Nature 550.
- [Jumper 2021] Jumper et al. *Highly accurate protein structure prediction with AlphaFold.* Nature 596.
- [Abramson 2024] Abramson et al. *Accurate structure prediction of biomolecular interactions with AlphaFold 3.* Nature 630.
- [Dathathri 2024] Dathathri et al. *Scalable watermarking for identifying large language model outputs.* Nature 634.
- [Sardana 2024] Sardana et al. *Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws.* ICML 2024.
- Google. *Gemini 3* (2025.11), *Gemini 3.5* (2026.5), *Gemma 4: Byte for byte, the most capable open models* (2026.4.2) 공식 블로그.
