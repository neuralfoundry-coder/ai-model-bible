# 51장. 국내외 핵심 논문 100선 해설 {#ch51}

> **한 줄 요약** — 2012년 AlexNet부터 2026년 국가대표 모델 보고서까지, 오늘의 AI 모델 학습을 만든 논문 100편을 연도별로 고르고, 각 논문이 무엇을 바꿨는지와 서로 어떻게 이어지는지를 해제한다.
>
> 난이도: 🟢 51.1 · 🟡 51.2–51.9 · 🔴 51.10

## 51.1 지도를 보고 산에 오르기 🟢

높은 산에 처음 오를 때는 지도부터 봅니다. 어느 길이 정상으로 이어지는지, 어디서 길이 갈라지고 합쳐지는지. AI 논문은 매년 수만 편이 쏟아지지만, 정상으로 가는 길을 만든 논문은 많지 않습니다. 이 장은 그 "등산 지도"입니다.

**선정 기준**은 다음과 같습니다.

1. **학습 방법에 대한 영향** — 이 책의 주제인 "모델을 어떻게 학습하는가"를 바꾼 논문을 우선했습니다. 응용·제품 논문은 기법적 기여가 있는 경우만 넣었습니다.
2. **후속 연구의 표준이 되었는가** — 인용 수만이 아니라, 오늘날 코드베이스에 그대로 남아 있는지(예: Adam, LayerNorm, RoPE)를 봤습니다.
3. **국내 연구의 기여** — 한국 기관 또는 한국인(한국계) 연구자가 주저자인 논문 중 국제적 영향력이 있거나 국내 모델 발전의 이정표인 논문 19편을 포함했습니다(표에서 ★).
4. **실재 확인** — 모든 논문은 발표처를 확인했습니다. 연도는 최초 공개(arXiv 등) 연도 기준입니다.

![그림 51-1. 핵심 논문 영향 관계도. 화살표는 "직접 기반이 되었다"는 개념적 계승 관계이며, 인용 수 그래프가 아니다.](figures/01-influence-network.svg)

## 51.2 2012–2015: 딥러닝의 기초 체력 🟡

| # | 연도 | 논문(제1저자) | 발표처 | 한 줄 해제 |
|---|---|---|---|---|
| 1 | 2012 | ImageNet Classification with Deep CNNs (Krizhevsky) | NeurIPS | GPU·ReLU·드롭아웃으로 ImageNet 오류율 급감, 딥러닝 시대 개막 |
| 2 | 2013 | Efficient Estimation of Word Representations (Mikolov) | ICLR WS | word2vec, 단어를 의미 벡터로(16장) |
| 3 | 2013 | Auto-Encoding Variational Bayes (Kingma) | ICLR 2014 | VAE, 재매개변수화 기법(18장) |
| 4 | 2013 | Playing Atari with Deep RL (Mnih) | NeurIPS WS | DQN, 픽셀에서 강화학습 |
| 5 | 2014 | Generative Adversarial Nets (Goodfellow) | NeurIPS | 생성자-판별자 적대 학습(18장) |
| 6 | 2014 | Sequence to Sequence Learning (Sutskever) | NeurIPS | 인코더-디코더 LSTM 번역 |
| 7 ★ | 2014 | Learning Phrase Representations using RNN Encoder-Decoder (Cho) | EMNLP | GRU와 인코더-디코더 구조 제안. 조경현(뉴욕대) |
| 8 ★ | 2014 | Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau, Cho, Bengio) | ICLR 2015 | **어텐션의 기원**(19장) |
| 9 | 2014 | Adam: A Method for Stochastic Optimization (Kingma) | ICLR 2015 | 오늘날 기본 옵티마이저(5장) |
| 10 | 2014 | Dropout (Srivastava) | JMLR | 과적합 방지의 표준(6장) |
| 11 ★ | 2014 | Convolutional Neural Networks for Sentence Classification (Kim) | EMNLP | 단순한 CNN으로 문장 분류, 한국계 김윤 |
| 12 | 2014 | GloVe (Pennington) | EMNLP | 전역 동시 출현 통계 기반 임베딩 |
| 13 | 2015 | Batch Normalization (Ioffe) | ICML | 깊은 망 학습 안정화(17장) |
| 14 | 2015 | Deep Residual Learning (He) | CVPR 2016 | 잔차 연결, 100층 이상 학습 가능(17장) |
| 15 | 2015 | Distilling the Knowledge in a Neural Network (Hinton) | NeurIPS WS | 지식 증류(Gemma·국내 모델 가족화의 기반) |
| 16 | 2015 | U-Net (Ronneberger) | MICCAI | 확산 모델의 기본 백본이 됨 |
| 17 | 2015 | Deep Unsupervised Learning using Nonequilibrium Thermodynamics (Sohl-Dickstein) | ICML | 확산 모델의 원형(54장) |

**해제.** 이 시기의 공통 주제는 "깊은 망을 **학습 가능하게** 만드는 법"입니다. ReLU·드롭아웃(1, 10), 적응형 옵티마이저(9), 정규화(13), 잔차 연결(14)이 그 해답이었고, 이 부품들은 2026년 최신 MoE 모델에도 그대로 들어 있습니다. 동시에 언어 쪽에서는 단어 임베딩(2, 12) → 인코더-디코더(6, 7) → 어텐션(8)으로 이어지는 길이 열립니다. 8번 논문의 어텐션은 원래 "긴 문장을 고정 길이 벡터 하나에 욱여넣는" 병목을 풀려는 아이디어였고, 3년 뒤 트랜스포머의 핵심이 됩니다. 이 길목의 두 논문(7, 8)에 한국인 연구자 조경현이 공저자로 참여했습니다.

## 51.3 2016–2018: 트랜스포머와 사전학습 🟡

| # | 연도 | 논문(제1저자) | 발표처 | 한 줄 해제 |
|---|---|---|---|---|
| 18 | 2016 | Layer Normalization (Ba) | arXiv | 트랜스포머의 정규화(17장) |
| 19 | 2016 | Mastering the Game of Go (Silver) | Nature | AlphaGo, 서울 대국으로 국내 AI 붐의 계기 |
| 20 | 2016 | Neural MT of Rare Words with Subword Units (Sennrich) | ACL | BPE 서브워드 토크나이징(19장) |
| 21 ★ | 2016 | Bidirectional Attention Flow for Machine Comprehension (Seo) | ICLR 2017 | BiDAF, 독해 QA의 표준 구조. 서민준 |
| 22 | 2016 | Gaussian Error Linear Units (Hendrycks) | arXiv | GELU 활성화 |
| 23 | 2017 | Attention Is All You Need (Vaswani) | NeurIPS | **트랜스포머**(20~24장) |
| 24 | 2017 | Outrageously Large Neural Networks: Sparsely-Gated MoE (Shazeer) | ICLR | 현대 MoE의 원형(27장) |
| 25 | 2017 | Proximal Policy Optimization (Schulman) | arXiv | RLHF의 기본 RL 알고리즘(39장) |
| 26 | 2017 | Deep RL from Human Preferences (Christiano) | NeurIPS | 인간 선호 기반 보상 학습, RLHF의 뿌리 |
| 27 | 2017 | Mixed Precision Training (Micikevicius) | ICLR 2018 | FP16 학습과 손실 스케일링(26장) |
| 28 ★ | 2017 | StarGAN (Choi) | CVPR 2018 | 단일 모델 다중 도메인 변환. 최윤제(고려대·클로바) |
| 29 | 2018 | Deep Contextualized Word Representations (Peters) | NAACL | ELMo, 문맥 임베딩 |
| 30 | 2018 | Improving Language Understanding by Generative Pre-Training (Radford) | OpenAI | GPT-1, 디코더 사전학습(44장) |
| 31 | 2018 | BERT (Devlin) | NAACL 2019 | 마스크 언어 모델, 사전학습-미세조정 표준(45장) |
| 32 | 2018 | SentencePiece (Kudo) | EMNLP Demo | 언어 독립 토크나이저, 한국어 등 비분절 언어에 필수 |

**해제.** 2017년 트랜스포머(23)는 이 책 전체의 분기점입니다. 순환 구조를 버리고 어텐션만 쌓아 **병렬 학습**이 가능해졌고, 이것이 스케일링의 문을 열었습니다. 같은 해 MoE(24), PPO(25), 인간 선호 학습(26), 혼합 정밀도(27)가 나왔는데, 놀랍게도 이 네 논문은 2025년 DeepSeek-V3·R1의 핵심 부품(MoE, RL, FP8로 확장된 저정밀 학습)으로 다시 모입니다. 2018년에는 GPT-1(30)과 BERT(31)가 "대규모 비지도 사전학습 + 과제별 미세조정"을 표준으로 만들었습니다.

## 51.4 2019–2020: 스케일의 발견 🟡

| # | 연도 | 논문(제1저자) | 발표처 | 한 줄 해제 |
|---|---|---|---|---|
| 33 | 2019 | Language Models are Unsupervised Multitask Learners (Radford) | OpenAI | GPT-2, 제로샷 |
| 34 | 2019 | Exploring the Limits of Transfer Learning (Raffel) | JMLR 2020 | T5, 텍스트-투-텍스트, C4 |
| 35 | 2019 | Megatron-LM (Shoeybi) | arXiv | 텐서 병렬(26장) |
| 36 ★ | 2019 | CutMix (Yun) | ICCV | 이미지 혼합 증강의 표준. 윤상두(네이버) |
| 37 ★ | 2019 | BioBERT (Lee) | Bioinformatics 2020 | 도메인 특화 사전학습의 선례. 이진혁(고려대) |
| 38 | 2019 | RoBERTa (Liu) | arXiv | 더 오래, 더 많은 데이터로 BERT 재학습 |
| 39 | 2020 | Scaling Laws for Neural Language Models (Kaplan) | arXiv | 손실의 거듭제곱 법칙(25장) |
| 40 | 2020 | Language Models are Few-Shot Learners (Brown) | NeurIPS | GPT-3, 문맥 내 학습 |
| 41 | 2020 | ZeRO (Rajbhandari) | SC | 옵티마이저 상태 분할(26장) |
| 42 | 2020 | Denoising Diffusion Probabilistic Models (Ho) | NeurIPS | DDPM(54장) |
| 43 | 2020 | Retrieval-Augmented Generation (Lewis) | NeurIPS | RAG(43장) |
| 44 | 2020 | An Image is Worth 16x16 Words (Dosovitskiy) | ICLR 2021 | ViT(53장) |
| 45 | 2020 | Learning to Summarize from Human Feedback (Stiennon) | NeurIPS | 언어 모델 RLHF의 첫 대규모 시연 |
| 46 | 2020 | GLU Variants Improve Transformer (Shazeer) | arXiv | SwiGLU, 오늘날 FFN 표준(23장) |

**해제.** 이 시기의 키워드는 **예측 가능한 스케일링**입니다. 스케일링 법칙(39)이 "크게 만들면 좋아진다"를 수식으로 보였고, GPT-3(40)가 그 결과로 문맥 내 학습이라는 새 능력을 보여 줬습니다. 그 거대한 모델을 실제로 학습시키는 시스템 논문(35, 41)이 함께 나왔다는 점이 중요합니다. 알고리즘과 시스템은 늘 짝을 이뤄 발전합니다. 국내에서는 네이버의 CutMix(36)가 비전 분야 표준 증강 기법이 되었고, BioBERT(37)는 "도메인 데이터로 계속 사전학습"하는 전략의 대표 사례가 되었습니다.

## 51.5 2021–2022: 정렬과 효율 🟡

| # | 연도 | 논문(제1저자) | 발표처 | 한 줄 해제 |
|---|---|---|---|---|
| 47 | 2021 | Learning Transferable Visual Models from NL Supervision (Radford) | ICML | CLIP(53장) |
| 48 | 2021 | LoRA (Hu) | ICLR 2022 | 저랭크 어댑터(37장) |
| 49 | 2021 | Switch Transformers (Fedus) | JMLR 2022 | top-1 MoE, 1.6T |
| 50 | 2021 | RoFormer: Rotary Position Embedding (Su) | Neurocomputing 2024 | RoPE(21장) |
| 51 | 2021 | Highly Accurate Protein Structure Prediction with AlphaFold (Jumper) | Nature | 과학 AI의 이정표(58장) |
| 52 | 2021 | Evaluating LLMs Trained on Code (Chen) | arXiv | Codex, HumanEval |
| 53 ★ | 2021 | What Changes Can Large-scale LMs Bring? HyperCLOVA (Kim) | EMNLP | 한국어 초거대 모델의 첫 논문(50장) |
| 54 ★ | 2021 | KLUE: Korean Language Understanding Evaluation (Park) | NeurIPS D&B | 한국어 이해 평가 표준 벤치마크 |
| 55 ★ | 2021 | ViLT: Vision-and-Language Transformer without Convolution (Kim) | ICML | 경량 시각-언어 모델. 김원재(카카오) |
| 56 | 2021 | Finetuned Language Models Are Zero-Shot Learners (Wei) | ICLR 2022 | FLAN, 지시 미세조정 |
| 57 | 2021 | High-Resolution Image Synthesis with Latent Diffusion (Rombach) | CVPR 2022 | Stable Diffusion의 기반 |
| 58 | 2022 | Training LMs to Follow Instructions with Human Feedback (Ouyang) | NeurIPS | InstructGPT, RLHF 3단계(39장) |
| 59 | 2022 | Training Compute-Optimal LLMs (Hoffmann) | NeurIPS | Chinchilla, 파라미터당 20토큰 |
| 60 | 2022 | Chain-of-Thought Prompting (Wei) | NeurIPS | 사고의 사슬 |
| 61 | 2022 | FlashAttention (Dao) | NeurIPS | IO 인식 어텐션(24장) |
| 62 | 2022 | Constitutional AI (Bai) | arXiv | RLAIF(46장) |
| 63 | 2022 | PaLM (Chowdhery) | JMLR 2023 | 540B, Pathways |
| 64 | 2022 | Flamingo (Alayrac) | NeurIPS | 퓨샷 시각-언어 모델(55장) |
| 65 | 2022 | Robust Speech Recognition via Large-Scale Weak Supervision (Radford) | ICML 2023 | Whisper(56장) |
| 66 ★ | 2022 | OCR-free Document Understanding Transformer (Kim) | ECCV | Donut. 김기욱(네이버) |

**해제.** 2021–2022년은 거대 모델을 **쓸모 있게** 만드는 방법이 확립된 시기입니다. 지시 미세조정(56) → RLHF(58) → AI 피드백(62)으로 정렬 기법이 진화했고, Chinchilla(59)가 "데이터를 더 넣어라"로 학습 예산 배분을 바꿨습니다. LoRA(48)와 FlashAttention(61)은 각각 미세조정과 어텐션의 비용을 크게 낮춰, 대학 연구실과 스타트업도 대형 모델을 다룰 수 있게 했습니다. 국내에서는 HyperCLOVA(53)와 KLUE(54)가 한국어 모델과 평가의 기준점을 만들었습니다.

## 51.6 2023: 오픈 모델과 선호 최적화 🟡

| # | 연도 | 논문(제1저자) | 발표처 | 한 줄 해제 |
|---|---|---|---|---|
| 67 | 2023 | LLaMA (Touvron) | arXiv | 공개 데이터 오픈 모델(47장) |
| 68 | 2023 | GPT-4 Technical Report (OpenAI) | arXiv | 예측 가능한 스케일링, 비공개 관행 |
| 69 | 2023 | Direct Preference Optimization (Rafailov) | NeurIPS | 보상 모델 없는 선호 학습(39장) |
| 70 | 2023 | QLoRA (Dettmers) | NeurIPS | 4비트 기반 미세조정(37장) |
| 71 | 2023 | Visual Instruction Tuning (Liu) | NeurIPS | LLaVA(55장) |
| 72 | 2023 | Mamba (Gu) | COLM 2024 | 선택적 상태공간 모델(24장) |
| 73 | 2023 | Let's Verify Step by Step (Lightman) | ICLR 2024 | 과정 보상 모델(41장) |
| 74 | 2023 | Toolformer (Schick) | NeurIPS | 자기지도 도구 사용 학습(68장) |
| 75 | 2022 | ReAct (Yao) | ICLR 2023 | 추론+행동 에이전트 루프(67장) |
| 76 ★ | 2023 | Efficient Memory Management for LLM Serving with PagedAttention (Kwon) | SOSP | vLLM. 권우석(UC 버클리), 한국인 연구자 |
| 77 ★ | 2023 | SOLAR 10.7B: Depth Up-Scaling (Kim) | NAACL 2024 Ind. | 깊이 확장(50장). 업스테이지 |
| 78 | 2023 | Mistral 7B (Jiang) | arXiv | GQA+SWA 효율 모델(49장) |
| 79 ★ | 2023 | Prometheus: Inducing Fine-grained Evaluation Capability (Kim) | ICLR 2024 | 오픈 LLM 평가자. 김승원(KAIST) |
| 80 | 2023 | Towards Monosemanticity (Bricken) | Transformer Circuits | 희소 오토인코더 해석(61장) |

**해제.** 2023년은 **오픈 진영의 폭발**입니다. LLaMA(67)가 공개되자 QLoRA(70), DPO(69), LLaVA(71) 같은 "적은 자원으로 할 수 있는" 기법이 쏟아졌습니다. DPO는 RLHF의 보상 모델과 PPO를 하나의 분류 손실로 바꿔, 선호 학습을 SFT만큼 쉽게 만들었습니다. vLLM(76)은 KV 캐시를 운영체제의 페이지처럼 관리해 서빙 처리량을 크게 높였습니다. 국내에서는 SOLAR의 깊이 확장(77)이 오픈 LLM 리더보드 1위를 기록하며 국제적으로 주목받았고, KAIST의 Prometheus(79)는 "LLM으로 LLM을 평가하는" 연구의 대표 오픈 모델이 되었습니다.

## 51.7 2024: MoE·장문맥·해석가능성 🟡

| # | 연도 | 논문(제1저자) | 발표처 | 한 줄 해제 |
|---|---|---|---|---|
| 81 | 2024 | Mixtral of Experts (Jiang) | arXiv | 오픈 MoE 대중화 |
| 82 | 2024 | Gemini 1.5 (Gemini Team) | arXiv | 100만 토큰 문맥(45장) |
| 83 | 2024 | DeepSeekMath (Shao) | arXiv | **GRPO**(48장) |
| 84 | 2024 | DeepSeek-V2 (DeepSeek-AI) | arXiv | **MLA**, KV 캐시 압축 |
| 85 | 2024 | The Llama 3 Herd of Models (Grattafiori) | arXiv | 가장 상세한 오픈 학습 보고서(47장) |
| 86 ★ | 2024 | KMMLU (Son) | NAACL 2025 | 한국어 전문 지식 평가 표준 |
| 87 | 2024 | Scaling Monosemanticity (Templeton) | Transformer Circuits | 상용 규모 모델의 특징 추출 |
| 88 | 2024 | Sleeper Agents (Hubinger) | arXiv | 안전 학습을 견디는 백도어(62장) |
| 89 | 2024 | Accurate Structure Prediction of Biomolecular Interactions with AlphaFold 3 (Abramson) | Nature | 확산 기반 복합체 예측 |
| 90 ★ | 2024 | HyperCLOVA X Technical Report (Yoo) | arXiv | 한국어 중심 상용 모델 보고서 |
| 91 ★ | 2024 | EXAONE 3.0 7.8B (LG AI Research) | arXiv | 국내 대형사 첫 오픈웨이트 보고서 |
| 92 | 2024 | DeepSeek-V3 Technical Report (DeepSeek-AI) | arXiv | FP8 학습, 보조 손실 없는 MoE 균형 |
| 93 | 2024 | Tülu 3 (Lambert) | arXiv | 공개 사후학습 레시피, RLVR(49장) |

**해제.** 2024년의 흐름은 **효율적인 대형화**입니다. MoE(81, 92)로 파라미터는 늘리되 연산은 억제하고, MLA(84)로 KV 캐시를 줄이고, FP8(92)로 학습 비용을 낮췄습니다. 동시에 추론 강화학습의 씨앗(GRPO, 83)과 검증 가능한 보상(RLVR, 93)이 공개되었습니다. 안전 측면에서는 해석가능성(87)이 실제 상용 모델 규모로 확장되었고, 슬리퍼 에이전트(88)는 "안전 학습이 모든 것을 고치지 못한다"는 경고를 남겼습니다. 국내에서는 KMMLU(86)가 한국어 평가의 사실상 표준이 되었고, 대기업의 기술보고서 공개(90, 91)가 시작되었습니다.

## 51.8 2025–2026: 추론 RL과 국가대표 모델 🟡

| # | 연도 | 논문(제1저자) | 발표처 | 한 줄 해제 |
|---|---|---|---|---|
| 94 | 2025 | DeepSeek-R1 (DeepSeek-AI) | arXiv / Nature | 순수 RL로 추론 학습(48장) |
| 95 | 2025 | Qwen3 Technical Report (Yang) | arXiv | 사고 모드 융합, 강→약 증류 |
| 96 | 2025 | Kimi K2: Open Agentic Intelligence (Kimi Team) | arXiv | MuonClip, 1T 오픈 MoE |
| 97 | 2025 | Gemini 2.5 (Gemini Team) | arXiv | 사고 모델·에이전트 |
| 98 | 2025 | Constitutional Classifiers (Sharma) | arXiv | 범용 탈옥 방어(46·71장) |
| 99 ★ | 2025 | EXAONE 4.0 (LG AI Research) | arXiv | 추론·비추론 통합, 하이브리드 어텐션 |
| 100 ★ | 2026 | A.X K1 / K-EXAONE / Solar Open 기술보고서 (SKT·LG·업스테이지) | arXiv | 국가 사업으로 처음부터 학습한 수백B MoE의 공개 기록(50장) |

100번은 2026년 1월 같은 사업에서 나란히 공개된 세 보고서(arXiv:2601.09200, 2601.01739, 2601.07022)를 한 항목으로 묶었습니다. 셋을 비교해 읽으면 같은 GPU 예산 조건에서 각 팀이 어떤 설계 선택(전문가 수, 활성 파라미터, 데이터 커리큘럼)을 했는지 볼 수 있습니다.

**해제.** 2025년의 주인공은 **추론 강화학습**입니다. o1(44장)이 방향을 보였다면, R1(94)은 그 방법을 논문으로 공개해 업계 전체가 따라 할 수 있게 했습니다. 이후 Qwen3(95)·Gemini 2.5(97)·EXAONE 4.0(99)이 모두 "사고/비사고 통합"으로 수렴했고, Kimi K2(96)는 옵티마이저 수준의 혁신(MuonClip)을 1T 규모에서 입증했습니다. 2026년 국내 보고서 묶음(100)은 한국이 처음으로 수백B급 MoE의 사전학습 전 과정을 공개 기록으로 남긴 사례입니다.

![그림 51-2. 100편의 논문이 현대 LLM 학습 파이프라인의 어느 단계에 기여했는가. 괄호 안은 표의 번호.](figures/02-pipeline-map.svg)

## 51.9 100편을 읽는 순서 🟡

100편을 연도순으로 읽을 필요는 없습니다. 목적별 추천 경로는 다음과 같습니다.

| 목적 | 경로(번호) |
|---|---|
| 트랜스포머 이해 | 8 → 23 → 18 → 46 → 50 → 61 |
| 사전학습 설계 | 30 → 40 → 39 → 59 → 67 → 85 → 92 |
| 정렬·사후학습 | 26 → 45 → 58 → 62 → 69 → 93 → 94 |
| 효율·시스템 | 27 → 35 → 41 → 61 → 76 → 84 → 92 |
| 멀티모달 | 44 → 47 → 64 → 71 → 57 |
| 안전·해석 | 62 → 80 → 87 → 88 → 98 |
| 한국어 모델 | 53 → 54 → 77 → 86 → 90 → 91 → 99 → 100 |

## 51.10 연구자 노트: 논문을 "학습 레시피"로 읽는 법 🔴

기술보고서를 읽을 때는 다음 여섯 항목을 표로 뽑아 두면 모델 간 비교가 쉬워집니다.

1. **연산 예산** — $C \approx 6ND$, GPU 시간, 하드웨어 종류. 보고서가 "최종 실행"만 보고하는지 확인(48장의 V3 사례).
2. **데이터** — 총 토큰, 혼합 비율, 중복 제거·필터링 방법, 커리큘럼(중기 학습·어닐링).
3. **구조** — 밀집/MoE, 전문가 수와 라우팅, 어텐션 종류(GQA·MLA·하이브리드), 정규화 위치.
4. **안정화** — 학습률 스케줄, 손실 스파이크 대처, 옵티마이저(AdamW, Muon), 정밀도.
5. **사후학습** — SFT 데이터 양과 출처, 선호 학습 방식(PPO/DPO/GRPO), 보상 종류(사람·AI·규칙).
6. **평가의 공정성** — 평가 버전, 프롬프트 형식, 오염 검사, 비교 모델의 설정.

예를 들어 85번(Llama 3)과 92번(DeepSeek-V3)을 이 틀로 비교하면, 두 보고서가 같은 해에 나왔지만 "밀집 + BF16 + 16K H100"과 "MoE + FP8 + 2K H800"이라는 정반대의 선택을 했음이 한눈에 드러납니다. 둘 다 각자의 제약 조건에서 합리적인 선택이었다는 것이 이 장의 결론이자, 연대기 전체(44~50장)의 교훈입니다.

> 🛡 **안전·보안 박스 — 논문을 비판적으로 읽기**
>
> - **기업 보고서의 한계**: 2023년 이후 기술보고서는 동료 심사를 거치지 않은 경우가 많고, 비교 대상 선택과 평가 설정이 자사에 유리할 수 있습니다. 독립 재현 결과를 함께 찾아보세요.
> - **이중 용도 연구**: 탈옥(many-shot), 백도어(sleeper agents) 같은 위험 연구는 방어를 위해 공개되지만 공격자도 읽습니다. 이 책은 범주·구조 수준까지만 다루며, 원 논문도 대체로 같은 원칙(책임 있는 공개)을 따릅니다.
> - **인용 지표의 함정**: 인용 수는 영향력의 지표일 뿐 정확성의 지표가 아닙니다. 철회되거나 반박된 결과가 많이 인용되는 경우도 있습니다.

## 정리

- 2012–2015: 깊은 망을 학습 가능하게 한 부품(ReLU·Adam·BN·ResNet)과 어텐션의 기원.
- 2016–2018: 트랜스포머, MoE, PPO, 인간 선호 학습, GPT-1·BERT.
- 2019–2020: 스케일링 법칙과 GPT-3, 병렬 학습 시스템, RAG·DDPM·ViT.
- 2021–2022: LoRA·FlashAttention·RoPE, InstructGPT·Chinchilla·CoT·CAI.
- 2023: LLaMA·DPO·QLoRA·vLLM 등 오픈 생태계의 폭발.
- 2024–2026: MoE·MLA·FP8 효율화, GRPO·RLVR·R1의 추론 RL, 국내 국가대표 모델 보고서.
- ★ 국내·한국인 연구자 논문 19편: 조경현의 GRU·어텐션, BiDAF, CutMix, BioBERT, HyperCLOVA, KLUE, SOLAR, KMMLU, EXAONE 등.

## 확인 문제

1. (🟢) 100편 중 "트랜스포머 이전"에 나온 논문 세 편을 골라 오늘날 LLM 어디에 남아 있는지 설명하라.
2. (🟡) 2017년의 MoE·PPO·인간 선호·혼합 정밀도 논문이 2025년 DeepSeek-R1에서 어떻게 다시 만나는지 정리하라.
3. (🟡) 51.10의 여섯 항목 틀로 Llama 3(85)와 DeepSeek-V3(92)를 비교하는 표를 만들어라.
4. (🟡) 국내 논문 ★ 중 국제적 영향력이 가장 크다고 생각하는 논문을 고르고 근거를 대라.
5. (🔴) 2027년 이 목록에 새로 들어갈 논문을 예측한다면 어떤 주제일지, 2026년 연구 흐름을 근거로 논하라.

## 참고문헌

표에 실린 100편이 이 장의 참고문헌이다. 발표처는 표에 표기했으며, 각 논문은 해당 장의 참고문헌에서 전체 서지 정보를 확인할 수 있다. 표에만 등장하는 주요 논문의 서지는 다음과 같다.

- [Krizhevsky 2012] Krizhevsky, Sutskever, Hinton. *ImageNet Classification with Deep Convolutional Neural Networks.* NeurIPS 2012.
- [Mikolov 2013] Mikolov et al. *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781.
- [Cho 2014] Cho et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP 2014.
- [Bahdanau 2015] Bahdanau, Cho, Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015.
- [Kim 2014] Kim. *Convolutional Neural Networks for Sentence Classification.* EMNLP 2014.
- [Seo 2017] Seo et al. *Bidirectional Attention Flow for Machine Comprehension.* ICLR 2017.
- [Choi 2018] Choi et al. *StarGAN: Unified Generative Adversarial Networks for Multi-Domain Image-to-Image Translation.* CVPR 2018.
- [Yun 2019] Yun et al. *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features.* ICCV 2019.
- [Lee 2020] Lee et al. *BioBERT: a pre-trained biomedical language representation model for biomedical text mining.* Bioinformatics 36(4).
- [Park 2021] Park et al. *KLUE: Korean Language Understanding Evaluation.* NeurIPS 2021 Datasets and Benchmarks.
- [Kim 2021b] Kim, Son, Kim. *ViLT: Vision-and-Language Transformer Without Convolution or Region Supervision.* ICML 2021.
- [Kim 2022] Kim et al. *OCR-free Document Understanding Transformer.* ECCV 2022.
- [Kwon 2023] Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
- [Kim 2024b] Kim et al. *Prometheus: Inducing Fine-grained Evaluation Capability in Language Models.* ICLR 2024.
- [Rafailov 2023] Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS 2023.
- [Su 2021] Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing 568 (2024).
- [Dao 2022] Dao et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022.
- [Shoeybi 2019] Shoeybi et al. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism.* arXiv:1909.08053.
- [Rajbhandari 2020] Rajbhandari et al. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.* SC 2020.
- [Lewis 2020] Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020.
- [Schick 2023] Schick et al. *Toolformer: Language Models Can Teach Themselves to Use Tools.* NeurIPS 2023.
- [Yao 2023] Yao et al. *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023.
- [Liu 2023] Liu et al. *Visual Instruction Tuning.* NeurIPS 2023.
- [Rombach 2022] Rombach et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022.
- [Ho 2020] Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- [Sohl-Dickstein 2015] Sohl-Dickstein et al. *Deep Unsupervised Learning using Nonequilibrium Thermodynamics.* ICML 2015.
