# 부록 D. 주요 논문·모델 연대표 1943–2026 {#appD}

> **한 줄 요약**: 맥컬록-피츠 뉴런(1943)에서 2026년의 에이전트형 프런티어 모델까지, 이 책에 나오는 사건을 시간순으로 놓았습니다. 각 항목의 '장' 열은 자세히 다루는 장입니다.
>
> 난이도: 🟢

## 일러두기

- **날짜 기준**: 논문은 처음 공개된 시점(학회 발표 또는 arXiv 최초 게재), 모델은 공식 발표일 기준입니다. 일(日)까지 확인된 경우만 일자를 적고, 나머지는 연·월만 적었습니다.
- 2024~2026년 항목은 각 기관의 공식 발표·기술보고서와 언론 보도를 대조해 확인했습니다. 발표일과 일반 공개일이 다른 경우 발표일을 적었습니다.
- 학회 연도와 arXiv 연도가 다른 논문이 많습니다(예: Adam은 2014년 12월 arXiv, ICLR 2015). 본문의 `[저자 연도]` 표기는 주로 arXiv 최초 공개 연도를 따릅니다.

![그림 D-1. 80여 년 인공신경망·AI 연구의 큰 흐름. 세로 막대는 이 책에서 '전환점'으로 다루는 사건이다.](figures/01-timeline-overview.svg)

## D.1 태동기와 첫 번째 물결 (1943–1969)

| 시기 | 사건·논문 | 의의 | 장 |
|---|---|---|---|
| 1943 | McCulloch·Pitts, "A Logical Calculus of the Ideas Immanent in Nervous Activity" | 최초의 수학적 뉴런 모델 | 13 |
| 1948 | Shannon, "A Mathematical Theory of Communication" | 정보이론·엔트로피 | 3 |
| 1949 | Hebb, 『The Organization of Behavior』 | 헤브 학습 규칙 | 13 |
| 1950 | Turing, "Computing Machinery and Intelligence" | 튜링 테스트 제안 | 76 |
| 1951 | Robbins·Monro, 확률적 근사법 | SGD의 이론적 뿌리 | 4 |
| 1956 여름 | 다트머스 회의 | "인공지능" 용어 정착 | 19 |
| 1957 | Bellman, 『Dynamic Programming』 | 벨만 방정식 | 12 |
| 1958 | Rosenblatt, "The Perceptron" (Psychological Review) | 학습하는 뉴런(1957 보고서) | 7 |
| 1959 | Samuel, 체커 학습 프로그램 | "머신러닝" 용어 사용 | 1 |
| 1960 | Widrow·Hoff, ADALINE·LMS 규칙 | 경사 기반 학습 규칙 | 7 |
| 1969 | Minsky·Papert, 『Perceptrons』 | XOR 한계 지적, 1차 AI 겨울의 계기 | 7 |

## D.2 연결주의의 부활과 통계적 학습 (1970–1999)

| 시기 | 사건·논문 | 의의 | 장 |
|---|---|---|---|
| 1970 | Linnainmaa, 역방향 자동미분 | 역전파의 수학적 원형 | 4 |
| 1974 | Werbos 박사논문 | 신경망 역전파 제안 | 13 |
| 1980 | Fukushima, 네오코그니트론 | CNN의 원형 | 14 |
| 1982 | Hopfield 네트워크 | 에너지 기반 연상 기억 | 18 |
| 1985 | Ackley·Hinton·Sejnowski, 볼츠만 머신 학습 | 확률적 생성 신경망 | 18 |
| 1986 | Rumelhart·Hinton·Williams, "Learning representations by back-propagating errors" (Nature) | 역전파 대중화 | 13 |
| 1986 | Quinlan, ID3 | 결정 트리 학습 | 9 |
| 1988 | Sutton, 시간차(TD) 학습 | 강화학습 기초 | 12 |
| 1988 | Pearl, 『Probabilistic Reasoning in Intelligent Systems』 | 베이지안 네트워크 | 11 |
| 1989 | Cybenko, 보편 근사 정리 | 신경망 표현력 | 13 |
| 1989 | LeCun 외, 역전파로 학습한 우편번호 CNN | 실용 CNN | 14 |
| 1989 | Watkins, Q-러닝 | 오프폴리시 RL | 12 |
| 1990 | Elman, 단순 순환망 | RNN | 15 |
| 1991 | Jacobs·Jordan·Nowlan·Hinton, "Adaptive Mixtures of Local Experts" | 전문가 혼합의 기원 | 26 |
| 1992 | Williams, REINFORCE | 정책 경사 | 12 |
| 1992 | Boser·Guyon·Vapnik, 커널 트릭 SVM | 최대 마진 분류 | 8 |
| 1994 | Bengio·Simard·Frasconi, 장기 의존성 학습의 어려움 | 기울기 소실 분석 | 15 |
| 1995 | Cortes·Vapnik, "Support-Vector Networks" | 소프트 마진 SVM | 8 |
| 1995 | Tesauro, TD-Gammon | 신경망 RL로 백개먼 | 12 |
| 1996 | Tibshirani, Lasso | L1 정규화 | 6 |
| 1997 | Hochreiter·Schmidhuber, LSTM | 장기 기억 순환망 | 15 |
| 1997 | Freund·Schapire, AdaBoost | 부스팅 | 9 |
| 1997.05 | IBM 딥블루, 카스파로프에 승리 | 체스 | 76 |
| 1998 | LeCun 외, LeNet-5·MNIST | 문서 인식 CNN | 14 |

## D.3 딥러닝의 준비기 (2000–2011)

| 시기 | 사건·논문 | 의의 | 장 |
|---|---|---|---|
| 2001 | Breiman, 랜덤 포레스트 | 트리 앙상블 | 9 |
| 2001 | Friedman, 그래디언트 부스팅 | 부스팅 일반화 | 9 |
| 2003 | Bengio 외, "A Neural Probabilistic Language Model" | 신경 언어모델·단어 임베딩 | 16 |
| 2003 | Blei·Ng·Jordan, LDA | 토픽 모델 | 11 |
| 2006 | Hinton·Osindero·Teh, 심층 신뢰 신경망 | 층별 사전학습, '딥러닝' 재점화 | 13 |
| 2006 | Dwork 외, 차분 프라이버시 | 프라이버시의 수학적 정의 | 63 |
| 2007 | NVIDIA CUDA 공개 | GPU 범용 계산 | 33 |
| 2008 | van der Maaten·Hinton, t-SNE | 고차원 시각화 | 10 |
| 2009 | Deng 외, ImageNet | 대규모 이미지 데이터셋 | 14 |
| 2010 | Glorot·Bengio, Xavier 초기화 | 깊은 망 학습 안정화 | 17 |
| 2010 | Nair·Hinton, ReLU | 정류 선형 활성화 | 13 |
| 2011 | Duchi 외, AdaGrad | 적응 학습률 | 5 |
| 2011.02 | IBM 왓슨, 제퍼디! 우승 | 질의응답 | 76 |

## D.4 딥러닝 혁명 (2012–2016)

| 시기 | 사건·논문 | 의의 | 장 |
|---|---|---|---|
| 2012.09 | Krizhevsky·Sutskever·Hinton, AlexNet (ILSVRC 우승) | GPU 딥러닝의 분기점 | 14 |
| 2012 | Hinton 외, 드롭아웃 (arXiv) | 정규화 | 6 |
| 2013.01 | Mikolov 외, word2vec | 단어 임베딩 대중화 | 16 |
| 2013.12 | Kingma·Welling, VAE | 변분 오토인코더 | 18 |
| 2013.12 | Mnih 외, DQN(Atari) | 심층 강화학습 | 12 |
| 2013.12 | Szegedy 외, "Intriguing properties of neural networks" | 적대적 예제 발견 | 64 |
| 2014.06 | Goodfellow 외, GAN | 적대적 생성 | 18 |
| 2014.06 | Cho 외, GRU·RNN 인코더-디코더 | 게이트 순환 셀 | 15 |
| 2014.09 | Bahdanau·Cho·Bengio, 어텐션 기반 번역 | 어텐션의 탄생 | 19 |
| 2014.09 | Sutskever·Vinyals·Le, Seq2Seq | 신경 기계 번역 | 15 |
| 2014.09 | Simonyan·Zisserman, VGG | 깊은 3×3 CNN | 14 |
| 2014.10 | Pennington 외, GloVe (EMNLP) | 동시출현 임베딩 | 16 |
| 2014.12 | Kingma·Ba, Adam | 표준 옵티마이저 | 5 |
| 2014.12 | Goodfellow 외, FGSM | 적대적 예제 공격·학습 | 64 |
| 2015.02 | Ioffe·Szegedy, 배치 정규화 | 학습 가속 | 17 |
| 2015.03 | Hinton·Vinyals·Dean, 지식 증류 | 모델 압축 | 42 |
| 2015.03 | Sohl-Dickstein 외, 비평형 열역학 확산 | 확산 모델의 기원 | 54 |
| 2015.05 | Ronneberger 외, U-Net | 분할·확산 백본 | 14 |
| 2015.07 | Schulman 외, TRPO 공개(2015.02 arXiv) | 신뢰 영역 정책 최적화 | 38 |
| 2015.08 | Sennrich 외, BPE 부분어 번역 | 부분어 토큰화 | 29 |
| 2015.12 | He 외, ResNet | 잔차 연결, 152층 | 14 |
| 2015.12 | OpenAI 설립 | | 44 |
| 2016.01 | Silver 외, AlphaGo (Nature) | 바둑 정복, 2016.03 이세돌 9단과 대국 4:1 | 45 |
| 2016.03 | Chen·Guestrin, XGBoost | 표 데이터 표준 | 9 |
| 2016.07 | Ba·Kiros·Hinton, 층 정규화 | RNN·트랜스포머 정규화 | 17 |
| 2016.07 | Abadi 외, DP-SGD | 차분 프라이버시 딥러닝 | 63 |
| 2016.09 | van den Oord 외, WaveNet | 자기회귀 음성 생성 | 56 |
| 2016.09 | Google 신경 기계 번역(GNMT) | 상용 NMT | 19 |
| 2016.10 | Shokri 외, 멤버십 추론 공격 | ML 프라이버시 공격 | 63 |

## D.5 트랜스포머와 사전학습 (2017–2019)

| 시기 | 사건·논문 | 의의 | 장 |
|---|---|---|---|
| 2017.01 | Shazeer 외, 희소 게이트 MoE | 거대 조건부 계산 | 26 |
| 2017.06 | Vaswani 외, "Attention Is All You Need" | 트랜스포머 | 19, 20 |
| 2017.06 | Christiano 외, 인간 선호 심층 RL | RLHF의 원형 | 38 |
| 2017.06 | Madry 외, PGD 적대적 학습 | 견고성 표준 | 64 |
| 2017.07 | Schulman 외, PPO | 표준 RL 알고리즘 | 38 |
| 2017.10 | Micikevicius 외, 혼합 정밀도 학습 | FP16 학습 | 32 |
| 2017.11 | Loshchilov·Hutter, AdamW | 분리된 가중치 감쇠 | 5 |
| 2017.12 | Silver 외, AlphaZero | 자기 대국 일반화 | 45 |
| 2018.02 | Peters 외, ELMo | 문맥 임베딩 | 16 |
| 2018.06 | Radford 외, GPT-1 | 생성 사전학습 | 44 |
| 2018.10 | Devlin 외, BERT | 양방향 사전학습 | 23 |
| 2018.12 | Karras 외, StyleGAN | 고해상도 GAN | 18 |
| 2019.02 | Radford 외, GPT-2 (단계적 공개) | 15억 파라미터, 공개 정책 논쟁 | 44 |
| 2019.06 | Song·Ermon, 스코어 기반 생성 모델 | 스코어 매칭 | 54 |
| 2019.09 | Shoeybi 외, Megatron-LM | 텐서 병렬 | 31 |
| 2019.10 | Raffel 외, T5 | 텍스트-투-텍스트 | 23 |
| 2019.10 | Rajbhandari 외, ZeRO | 메모리 분할 학습 | 31 |
| 2019.10 | Zhang·Sennrich, RMSNorm | 경량 정규화 | 17 |

## D.6 규모의 시대 (2020–2022)

| 시기 | 사건·논문 | 의의 | 장 |
|---|---|---|---|
| 2020.01 | Kaplan 외, 신경 언어모델 스케일링 법칙 | 멱법칙 | 30 |
| 2020.02 | Shazeer, GLU 변형(SwiGLU) | FFN 표준 | 22 |
| 2020.02 | Chen 외, SimCLR | 대조 자기지도 | 16 |
| 2020.05 | Brown 외, GPT-3 | 175B, 문맥 내 학습 | 44 |
| 2020.05 | Lewis 외, RAG | 검색 증강 생성 | 65 |
| 2020.06 | Ho·Jain·Abbeel, DDPM | 확산 모델 대중화 | 54 |
| 2020.06 | Lepikhin 외, GShard | MoE 대규모 분산 | 26 |
| 2020.10 | Dosovitskiy 외, ViT | 비전 트랜스포머 | 53 |
| 2020.11 | AlphaFold 2, CASP14 | 단백질 구조 예측 | 58 |
| 2020.12 | Gao 외, The Pile | 공개 학습 말뭉치 | 28 |
| 2020.12 | Carlini 외, 언어모델 학습 데이터 추출 | 암기 위험 | 63 |
| 2021.01 | Fedus 외, Switch Transformer | 1조 파라미터 MoE | 26 |
| 2021.01 | OpenAI DALL·E | 텍스트-이미지 | 54 |
| 2021.02 | Radford 외, CLIP | 이미지-텍스트 대조 | 53 |
| 2021.04 | Su 외, RoPE | 회전 위치 임베딩 | 21 |
| 2021.06 | Hu 외, LoRA | 저랭크 미세조정 | 37 |
| 2021.07 | Chen 외, Codex·HumanEval | 코드 생성 | 35 |
| 2021.07 | Jumper 외, AlphaFold 2 (Nature) | 공개 단백질 구조 | 58 |
| 2021.08 | Press 외, ALiBi | 선형 편향 위치 | 21 |
| 2021.09 | Wei 외, FLAN | 지시 튜닝 | 36 |
| 2021.10 | Gu 외, S4 | 구조화 상태 공간 | 27 |
| 2021.11 | 네이버 HyperCLOVA 논문(EMNLP 2021) | 한국어 초거대 모델 | 50 |
| 2021.12 | Rombach 외, 잠재 확산 | Stable Diffusion의 기반 | 54 |
| 2021.12 | Anthropic, "A General Language Assistant as a Laboratory for Alignment" | HHH 정렬 | 46 |
| 2022.01 | Wei 외, 사고의 연쇄 프롬프팅 | CoT | 41 |
| 2022.03 | Ouyang 외, InstructGPT | RLHF 3단계 | 36, 38 |
| 2022.03 | Hoffmann 외, Chinchilla | 계산 최적 스케일링 | 30 |
| 2022.04 | Chowdhery 외, PaLM | 540B Pathways | 45 |
| 2022.04 | Alayrac 외, Flamingo | 퓨샷 VLM | 55 |
| 2022.05 | Dao 외, FlashAttention | IO 인식 어텐션 | 25 |
| 2022.05 | Kojima 외, "Let's think step by step" | 제로샷 CoT | 41 |
| 2022.08 | Stable Diffusion 공개 | 오픈 이미지 생성 | 54 |
| 2022.09 | Elhage 외, "Toy Models of Superposition" | 중첩 가설 | 61 |
| 2022.09 | Radford 외, Whisper | 대규모 약지도 ASR | 56 |
| 2022.10 | Yao 외, ReAct | 추론+행동 에이전트 | 67 |
| 2022.10 | Lipman 외, 플로 매칭 | 생성 모델 | 54 |
| 2022.10 | Frantar 외, GPTQ | 가중치 양자화 | 42 |
| 2022.11 | Leviathan 외, 투기적 디코딩 | 추론 가속 | 42 |
| 2022.11.30 | ChatGPT 공개 | 대중적 AI 확산의 기점 | 44 |
| 2022.12 | Bai 외, Constitutional AI | AI 피드백 정렬 | 40 |
| 2022.12 | Peebles·Xie, DiT | 확산 트랜스포머 | 54 |

## D.7 생성 AI의 대중화 (2023)

| 시기 | 사건·논문 | 의의 | 장 |
|---|---|---|---|
| 2023.01 | NIST AI RMF 1.0 발표 | 미국 위험관리 프레임워크 | 66 |
| 2023.02 | Touvron 외, LLaMA | 오픈 연구 모델 | 47 |
| 2023.02 | Greshake 외, 간접 프롬프트 인젝션 | LLM 통합 앱 공격 | 70 |
| 2023.03.14 | OpenAI GPT-4 (기술 보고서) | 멀티모달 프런티어 | 44 |
| 2023.03.14 | Anthropic Claude 공개 | | 46 |
| 2023.04 | Liu 외, LLaVA | 시각 지시 튜닝 | 55 |
| 2023.04 | Kirillov 외, Segment Anything | 범용 분할 | 47 |
| 2023.04 | Oquab 외, DINOv2 | 자기지도 비전 | 53 |
| 2023.05 | Rafailov 외, DPO | 보상 모델 없는 정렬 | 39 |
| 2023.05 | Dettmers 외, QLoRA | 4비트 미세조정 | 37 |
| 2023.05 | Ainslie 외, GQA | 그룹 쿼리 어텐션 | 25 |
| 2023.05 | Yao 외, Tree of Thoughts | 추론 탐색 | 41 |
| 2023.05 | Lightman 외, "Let's Verify Step by Step" | 프로세스 보상 | 41 |
| 2023.06 | Lin 외, AWQ | 활성값 인식 양자화 | 42 |
| 2023.07 | Touvron 외, Llama 2 | 상업 이용 가능 오픈웨이트 | 47 |
| 2023.07 | Dao, FlashAttention-2 | | 25 |
| 2023.07 | Zou 외, 범용·전이 적대적 접미사 공격 | 자동화된 탈옥 연구 | 71 |
| 2023.08 | 네이버 HyperCLOVA X 공개 | 한국어 특화 LLM | 50 |
| 2023.08 | LG AI연구원 EXAONE 2.0 | | 50 |
| 2023.09 | Kwon 외, vLLM·PagedAttention (SOSP) | KV 캐시 관리 | 43 |
| 2023.09 | Jiang 외, Mistral 7B | 슬라이딩 윈도 | 49 |
| 2023.09 | Anthropic RSP v1 | 책임 있는 확장 정책 | 46 |
| 2023.10 | Bricken 외, "Towards Monosemanticity" | SAE 사전 학습 | 61 |
| 2023.10.30 | 미국 AI 행정명령(EO 14110) | | 66 |
| 2023.11.01–02 | 블레츨리 파크 AI 안전 정상회의 | 국제 협력 | 66 |
| 2023.12 | Gu·Dao, Mamba | 선택적 SSM | 27 |
| 2023.12 | Mixtral 8x7B 공개 | 오픈 MoE | 26 |
| 2023.12.06 | Google Gemini 1.0 | 네이티브 멀티모달 | 45 |
| 2023.12 | 업스테이지 SOLAR 10.7B (깊이 확장) | | 50 |
| 2023.12 | ISO/IEC 42001 발행 | AI 경영시스템 | 66 |

## D.8 오픈웨이트·장문맥·추론 (2024)

| 시기 | 사건·논문 | 의의 | 장 |
|---|---|---|---|
| 2024.01 | Hubinger 외, "Sleeper Agents" | 지속되는 기만 행동 | 62 |
| 2024.01 | DeepSeekMoE | 세분화·공유 전문가 | 26 |
| 2024.02 | Sora 연구 공개 | 비디오 생성 | 57 |
| 2024.02 | Gemma 1 공개 | 구글 오픈웨이트 | 45 |
| 2024.02 | Gemini 1.5 | 100만 토큰 문맥 | 45 |
| 2024.02 | Esser 외, Stable Diffusion 3 (정류 흐름) | | 54 |
| 2024.03 | Claude 3 계열 | | 46 |
| 2024.03 | Lieber 외, Jamba | 트랜스포머-맘바 하이브리드 | 27 |
| 2024.03.13 | 유럽의회 AI 법 가결 (2024.08.01 발효) | 위험 기반 규제 | 66 |
| 2024.04.18 | Meta Llama 3 | | 47 |
| 2024.05 | DeepSeek-V2 (MLA) | 잠재 어텐션 | 25, 48 |
| 2024.05 | Dao·Gu, Mamba-2 (SSD) | | 27 |
| 2024.05.13 | OpenAI GPT-4o | 실시간 음성·비전 | 44 |
| 2024.05 | Templeton 외, "Scaling Monosemanticity" | Claude 3 Sonnet SAE | 61 |
| 2024.06 | Penedo 외, FineWeb | 공개 웹 데이터 | 28 |
| 2024.07 | Shah 외, FlashAttention-3 | H100 최적화 | 25 |
| 2024.07.23 | Llama 3.1 405B | 최대 오픈 밀집 모델 | 47 |
| 2024.08 | LG EXAONE 3.0 오픈웨이트 | | 50 |
| 2024.09.12 | OpenAI o1-preview | 추론 모델 | 41 |
| 2024.09 | Qwen2.5 계열 | | 48 |
| 2024.10 | 노벨 물리학상(Hopfield·Hinton), 화학상(Baker·Hassabis·Jumper) | AI 연구의 노벨상 | 58 |
| 2024.10 | Physical Intelligence π0 | VLA | 57 |
| 2024.11 | Anthropic MCP 공개 | 도구 연결 프로토콜 | 67 |
| 2024.12 | DeepSeek-V3 기술 보고서 | FP8·MoE·MTP | 48 |
| 2024.12 | Greenblatt 외, "Alignment Faking in Large Language Models" | 정렬 위장 | 59 |
| 2024.12.26 | 한국 국회, 「인공지능기본법」 본회의 통과 | | 66 |

## D.9 추론 모델과 에이전트 (2025–2026)

| 시기 | 사건·논문 | 의의 | 장 |
|---|---|---|---|
| 2025.01.20 | DeepSeek-R1 공개 | RL 기반 오픈 추론 모델, GRPO | 41, 48 |
| 2025.01 | 「인공지능기본법」 공포 | 2026.01.22 시행 예정 | 66 |
| 2025.01 | Humanity's Last Exam 공개 | 최고난도 평가 | 35 |
| 2025.02.02 | EU AI 법 금지 조항 적용 시작 | | 66 |
| 2025.02 | Claude 3.7 Sonnet | 하이브리드 추론 | 46 |
| 2025.03 | Gemini 2.5 Pro | 사고형 모델 | 45 |
| 2025.03 | Gemma 3 | | 45 |
| 2025.04.05 | Meta Llama 4 (Scout·Maverick) | MoE 네이티브 멀티모달 | 47 |
| 2025.04 | Qwen3 | 사고/비사고 통합 | 48 |
| 2025.05.22 | Claude 4 (Opus 4·Sonnet 4) | 에이전트형 코딩, ASL-3 적용 | 46 |
| 2025.07 | Kimi K2 | 1조 파라미터 오픈 MoE | 48 |
| 2025.07 | LG EXAONE 4.0 | | 50 |
| 2025.08.02 | EU AI 법 범용 AI 모델 의무 적용 | | 66 |
| 2025.08.05 | OpenAI gpt-oss-120b·20b | OpenAI 오픈웨이트 MoE | 44 |
| 2025.08.07 | OpenAI GPT-5 | 통합 라우팅 모델 | 44 |
| 2025.08.04 | 과기정통부 독자 AI 파운데이션 모델 사업 정예팀 5곳 선정(LG AI연구원·SKT·NC AI·업스테이지·네이버클라우드) | 국가대표 AI | 50 |
| 2025.08 | DeepSeek-V3.1 | | 48 |
| 2025.09 | Claude Sonnet 4.5 | | 46 |
| 2025.11.18 | Google Gemini 3 Pro | | 45 |
| 2025.11.24 | Claude Opus 4.5 | | 46 |
| 2026.01.21 | 「인공지능기본법」 시행령 제정 | | 66 |
| 2026.01.22 | 「인공지능기본법」 시행 (과태료 계도기간 운영) | 포괄적 AI 법의 전면 시행 | 66 |
| 2026.02.05 | Claude Opus 4.6 | 100만 토큰 문맥(베타) | 46 |

> 2026년 중반 이후 발표된 모델은 여러 집계 사이트의 날짜가 서로 엇갈려 이 표에는 넣지 않았습니다. 최신 모델의 정확한 발표일은 각 기관의 공식 블로그를 확인하세요.

![그림 D-2. 2017–2026 언어모델 계보 요약. 아키텍처(트랜스포머·MoE·SSM)와 학습 방법(사전학습·RLHF·RLVR)의 큰 갈래를 보여 준다.](figures/02-llm-lineage.svg)

## 정리

- 1943~1990년대: 뉴런 모델, 퍼셉트론, 역전파, CNN·LSTM 등 **아이디어**가 대부분 나왔다.
- 2006~2016년: 데이터(ImageNet)·계산(GPU)·기법(ReLU, 드롭아웃, 배치 정규화, ResNet)이 맞물려 **딥러닝 혁명**이 일어났다.
- 2017~2022년: 트랜스포머와 사전학습, **스케일링 법칙**이 언어모델 시대를 열었다.
- 2023년 이후: RLHF·DPO 같은 **정렬**, 추론 시간 계산을 늘리는 **추론 모델**, 도구를 쓰는 **에이전트**, 그리고 **규제**가 함께 움직인다.

## 참고문헌

연대표의 논문 서지는 부록 E에 범주별로 실려 있습니다. 2024~2026 사건은 각 기관 공식 발표(OpenAI, Google, Anthropic, Meta, DeepSeek, Alibaba Qwen, Moonshot AI, LG AI연구원 블로그·기술보고서)와 국가법령정보센터, EU 관보를 근거로 했습니다.
