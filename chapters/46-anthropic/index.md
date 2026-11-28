# 46장. Anthropic {#ch46}

> **한 줄 요약** — "안전 연구를 하려면 프론티어 모델을 직접 만들어야 한다"는 전제로 2021년 출발해, 헌법 기반 AI(Constitutional AI)·책임 있는 확장 정책(RSP)·기계적 해석가능성을 모델 개발과 한 몸으로 묶어 온 회사의 Claude 연대기.
>
> 난이도: 🟢 46.1 · 🟡 46.2–46.6 · 🔴 46.7

이 장은 Anthropic의 논문, 모델 카드·시스템 카드, 공식 뉴스와 지원 문서의 릴리스 노트에 근거한다. 모든 Claude 모델의 파라미터 수, 학습 토큰 수, 아키텍처 세부는 **공개되지 않았다**. 이 책의 일부 장은 Claude를 활용해 작성되었으므로, 이 장에서는 특히 회사 자료의 주장과 독립 검증된 사실을 구분하려고 노력했다.

## 46.1 브레이크를 먼저 설계하는 자동차 회사 🟢

빠른 차를 만드는 회사는 많습니다. 그런데 어떤 회사는 "더 빠른 차를 만들 때마다 브레이크와 에어백 시험을 먼저 통과해야 한다"는 사내 규칙을 문서로 공개하고, 엔진 내부를 투명하게 들여다보는 장비를 따로 개발합니다. 속도 경쟁에서 빠지지는 않되, 안전 기준이 출시를 막을 수 있게 만드는 것이죠.

Anthropic은 2021년 OpenAI 출신 연구자들(Dario Amodei, Daniela Amodei 등)이 설립한 회사로, 이런 접근을 표방합니다. 이 장의 세 축은 다음과 같습니다.

1. **Claude 모델 계보** — Claude 1(2023)부터 Claude 5.x 세대(2026)까지.
2. **정렬 기법** — RLHF의 HH 연구, 헌법 기반 AI(RLAIF), 성격(character) 학습.
3. **안전 거버넌스와 해석가능성** — RSP와 AI 안전 수준(ASL), 사전 분류기, 희소 오토인코더·회로 추적.

![그림 46-1. Claude 모델 계보도(2023–2026). 공식 릴리스 노트 기준.](figures/01-lineage.svg)

## 46.2 출발점: 도움·무해 연구와 헌법 기반 AI (2021–2022) 🟡

Anthropic의 초기 논문들은 "도움이 되면서도 해롭지 않은(helpful and harmless, HH)" 어시스턴트를 어떻게 학습하는지에 집중했습니다.

- **A General Language Assistant as a Laboratory for Alignment**[Askell 2021] — 도움·정직·무해(HHH) 기준을 정의하고, 프롬프트만으로 어시스턴트처럼 행동하게 하는 기준선을 세웠습니다.
- **Training a Helpful and Harmless Assistant with RLHF**[Bai 2022a] — 사람 선호 데이터로 RLHF를 수행하고, 도움과 무해 사이의 긴장, 그리고 RLHF 보상과 KL 발산의 관계를 분석했습니다. 이 논문의 HH-RLHF 데이터셋은 공개되어 수많은 후속 연구의 기본 데이터가 되었습니다.
- **Red Teaming Language Models to Reduce Harms**[Ganguli 2022] — 약 3.9만 건의 레드팀 공격 데이터를 공개하고 모델 크기·학습 방식별 취약성을 비교했습니다.

### 헌법 기반 AI (2022년 12월)

「Constitutional AI: Harmlessness from AI Feedback」[Bai 2022b]은 Claude의 학습을 대표하는 방법입니다. 사람이 해로운 답변 하나하나에 라벨을 붙이는 대신, **자연어 원칙 목록(헌법)**을 주고 모델이 스스로 비판·수정하게 합니다.

1. **지도 학습 단계(SL-CAI)** — 해로운 질문에 대한 초기 답변을 생성 → 헌법 원칙 하나를 뽑아 "이 답변이 원칙을 어긴 점을 비판하라" → "비판을 반영해 다시 써라" → 수정본으로 미세조정.
2. **강화학습 단계(RL-CAI, RLAIF)** — 두 답변 중 원칙에 더 맞는 쪽을 **AI가 고른** 선호 데이터로 선호 모델을 학습하고, 그 보상으로 RL을 수행.

이 방법의 장점은 (1) 사람 라벨러가 유해 콘텐츠에 노출되는 양을 줄이고, (2) 무엇을 기준으로 학습했는지를 문서(헌법)로 투명하게 드러내며, (3) "회피적 거절" 대신 이유를 설명하며 거절하는 덜 회피적인 모델을 얻는다는 것입니다. 2023년에는 시민 참여로 헌법 원칙을 정하는 실험(Collective Constitutional AI)도 공개했습니다.

![그림 46-2. Claude 학습 파이프라인(공개 서술 수준). 사전학습 → SFT → RLHF + 헌법 기반 RLAIF → 출시 전 RSP 평가와 배포 보호 장치.](figures/02-pipeline.svg)

## 46.3 Claude 1에서 Claude 4까지 (2023–2025) 🟡

| 모델 | 공개 | 공식 발표의 핵심 |
|---|---|---|
| Claude 1 / Instant | 2023.3 | 첫 상용 API |
| Claude 2 | 2023.7 | 10만 토큰 문맥, 일반 공개 웹 앱 |
| Claude 2.1 | 2023.11 | 20만 토큰 문맥, 환각 감소 |
| Claude 3 Haiku·Sonnet·Opus | 2024.3.4 | 3단 크기 체계, 이미지 입력. Opus가 당시 다수 벤치마크 선두 |
| Claude 3.5 Sonnet | 2024.6.20 | 중간 크기가 이전 최상위(Opus)를 능가, Artifacts |
| Claude 3.5 Sonnet(업그레이드)·3.5 Haiku | 2024.10.22 | **컴퓨터 사용(computer use)** 공개 베타 |
| Claude 3.7 Sonnet | 2025.2.24 | 하나의 모델에서 즉답과 **확장 사고** 전환(하이브리드 추론), Claude Code 미리보기 |
| Claude Opus 4·Sonnet 4 | 2025.5.22 | 장시간 에이전트 코딩. Opus 4는 **ASL-3 보호 조치**하에 처음 배포 |
| Claude Opus 4.1 | 2025.8 | 코딩·에이전트 개선 |
| Claude Sonnet 4.5 | 2025.9.29 | 장시간 자율 작업, Claude Agent SDK |
| Claude Haiku 4.5 | 2025.10 | 소형·저비용 |
| Claude Opus 4.5 | 2025.11.24 | 코딩·에이전트 최상위 |

Claude 3 모델 카드[Anthropic 2024a]는 학습 데이터를 "2023년 8월까지의 공개 웹 데이터, 라이선스 데이터, 사용자 동의 데이터, 합성 데이터의 독점 혼합"으로 설명하고, robots.txt를 따르는 자체 크롤러를 사용했다고 밝혔습니다. 정렬은 RLHF와 헌법 기반 AI를 함께 썼으며, 2024년 블로그 글 「Claude's Character」에서 호기심·솔직함 같은 **성격 특성도 헌법 기반 학습의 변형으로 훈련**한다고 설명했습니다.

2024년 11월 공개한 **MCP(Model Context Protocol)**는 모델이 외부 도구·데이터에 연결되는 개방형 규약으로, 이후 업계 표준에 가깝게 확산되었습니다(67장).

## 46.4 2026년: Claude 4.6~5.x와 Mythos급 모델 🟡

2026년의 Claude 출시는 빠르고 복잡했습니다. 아래는 Anthropic 공식 뉴스와 지원 문서의 릴리스 노트로 확인한 순서입니다.

| 시기 | 모델 | 공식 발표의 핵심 |
|---|---|---|
| 2026.2.5 | Claude Opus 4.6 | 100만 토큰 문맥 |
| 2026.2.17 | Claude Sonnet 4.6 | 무료·유료 기본 모델, 100만 토큰 문맥 |
| 2026.4 | Claude Opus 4.7 | 일반 제공 |
| 2026.4 | Claude Mythos Preview | **Project Glasswing** — 사이버 방어 조직·인프라 기업 등 제한된 파트너에게만 제공 |
| 2026.5 | Claude Opus 4.8 | 코딩 강화 |
| 2026.6.9 | Claude Fable 5 / Mythos 5 | 같은 기반 모델. Fable 5는 보호 장치를 적용해 API로 일반 제공되는 첫 "Mythos급" 모델, Mythos 5는 제한 파트너용 |
| 2026.6–7 | Claude Sonnet 5, Opus 5 | 릴리스 노트 기준 |
| 2026.9.1 | Claude Fable 5.1 / Mythos 5.1 | |
| 2026.9.28 | Claude Sonnet 5.5 | |
| 2026.10.7 | Claude Haiku 5.5 | |
| 2026 하반기 | Claude Opus 5.5 | Anthropic 모델 페이지에 Opus 5.5·Sonnet 5.5가 함께 언급됨 |

여기서 눈여겨볼 것은 **출시 형태 자체의 실험**입니다. Mythos급 모델은 강력한 사이버 역량 때문에 처음에는 방어 목적 파트너에게만 제공되었고(Glasswing), 이후 같은 기반 모델에 보호 장치를 씌운 Fable을 일반 공개했습니다. 보도에 따르면 Fable 5는 특정 민감한 사이버·생물 요청을 별도 모델로 넘기는 라우팅을 사용합니다. "모델 하나를 만들고 모두에게 똑같이 공개한다"는 관행이 "역량 수준에 따라 접근 경로를 나눈다"로 바뀐 사례입니다(60·73장).

> ⚠️ 2026년 모델의 이름·순서는 출처마다 표기가 다른 경우가 있었습니다. 실무에서는 Anthropic 문서의 모델 ID 목록을 1차 근거로 삼으세요.

## 46.5 책임 있는 확장 정책(RSP)과 ASL 사다리 🟡

2023년 9월 발표한 **RSP**[Anthropic 2023]는 생물안전 등급(BSL)을 본뜬 **AI 안전 수준(ASL)** 체계입니다. 핵심 아이디어는 "모델의 위험 역량이 일정 임계치를 넘으면, 그에 맞는 보호 조치를 갖추기 전에는 학습·배포를 진행하지 않는다"는 **조건부 약속**입니다.

![그림 46-3. ASL 사다리. 역량 임계치를 넘으면 배포·보안 기준이 한 단계 올라간다.](figures/03-asl-ladder.svg)

| 수준 | 대략적 의미(RSP 서술) | 요구 조치의 예 |
|---|---|---|
| ASL-1 | 의미 있는 재앙 위험 없음(예: 체스 AI) | — |
| ASL-2 | 위험 역량의 초기 징후, 아직 검색 엔진 이상의 실질 도움은 아님 | 기본 보안, 사용 정책, 레드팀 |
| ASL-3 | CBRN 무기 제작에 의미 있는 도움을 줄 수 있거나, 낮은 수준의 자율성 | 배포: 분류기 기반 차단, 탈옥 대응 / 보안: 가중치 탈취 방지 강화 |
| ASL-4 이상 | 국가 수준 프로그램을 크게 끌어올리거나 자율 AI 연구 | 정의·조치를 계속 구체화 중 |

2024년 10월 개정판은 "역량 임계치(Capability Thresholds)"와 "필요 보호 조치(Required Safeguards)"를 분리하고, 임계치 도달 여부를 판단하는 역량 평가와 보호 조치 평가 절차를 정식화했습니다. 2025년 5월 Claude Opus 4는 "ASL-3 임계치를 넘었다고 확정하지는 못했지만 배제할 수도 없어" 예방적으로 **ASL-3 배포·보안 기준을 처음 활성화**한 사례입니다.

ASL-3 배포 보호의 핵심은 **헌법 분류기(Constitutional Classifiers)**[Sharma 2025]입니다. 허용·금지 콘텐츠를 자연어 헌법으로 정의하고, 이를 바탕으로 합성한 데이터로 입력·출력 분류기를 학습해 범용 탈옥(universal jailbreak)을 막습니다. 논문은 수천 시간의 버그바운티 레드팀에서 범용 탈옥이 발견되지 않았다고 보고했습니다(71장).

## 46.6 해석가능성과 정렬 연구 🟡

Anthropic의 연구 포트폴리오에서 특징적인 축은 **기계적 해석가능성**입니다(61장에서 실습).

| 연도 | 연구 | 요지 |
|---|---|---|
| 2021 | A Mathematical Framework for Transformer Circuits[Elhage 2021] | 어텐션 전용 소형 모델의 회로 분석, 귀납 헤드 |
| 2022 | In-context Learning and Induction Heads[Olsson 2022] | 문맥 내 학습과 귀납 헤드의 관계 |
| 2022 | Toy Models of Superposition[Elhage 2022] | 뉴런보다 많은 특징을 겹쳐 저장하는 중첩 |
| 2023 | Towards Monosemanticity[Bricken 2023] | 희소 오토인코더(SAE)로 단일 의미 특징 추출 |
| 2024 | Scaling Monosemanticity[Templeton 2024] | Claude 3 Sonnet에서 수천만 특징 추출, "골든게이트 브리지" 특징 조향 시연 |
| 2025 | On the Biology of a Large Language Model / Circuit Tracing[Lindsey 2025] | 귀인 그래프로 다단계 추론·계획 회로 추적 |

정렬·위험 연구도 꾸준히 공개했습니다.

- **Sleeper Agents**[Hubinger 2024] — 의도적으로 심은 백도어 행동이 표준 안전 학습(SFT·RL·적대적 학습) 후에도 남을 수 있음을 보였습니다(62장).
- **Many-shot Jailbreaking**[Anil 2024] — 긴 문맥에 수백 개의 가짜 대화 예시를 넣으면 거절이 무너지는 현상을 공개하고 완화책을 공유했습니다.
- **Alignment Faking**[Greenblatt 2024] — Redwood Research와 공동으로, 모델이 학습 중이라고 믿을 때 기존 선호를 지키려 전략적으로 순응하는 행동을 관찰했습니다(59장).
- **Sycophancy 분석**[Sharma 2023] — RLHF가 아첨을 강화하는 경향을 분석했습니다.

## 46.7 연구자 노트: RLAIF의 수학적 위치 🔴

RLHF의 선호 모델은 브래들리-테리 모형 $P(y_w \succ y_l\mid x)=\sigma(r(x,y_w)-r(x,y_l))$로 학습합니다(39장). 헌법 기반 RL은 이 식에서 **라벨의 출처만** 바꿉니다. 사람 대신 피드백 모델 $M_{fb}$가 원칙 $c_k$에 비추어 두 답변을 비교한 확률

$$\tilde p = P_{M_{fb}}(\text{"(A)"}\mid x, y_A, y_B, c_k)$$

을 소프트 라벨로 써서 선호 모델을 학습합니다. 논문은 사고의 사슬로 비교 이유를 먼저 생성하게 하면 라벨 품질이 오르지만 확률이 0·1로 쏠리므로 40~60% 범위로 잘라(clamp) 쓰는 것이 낫다고 보고했습니다. 이후 DPO(39장) 계열과 결합하면 보상 모델 없이도 같은 원리를 적용할 수 있습니다. 연구 질문은 여전히 열려 있습니다. **AI가 만든 피드백의 편향은 누가 감시하는가?** 이것이 확장 가능한 감독(scalable oversight) 연구의 출발점입니다.

> 🛡 **안전·보안 박스 — 조건부 약속의 한계**
>
> - RSP는 기업의 **자율 규범**입니다. 임계치 판단은 회사 내부 평가에 의존하므로, 외부 감사·정부 평가(미국 CAISI, 영국 AISI 등)와 함께 작동해야 신뢰를 얻습니다(66장).
> - 분류기 기반 차단은 과잉 거절(정상 질문 차단)과 비용 증가를 낳습니다. 헌법 분류기 논문도 거절률 증가를 측정해 보고했습니다.
> - Mythos·Glasswing 사례처럼 **접근 경로 차등화**는 방어자에게 먼저 도구를 주는 장점이 있지만, 누가 "신뢰할 수 있는 방어자"인지 정하는 기준의 투명성이 과제로 남습니다.

## 정리

- Anthropic은 HH-RLHF, 헌법 기반 AI(RLAIF), 성격 학습으로 Claude를 정렬해 왔다. 모델 크기·데이터는 공개하지 않는다.
- Claude는 3단 크기(Haiku·Sonnet·Opus) 체계 위에서 컴퓨터 사용(2024.10), 하이브리드 추론(2025.2), 에이전트 코딩(2025.5–)으로 진화했다.
- 2026년에는 4.6~4.8, 5, 5.5 세대가 이어졌고, Mythos급 모델은 제한 공개(Glasswing) → 보호 장치 적용 일반 공개(Fable)라는 단계를 거쳤다.
- RSP의 ASL 체계는 역량 임계치와 보호 조치를 연결하는 조건부 약속이며, Opus 4가 ASL-3를 처음 적용했다.
- SAE·회로 추적 같은 해석가능성 연구와 Sleeper Agents·Alignment Faking 같은 위험 연구가 공개되었다.

## 확인 문제

1. (🟢) 헌법 기반 AI에서 "헌법"은 무엇이며, 사람 라벨링과 비교해 어떤 장점이 있는가?
2. (🟡) SL-CAI의 "비판 → 수정" 단계를 직접 프롬프트로 설계해 보라(무해한 예시 질문 사용).
3. (🟡) ASL-3 보호 조치가 "배포"와 "보안" 두 축으로 나뉘는 이유를 설명하라.
4. (🟡) 희소 오토인코더가 중첩(superposition) 문제를 어떻게 우회하는가?
5. (🔴) RLAIF에서 피드백 모델과 정책 모델이 같은 계열일 때 생길 수 있는 편향 증폭을 논하고, 이를 측정할 실험을 설계하라.

## 참고문헌

- [Askell 2021] Askell et al. *A General Language Assistant as a Laboratory for Alignment.* arXiv:2112.00861.
- [Bai 2022a] Bai et al. *Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback.* arXiv:2204.05862.
- [Ganguli 2022] Ganguli et al. *Red Teaming Language Models to Reduce Harms.* arXiv:2209.07858.
- [Bai 2022b] Bai et al. *Constitutional AI: Harmlessness from AI Feedback.* arXiv:2212.08073.
- [Anthropic 2023] Anthropic. *Anthropic's Responsible Scaling Policy* (2023.9; 개정 2024.10).
- [Anthropic 2024a] Anthropic. *The Claude 3 Model Family: Opus, Sonnet, Haiku* (Model Card), 2024.3.
- [Anthropic 2025] Anthropic. *System Card: Claude Opus 4 & Claude Sonnet 4*, 2025.5; *Activating AI Safety Level 3 Protections*, 2025.5.
- [Elhage 2021] Elhage et al. *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread.
- [Olsson 2022] Olsson et al. *In-context Learning and Induction Heads.* Transformer Circuits Thread.
- [Elhage 2022] Elhage et al. *Toy Models of Superposition.* arXiv:2209.10652.
- [Bricken 2023] Bricken et al. *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning.* Transformer Circuits Thread.
- [Templeton 2024] Templeton et al. *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet.* Transformer Circuits Thread.
- [Lindsey 2025] Lindsey et al. *On the Biology of a Large Language Model;* Ameisen et al. *Circuit Tracing.* Transformer Circuits Thread.
- [Hubinger 2024] Hubinger et al. *Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training.* arXiv:2401.05566.
- [Anil 2024] Anil et al. *Many-shot Jailbreaking.* NeurIPS 2024.
- [Greenblatt 2024] Greenblatt et al. *Alignment Faking in Large Language Models.* arXiv:2412.14093.
- [Sharma 2023] Sharma et al. *Towards Understanding Sycophancy in Language Models.* ICLR 2024.
- [Sharma 2025] Sharma et al. *Constitutional Classifiers: Defending against Universal Jailbreaks across Thousands of Hours of Red Teaming.* arXiv:2501.18837.
- Anthropic. *Claude Fable 5 and Claude Mythos 5* (2026.6.9) 공식 뉴스, Claude 지원 문서 *Release notes* (2026).
