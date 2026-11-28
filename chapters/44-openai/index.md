# 44장. OpenAI {#ch44}

> **한 줄 요약** — "다음 토큰 예측을 크게 키우면 무엇이 되는가"라는 질문 하나를 GPT-1부터 GPT-6까지 8년 동안 밀어붙이고, 그 위에 RLHF와 추론(reasoning) 강화학습을 얹어 오늘날 챗봇·에이전트의 원형을 만든 회사.
>
> 난이도: 🟢 44.1 · 🟡 44.2–44.7 · 🔴 44.8

이 장의 모든 수치는 OpenAI의 논문·기술보고서·시스템 카드·공식 블로그를 근거로 한다. GPT-4 이후 OpenAI는 파라미터 수, 학습 토큰 수, 아키텍처 세부를 대부분 공개하지 않았으므로, 표에서 "공개되지 않음"은 문자 그대로의 뜻이다. 언론 보도나 유출 추정치는 싣지 않는다.

## 44.1 같은 레시피, 점점 큰 솥 🟢

라면을 끓이는 방법은 한 사람분이든 백 사람분이든 크게 다르지 않습니다. 물, 면, 수프, 시간. 다만 솥이 커지면 불 조절, 물 붓는 순서, 젓는 방법 같은 "공정"이 훨씬 중요해집니다. OpenAI의 역사는 이 비유와 비슷합니다. 2018년 GPT-1부터 레시피의 핵심은 거의 그대로였습니다. **트랜스포머 디코더로 다음 토큰을 예측한다.** 바뀐 것은 솥의 크기(파라미터·데이터·연산)와, 다 끓인 라면을 사람 입맛에 맞추는 "마무리 조리"(지시 따르기 학습, RLHF, 추론 강화학습)였습니다.

이 장은 그 연대기를 네 시대로 나누어 봅니다.

1. **스케일 탐색기(2018–2020)** — GPT-1·2·3, 스케일링 법칙.
2. **정렬·제품화기(2021–2023)** — Codex, InstructGPT, ChatGPT, GPT-4.
3. **멀티모달·추론기(2024–2025)** — GPT-4o, o1·o3, GPT-4.5, GPT-5, gpt-oss.
4. **에이전트 경쟁기(2025 말–2026)** — GPT-5.x 연속 출시, GPT-6.

![그림 44-1. OpenAI 모델 계보도(2018–2026). 실선은 직접 계승, 점선은 기법의 전파.](figures/01-lineage.svg)

## 44.2 스케일 탐색기: GPT-1에서 GPT-3까지 🟡

### GPT-1 (2018년 6월)

논문 「Improving Language Understanding by Generative Pre-Training」[Radford 2018]은 **생성적 사전학습 + 판별적 미세조정**이라는 2단계 패러다임을 제시했습니다. 12층 트랜스포머 디코더(약 1억 1,700만 파라미터)를 BooksCorpus(약 7,000권의 미출간 도서)로 사전학습한 뒤, 분류·함의·유사도 같은 과제별로 미세조정했습니다. 같은 해 가을 나온 BERT(45장)가 양방향 인코더로 더 큰 주목을 받았지만, "디코더 하나로 모든 과제를"이라는 방향은 GPT-1이 먼저 열었습니다.

### GPT-2 (2019년 2월)

「Language Models are Unsupervised Multitask Learners」[Radford 2019]는 파라미터를 15억 개로 키우고, 레딧에서 추천(karma 3 이상)을 받은 외부 링크 문서를 모은 **WebText**(약 40GB, 800만 문서)로 학습했습니다. 핵심 주장은 **제로샷**이었습니다. 미세조정 없이도 "TL;DR:"을 붙이면 요약을, "번역:" 형식을 주면 번역을 어느 정도 해냈습니다. OpenAI는 오남용 우려를 이유로 1.5B 모델을 단계적으로 공개(staged release, 2019년 11월 전체 공개)했는데, 이는 AI 업계 최초의 "공개 수준 조절" 논쟁으로 기록됩니다.

### 스케일링 법칙 (2020년 1월)

Kaplan 등[Kaplan 2020]은 손실이 파라미터 수 $N$, 데이터 $D$, 연산 $C$에 대해 거듭제곱 법칙을 따른다는 것을 보였습니다.

$$L(N) \approx \left(\frac{N_c}{N}\right)^{\alpha_N},\quad \alpha_N \approx 0.076$$

이 논문은 "주어진 연산이면 모델을 크게 키우고 데이터는 상대적으로 덜 늘려라"라고 권고했는데, 2022년 DeepMind의 Chinchilla[Hoffmann 2022](45장)가 이를 수정해 "파라미터 1개당 약 20토큰"이 연산 최적이라고 밝힙니다. 그럼에도 Kaplan 논문은 "큰 모델이 예측 가능하게 좋아진다"는 믿음을 산업 전체에 심었습니다.

### GPT-3 (2020년 5월)

「Language Models are Few-Shot Learners」[Brown 2020]는 1,750억(175B) 파라미터, 96층, $d_{model}=12{,}288$, 문맥 2,048토큰의 모델을 약 3,000억 토큰으로 학습했습니다. 데이터는 필터링한 Common Crawl(가중 60%), WebText2, 두 개의 도서 코퍼스, 위키백과로 구성됐습니다. 이 논문이 퍼뜨린 개념이 **문맥 내 학습(in-context learning)**입니다. 프롬프트에 예시 몇 개만 넣으면 가중치 업데이트 없이 새 과제를 수행합니다. GPT-3는 API로만 제공되어 "모델을 파는 것이 아니라 API를 판다"는 사업 모델의 시작이 되었습니다.

| 모델 | 공개 | 파라미터 | 학습 데이터 | 문맥 | 근거 |
|---|---|---|---|---|---|
| GPT-1 | 2018.6 | 117M | BooksCorpus | 512 | [Radford 2018] |
| GPT-2 | 2019.2 | 1.5B | WebText 40GB | 1,024 | [Radford 2019] |
| GPT-3 | 2020.5 | 175B | 약 300B 토큰 | 2,048 | [Brown 2020] |
| Codex | 2021.7 | 12B(논문 모델) | GitHub 코드 159GB | 4,096 | [Chen 2021] |
| InstructGPT | 2022.3 | 1.3B / 6B / 175B | SFT + RM + PPO | 2,048 | [Ouyang 2022] |
| GPT-4 | 2023.3 | 공개되지 않음 | 공개되지 않음 | 8K / 32K | [OpenAI 2023] |

## 44.3 정렬·제품화기: Codex, InstructGPT, ChatGPT 🟡

### Codex (2021년 7월)

「Evaluating Large Language Models Trained on Code」[Chen 2021]는 GPT-3 계열을 GitHub 공개 저장소의 파이썬 코드로 미세조정한 Codex를 소개하고, 함수 설명(docstring)을 주고 단위 테스트 통과 여부로 채점하는 **HumanEval** 벤치마크(164문제)와 pass@k 지표를 제안했습니다. Codex는 GitHub Copilot의 초기 엔진이 되었고, "코드는 정답을 기계적으로 검증할 수 있는 영역"이라는 통찰은 훗날 추론 모델의 강화학습으로 이어집니다.

### InstructGPT (2022년 3월)

「Training language models to follow instructions with human feedback」[Ouyang 2022]은 오늘날 **RLHF 3단계**의 교과서입니다.

1. **SFT** — 라벨러가 작성한 모범 답안 약 1.3만 개로 지도 미세조정.
2. **보상 모델(RM)** — 같은 프롬프트에 대한 여러 답변을 라벨러가 순위 매긴 비교 데이터로 학습.
3. **PPO** — 보상 모델 점수를 최대화하되, SFT 모델과의 KL 발산을 벌점으로 줘 지나친 이탈을 막음.

가장 유명한 결과는 "1.3B InstructGPT의 답변을 사람이 175B GPT-3보다 선호했다"는 것입니다. 크기보다 정렬이 체감 품질을 좌우할 수 있다는 증거였습니다. 이 아이디어의 뿌리는 OpenAI·DeepMind 공동 연구인 Christiano 등[Christiano 2017]의 인간 선호 기반 강화학습과, 요약 과제에 RLHF를 적용한 Stiennon 등[Stiennon 2020]에 있습니다(자세한 수식은 39장).

![그림 44-2. OpenAI 학습 파이프라인의 진화: GPT-3(사전학습만) → InstructGPT(RLHF) → o-시리즈(검증 가능한 보상 기반 추론 RL).](figures/02-pipeline.svg)

### ChatGPT (2022년 11월 30일)

ChatGPT는 논문 없이 블로그 글로 공개되었습니다. OpenAI는 "InstructGPT와 같은 방법으로, 데이터 수집 방식만 대화형으로 바꿔" GPT-3.5 계열 모델을 학습했다고 설명했습니다. 기술적 새로움보다 **대화 인터페이스**라는 제품 형식이 결정적이었고, 이후 모든 경쟁사의 출시 형식을 바꿔 놓았습니다.

### GPT-4 (2023년 3월 14일)

「GPT-4 Technical Report」[OpenAI 2023]는 이 장의 분기점입니다. 보고서는 "경쟁 환경과 대형 모델의 안전 함의"를 이유로 **아키텍처(모델 크기 포함), 하드웨어, 학습 연산, 데이터셋 구성, 학습 방법에 대한 세부 사항을 싣지 않는다**고 명시했습니다. 공개된 것은 다음과 같습니다.

- 이미지와 텍스트를 입력받는 멀티모달 모델(이미지 입력은 이후 GPT-4V로 공개).
- **예측 가능한 스케일링** — 최종 연산의 1/1,000~1/10,000 규모 소형 모델로 최종 손실과 HumanEval 일부 지표를 미리 예측했다.
- 모의 변호사 시험에서 상위 약 10% 수준 등 전문 시험 성적.
- 6개월간의 레드팀·안전 작업과 RLHF, 규칙 기반 보상 모델(RBRM).

"파라미터 수는 공개되지 않음"이라는 관행은 이후 거의 모든 프론티어 모델로 퍼졌습니다.

## 44.4 멀티모달·추론기: GPT-4o와 o-시리즈 🟡

### GPT-4 Turbo, GPT-4o (2023.11, 2024.5)

2023년 11월 DevDay에서 128K 문맥의 GPT-4 Turbo가 나왔고, 2024년 5월 13일 **GPT-4o**("omni")가 공개되었습니다. 시스템 카드[OpenAI 2024a]에 따르면 GPT-4o는 텍스트·오디오·이미지·비디오를 입력받고 텍스트·오디오·이미지를 출력하는 **하나의 신경망을 엔드투엔드로 학습**한 모델입니다. 이전 음성 모드가 음성인식 → GPT-4 → 음성합성의 3단계 파이프라인이었던 것과 달리, 감정·억양·끼어들기를 직접 다룰 수 있게 됐고 오디오 응답 지연은 평균 약 320ms로 보고되었습니다. 같은 해 7월에는 소형 GPT-4o mini가 나왔습니다.

### o1 (2024년 9월 12일): "생각하는 시간"을 학습하다

o1-preview와 함께 발표된 블로그 「Learning to Reason with LLMs」[OpenAI 2024b]는 두 가지 축을 제시했습니다.

- **학습 시 연산(train-time compute)** — 대규모 강화학습으로 모델이 긴 사고의 사슬(chain of thought)을 생성하고, 전략을 바꾸고, 실수를 고치도록 훈련.
- **추론 시 연산(test-time compute)** — 더 오래 생각할수록 성능이 로그-선형으로 오른다.

OpenAI는 o1의 구체적 RL 알고리즘과 보상 설계를 공개하지 않았습니다. 다만 수학·코드처럼 **정답을 검증할 수 있는 과제**가 중심이라는 점, 그리고 원시 사고 사슬을 사용자에게 보여주지 않고 요약만 보여준다는 정책(감시 가능성을 위해 사고 사슬 자체에는 정책 준수 학습을 강제하지 않는다는 이유)을 밝혔습니다. 이 "추론 모델" 패러다임은 2025년 1월 DeepSeek-R1(48장)이 GRPO와 함께 학습법을 상세히 공개하면서 업계 전체로 확산됩니다.

o-시리즈는 o1(2024.12 정식) → o3-mini(2025.1) → **o3·o4-mini**(2025.4.16)로 이어졌습니다. o3는 추론 중 웹 검색·파이썬·이미지 처리 같은 **도구를 스스로 호출**하도록 강화학습된 첫 세대로, 이후 에이전트 모델의 원형이 됩니다. 2024년 12월 o3 발표 때 ARC-AGI 공개 평가에서 고연산 설정 87.5%를 기록한 것이 화제가 됐습니다(ARC Prize 재단 발표).

### GPT-4.5 (2025년 2월 27일)

GPT-4.5는 OpenAI가 "비지도 학습(사전학습)을 확장한 가장 큰 모델"이라고 소개한 연구 프리뷰였습니다. 추론 모델이 아니며, 환각 감소와 "감성 지능"을 강조했지만 비용이 매우 높아 API 제공은 몇 달 뒤 종료되었습니다. 이 사례는 "사전학습 확장만으로는 체감 이득 대비 비용이 크다"는 업계 인식을 강화했습니다.

## 44.5 GPT-5와 오픈웨이트 gpt-oss (2025) 🟡

### gpt-oss (2025년 8월 5일)

GPT-2 이후 6년 만의 오픈웨이트 언어모델입니다. 모델 카드[OpenAI 2025a]에 공개된 사양은 다음과 같습니다.

| 항목 | gpt-oss-120b | gpt-oss-20b |
|---|---|---|
| 총 파라미터 | 117B | 21B |
| 토큰당 활성 | 5.1B | 3.6B |
| 층 / 전문가 | 36층, 128 전문가(top-4) | 24층, 32 전문가(top-4) |
| 어텐션 | 밀집·국소 띠(band) 어텐션 교대, GQA | 동일 |
| 문맥 | 128K | 128K |
| 가중치 형식 | MoE 가중치 MXFP4(4.25bit) | 동일 |
| 라이선스 | Apache 2.0 | Apache 2.0 |

120b는 80GB GPU 한 장, 20b는 16GB 메모리에서 돌도록 설계되었습니다. 대화 형식 **harmony**와 "추론 강도(low/medium/high)" 조절이 함께 공개되었습니다. OpenAI는 출시 전 악의적 미세조정(생물·사이버 역량을 극대화하도록 적대적으로 튜닝)을 직접 수행해 위험 임계치에 도달하지 않는지 평가했다고 밝혔는데, 이는 오픈웨이트 공개의 안전 평가 방법론으로 자주 인용됩니다.

### GPT-5 (2025년 8월 7일)

GPT-5 시스템 카드[OpenAI 2025b]는 GPT-5를 **단일 모델이 아니라 하나의 시스템**으로 설명합니다. 빠른 응답용 모델(gpt-5-main), 깊은 추론용 모델(gpt-5-thinking), 그리고 대화 유형·복잡도·도구 필요성·사용자의 명시적 요청("깊게 생각해 줘")을 보고 둘 중 하나를 고르는 **실시간 라우터**로 구성됩니다. 라우터는 사용자의 모델 전환, 응답 선호, 정답률 같은 실제 신호로 지속 학습된다고 설명되었습니다. 그 밖의 공개 사항은 아첨(sycophancy) 감소 학습, 위험한 요청에 대한 단순 거절 대신 "안전한 완성(safe completions)" 방식의 출력 중심 안전 학습, 생물·화학 영역 "High" 역량 분류에 따른 보호 장치입니다. 파라미터와 학습 데이터는 공개되지 않았습니다.

## 44.6 에이전트 경쟁기: GPT-5.x에서 GPT-6까지 (2025 말–2026) 🟡

GPT-5 이후 OpenAI는 몇 주~두 달 간격의 **점진적 버전 번호**로 모델을 내놓았습니다. 아래 표는 OpenAI 공식 발표문과 이를 인용한 보도로 확인한 내용이며, 모든 모델에서 파라미터·학습 토큰은 공개되지 않았습니다.

| 모델 | 공개 시기 | 공식 발표의 핵심 |
|---|---|---|
| GPT-5.1 | 2025.11 | 대화 톤 개선, 적응형 추론 시간 |
| GPT-5.2 | 2025.12 | 전문 지식 작업·장문 맥락 강화 |
| GPT-5.4 | 2026.3 | 코딩·컴퓨터 사용 강화 |
| GPT-5.5 / 5.5 Pro | 2026.4.23(API 4.24) | 코딩·컴퓨터 사용·지식 작업·초기 과학 연구. 같은 Codex 과제를 더 적은 토큰으로 수행. 대비 프레임워크상 생물·사이버 "High" |
| GPT-5.6 Sol·Terra·Luna | 2026.6.26 프리뷰, 7월 일반 공개 | 크기·가격대가 다른 3종 동시 출시. 미국 정부의 단계적 공개 요청으로 일반 공개가 늦춰짐 |
| GPT-6 Astra | 2026.9.3 | 기업 대상 단계적 공개로 시작, 강화된 사이버 보호 장치 |
| GPT-6 Sol·Luna | 2026.10 | ChatGPT 유료 등급은 Sol, 무료 등급은 Luna |

몇 가지 흐름이 보입니다.

1. **사전학습 재시작** — 일부 보도는 GPT-5.5를 "GPT-4.5 이후 처음 완전히 새로 학습한 베이스 모델"로 전했으나, OpenAI가 베이스 모델 계보를 기술적으로 공개한 것은 아니므로 이 책은 이를 확정 사실로 다루지 않습니다.
2. **토큰 효율** — 공식 발표가 "정답률"만큼 "같은 과제를 끝내는 데 쓴 토큰 수"를 강조합니다. 추론 모델 시대의 비용은 추론 길이가 좌우하기 때문입니다.
3. **안전 게이팅의 제도화** — 대비 프레임워크(Preparedness Framework)의 "High" 판정, 신뢰 파트너 사전 접근, 정부 평가 후 공개 등 출시 절차 자체가 모델 발표의 일부가 됐습니다(60·66장).

> 📝 **논문 노트 — 왜 OpenAI는 더 이상 논문을 쓰지 않는가**
> GPT-3까지는 학회 논문(NeurIPS 2020 최우수 논문)이었고, GPT-4부터는 "기술보고서 + 시스템 카드"가 되었습니다. 시스템 카드는 모델의 능력보다 **위험 평가 결과**(생물·사이버·설득·자율성)와 완화 조치를 주로 다룹니다. 연구자에게는 아쉽지만, 출시 전 위험 평가를 공개 문서로 남기는 관행을 정착시켰다는 의미도 있습니다.

## 44.7 OpenAI가 남긴 기법들 🟡

연대기를 기법 중심으로 다시 정리하면 다음과 같습니다.

| 기법 | 최초/대표 문헌 | 이 책의 장 |
|---|---|---|
| 디코더 전용 생성적 사전학습 | [Radford 2018] | 21장 |
| 제로샷·퓨샷 문맥 내 학습 | [Radford 2019], [Brown 2020] | 22장 |
| 스케일링 법칙 | [Kaplan 2020] | 25장 |
| CLIP(대조 이미지-텍스트 사전학습) | [Radford 2021] | 53장 |
| DALL·E, 확산 기반 이미지 생성 | [Ramesh 2021], [Ramesh 2022] | 54장 |
| Whisper(68만 시간 약지도 음성인식) | [Radford 2022] | 56장 |
| RLHF·InstructGPT | [Ouyang 2022] | 39장 |
| 과정 보상 모델(PRM800K) | [Lightman 2023] | 41장 |
| 추론 모델(test-time compute) | [OpenAI 2024b] | 41장 |
| 약한 감독자로 강한 모델 정렬 | [Burns 2023] | 59장 |

특히 「Let's Verify Step by Step」[Lightman 2023]은 수학 풀이의 **각 단계**에 사람이 정·오 라벨을 붙인 80만 개 데이터(PRM800K)로 과정 보상 모델을 학습해, 최종 답만 보는 결과 보상보다 우수함을 보였습니다. o-시리즈의 내부 방법은 공개되지 않았지만, 이 논문은 추론 RL 연구에서 가장 많이 인용되는 출발점입니다.

## 44.8 연구자를 위한 관찰: 공개 정보의 경계 🔴

OpenAI의 2023년 이후 모델을 연구할 때는 다음을 구분해야 합니다.

- **1차 공개 정보** — 시스템 카드의 평가 수치, 모델 카드(gpt-oss), API 문서의 문맥 길이·가격.
- **간접 추론** — API 지연·가격으로부터 모델 크기를 역산하는 시도. 추정일 뿐이다.
- **유출·소문** — "GPT-4는 1.8조 파라미터 MoE" 같은 주장. 공식 확인된 적 없다. 이 책은 인용하지 않는다.

gpt-oss는 이 경계를 넘을 수 있는 유일한 창입니다. 모델 카드에 따르면 사전학습은 STEM·코딩·일반 지식 중심의 텍스트 데이터(수조 토큰 규모)로 했고, 이후 o3와 유사한 방식의 CoT 강화학습으로 후처리했다고 밝힙니다. 따라서 "OpenAI 추론 모델의 대략적 구조"를 실험하려면 gpt-oss-20b를 직접 내려받아 harmony 형식과 추론 강도 설정을 살펴보는 것이 가장 정직한 방법입니다. 아래는 실행 예시입니다(약 13GB 다운로드, 16GB 이상 메모리 필요 — 이 책의 실습 환경에서는 실행하지 않았습니다).

```python
# gpt-oss-20b 로드 예 (실행하지 않음: 대용량 다운로드)
from transformers import pipeline
pipe = pipeline("text-generation", model="openai/gpt-oss-20b",
                torch_dtype="auto", device_map="auto")
msgs = [{"role": "system", "content": "Reasoning: low"},
        {"role": "user", "content": "스케일링 법칙을 한 문장으로 설명해 줘."}]
print(pipe(msgs, max_new_tokens=200)[0]["generated_text"][-1])
```

> 🛡 **안전·보안 박스 — 공개 수준의 스펙트럼**
>
> - OpenAI는 GPT-2 단계적 공개(2019) → API 전용(2020–2025) → gpt-oss 오픈웨이트(2025)로 공개 수준을 오갔습니다. 오픈웨이트는 한 번 공개하면 회수할 수 없으므로, **적대적 미세조정 후 위험 역량 평가**를 출시 조건으로 삼았습니다.
> - 시스템 카드의 "High" 판정은 모델이 위험하다는 선언이 아니라, 해당 수준의 **보호 장치를 의무로 적용했다**는 뜻입니다. 사용자는 분류기 차단, 계정 단위 모니터링이 함께 작동한다는 점을 알고 써야 합니다.
> - 원시 사고 사슬을 숨기는 정책은 영업 비밀 보호이자, "사고 사슬을 감시 가능하게 남겨 두기 위한" 안전 선택이라고 설명되었습니다(59·61장).

## 정리

- GPT-1→3은 디코더 사전학습·문맥 내 학습·스케일링 법칙의 역사이며, 파라미터는 117M→175B로 커졌다.
- InstructGPT가 SFT→RM→PPO의 RLHF 3단계를 정립했고, ChatGPT는 이를 대화형 제품으로 만들었다.
- GPT-4부터 크기·데이터·아키텍처는 공개되지 않는다. 시스템 카드가 위험 평가 중심 문서가 됐다.
- o1(2024.9)은 강화학습으로 긴 사고를 학습하는 추론 모델 패러다임을 열었고, o3는 도구 사용을 추론에 통합했다.
- GPT-5는 빠른 모델·추론 모델·라우터의 시스템이며, gpt-oss(117B/21B MoE, Apache 2.0)는 6년 만의 오픈웨이트다.
- 2026년에는 GPT-5.5(4월), GPT-5.6(6–7월), GPT-6(9월)이 이어졌고, 정부·파트너 사전 평가가 출시 절차의 일부가 됐다.

## 확인 문제

1. (🟢) GPT-2를 처음에 일부만 공개한 이유는 무엇이었나? 그 결정에 대한 찬반을 한 가지씩 들어 보라.
2. (🟡) InstructGPT의 PPO 목적 함수에서 KL 벌점이 없으면 어떤 일이 생기는가? "보상 해킹"과 연결해 설명하라.
3. (🟡) GPT-5의 라우터 구조가 단일 추론 모델 대비 갖는 장단점을 비용·지연·일관성 측면에서 비교하라.
4. (🟡) gpt-oss-120b의 활성 파라미터 비율(5.1B/117B)을 계산하고, MoE가 추론 비용을 줄이는 원리를 설명하라.
5. (🔴) GPT-4 보고서의 "예측 가능한 스케일링" 실험을 소형 모델로 재현하려면 어떤 실험 설계가 필요한가? (25장 참고)

## 참고문헌

- [Radford 2018] Radford, Narasimhan, Salimans, Sutskever. *Improving Language Understanding by Generative Pre-Training.* OpenAI.
- [Radford 2019] Radford et al. *Language Models are Unsupervised Multitask Learners.* OpenAI.
- [Kaplan 2020] Kaplan et al. *Scaling Laws for Neural Language Models.* arXiv:2001.08361.
- [Brown 2020] Brown et al. *Language Models are Few-Shot Learners.* NeurIPS 2020.
- [Hoffmann 2022] Hoffmann et al. *Training Compute-Optimal Large Language Models.* NeurIPS 2022.
- [Christiano 2017] Christiano et al. *Deep Reinforcement Learning from Human Preferences.* NeurIPS 2017.
- [Stiennon 2020] Stiennon et al. *Learning to Summarize from Human Feedback.* NeurIPS 2020.
- [Chen 2021] Chen et al. *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374.
- [Radford 2021] Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021.
- [Ramesh 2021] Ramesh et al. *Zero-Shot Text-to-Image Generation.* ICML 2021.
- [Ramesh 2022] Ramesh et al. *Hierarchical Text-Conditional Image Generation with CLIP Latents.* arXiv:2204.06125.
- [Radford 2022] Radford et al. *Robust Speech Recognition via Large-Scale Weak Supervision.* ICML 2023.
- [Ouyang 2022] Ouyang et al. *Training Language Models to Follow Instructions with Human Feedback.* NeurIPS 2022.
- [OpenAI 2023] OpenAI. *GPT-4 Technical Report.* arXiv:2303.08774.
- [Lightman 2023] Lightman et al. *Let's Verify Step by Step.* ICLR 2024.
- [Burns 2023] Burns et al. *Weak-to-Strong Generalization.* arXiv:2312.09390.
- [OpenAI 2024a] OpenAI. *GPT-4o System Card.* arXiv:2410.21276.
- [OpenAI 2024b] OpenAI. *Learning to Reason with LLMs* (블로그) 및 *OpenAI o1 System Card.* arXiv:2412.16720.
- [OpenAI 2025a] OpenAI. *gpt-oss-120b & gpt-oss-20b Model Card.* arXiv:2508.10925.
- [OpenAI 2025b] OpenAI. *GPT-5 System Card.* 2025.8.
- [OpenAI 2026] OpenAI. *Introducing GPT-5.5* (2026.4.23), *Previewing GPT-5.6 Sol* (2026.6.26), *GPT-6 for everyone* (2026.10) 공식 블로그.
