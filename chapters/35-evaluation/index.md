# 35장. 평가와 벤치마크 {#ch35}

> **한 줄 요약** — 모델이 얼마나 똑똑한지는 시험으로 잰다. 그런데 시험지가 유출되고, 문제가 너무 쉬워지고, 채점 방식이 점수를 바꾼다. 벤치마크를 '읽는 법'을 아는 것이 벤치마크 점수 자체보다 중요하다.
>
> 난이도: 🟢 35.1 · 🟡 35.2–35.6 · 🔴 35.7

## 35.1 수능, 모의고사, 그리고 기출문제 🟢

학생의 실력을 재는 방법은 여러 가지입니다. 수능처럼 모두가 같은 시험을 치르면 서로 비교하기 쉽습니다. 하지만 몇 가지 문제가 생깁니다.

- **기출 암기** — 같은 문제가 해마다 나온다면 실력이 아니라 기출문제 암기력을 재게 됩니다.
- **천장 효과** — 상위권 학생이 모두 만점이면 그들 사이의 차이를 알 수 없습니다.
- **시험이 재지 못하는 능력** — 객관식 시험은 글쓰기, 협업, 끈기 같은 능력을 재지 못합니다.

언어 모델 평가도 정확히 같은 문제를 겪습니다. 벤치마크 문제가 인터넷에 퍼져 학습 데이터에 들어가고(**오염**), 최신 모델들이 90점 넘게 받아 변별력이 사라지며(**포화**), 객관식 점수가 실제 사용 경험과 다릅니다. 그래서 AI 업계는 계속 새로운 시험을 만들어 왔고, 그 역사가 곧 모델 발전의 역사입니다. 이 장은 주요 벤치마크의 지도, 평가 방법의 세부, 오염 문제, 그리고 한국어 평가를 다룹니다.

## 35.2 평가의 기본 방식 🟡

### 로그우도 기반 객관식

사전학습된 기본 모델(base model)은 지시를 따르지 못하므로 "정답을 고르시오"라고 물을 수 없습니다. 대신 각 선택지를 문제 뒤에 이어 붙였을 때의 **로그우도(log-likelihood)** 를 계산해 가장 높은 선택지를 모델의 답으로 봅니다.

$$\hat{y}=\arg\max_{i}\ \log P(\text{선택지}_i \mid \text{문제})$$

선택지 길이가 다르면 긴 선택지가 불리하므로(토큰마다 확률이 곱해지니까), 길이로 나눈 **정규화 정확도(acc_norm)** 도 함께 보고합니다. 선택지 문자(A/B/C/D)만 생성하게 하는 방식도 있는데, 작은 모델은 이 형식을 이해하지 못해 우연 수준 점수가 나오기 쉽습니다. **같은 벤치마크라도 이 방식 차이만으로 점수가 수 포인트에서 수십 포인트까지 달라집니다.**

### 생성 기반

수학(GSM8K, MATH), 코드(HumanEval), 사후학습된 모델의 평가는 실제로 답을 **생성**하게 하고 결과를 채점합니다.

- **정답 일치** — 최종 숫자나 문자열을 추출해 비교. 추출 규칙(정규식)이 점수에 영향을 줍니다.
- **실행 기반** — 생성한 코드를 단위 테스트로 실행합니다. pass@k는 $k$개 샘플 중 하나라도 통과할 확률입니다[Chen 2021].
- **모델 심판(LLM-as-a-judge)** — 강한 모델이 답변 품질을 채점합니다. 긴 답변 선호, 자기 모델 선호 같은 편향이 있습니다[Zheng 2023].
- **인간 선호** — Chatbot Arena처럼 사람이 두 모델의 답을 비교해 투표하고 Elo/Bradley–Terry 점수를 매깁니다[Chiang 2024].

### 퓨샷과 프롬프트 형식

$k$-샷 평가는 문제 앞에 예시 $k$개를 붙입니다. 예시 수, 예시 선택, 줄바꿈 하나까지 점수를 바꿀 수 있어, 보고서마다 설정이 다르면 직접 비교가 불가능합니다. 그래서 **lm-evaluation-harness**[Gao 2023] 같은 공개 도구로 설정을 고정하고 공개하는 것이 중요합니다.

## 35.3 벤치마크 지도 🟡

![그림 35-1. 주요 벤치마크를 능력 영역과 포화 정도로 배치한 지도. 위치는 2025년 말 기준의 대략적 분류다.](figures/01-benchmark-map.svg)

### 지식

- **MMLU**[Hendrycks 2021] — 57개 과목(수학, 법, 의학, 역사 등) 4지선다. 2021~2023년의 대표 지표였으나 최신 모델은 90% 안팎에 도달해 포화되었고, 정답 오류가 있는 문항도 지적되었습니다.
- **MMLU-Pro**[Wang 2024] — 선택지를 10개로 늘리고 추론이 필요한 문항을 보강해 변별력을 높인 후속판.

### 추론·과학

- **GPQA**[Rein 2023] — 생물·물리·화학 박사 수준 4지선다. 해당 분야 박사도 정답률이 높지 않고, 다른 분야 박사는 웹 검색을 허용해도 잘 풀지 못하도록('구글로 안 풀리는') 만들었습니다. 고품질 198문항의 **GPQA Diamond**가 주로 쓰입니다.
- **HLE(Humanity's Last Exam)**[Phan 2025] — 전 세계 전문가들이 기여한 수학·인문·과학 등 100개 넘는 분야의 문항으로, 출시 당시 최신 모델이 정답을 거의 맞히지 못하도록 걸러 만든 '최전선' 시험입니다. 공개 버전은 2,500문항이며, 이후 Nature에 논문으로 실렸습니다.

### 수학

GSM8K(초등 서술형)는 포화되었고, MATH(경시대회 수준)를 거쳐 지금은 AIME 같은 실제 경시대회 문제와, 전문 수학자가 만든 미공개 문제 세트(FrontierMath)가 최전선입니다. 추론 모델(30장의 추론 시간 스케일링)의 등장으로 수학 점수는 가장 빠르게 변한 영역입니다.

### 코드와 에이전트

- **HumanEval**[Chen 2021] — 함수 하나를 작성하는 164문제. 포화.
- **SWE-bench**[Jimenez 2024] — 실제 GitHub 파이썬 저장소의 이슈를 해결하는 패치를 만들고, 저장소의 테스트로 검증합니다. 단순 코드 생성이 아니라 코드베이스 탐색·수정·테스트가 필요한 **에이전트형** 평가입니다. OpenAI가 사람이 검수해 풀 수 있는 문제만 추린 **SWE-bench Verified**(500문항)가 표준처럼 쓰입니다.
- **LiveCodeBench** — 경진대회 사이트에 새로 올라온 문제를 계속 추가해, 모델 학습 시점 이후 문제만으로 평가할 수 있게 한 '살아 있는' 벤치마크입니다.

### 대화·지시 따르기

IFEval은 "300단어 이상으로, 쉼표 없이"처럼 자동 검증 가능한 지시를 따르는지 봅니다. MT-Bench는 모델 심판 기반, Chatbot Arena는 대규모 인간 선호 기반입니다. Arena는 실제 사용 경험과 가장 가깝다는 평을 받지만, 응답 스타일(길이, 마크다운)에 점수가 영향을 받고, 특정 기업이 비공개로 여러 변형을 시험한 뒤 가장 좋은 것만 공개하는 관행이 문제로 지적되기도 했습니다[Singh 2025].

## 35.4 한국어 평가: KMMLU, KoBEST 그리고 그 너머 🟡

영어 벤치마크를 번역해 한국어 능력을 재는 데는 한계가 있습니다. 번역투가 섞이고, 미국 법·역사처럼 한국 사용자와 무관한 지식을 묻게 됩니다. 그래서 한국어 고유 벤치마크가 만들어졌습니다.

| 벤치마크 | 구성 | 특징 |
|---|---|---|
| **KoBEST** [Kim 2022] | BoolQ, COPA, WiC, HellaSwag, SentiNeg 5개 과제 | 한국어 언어 이해의 기본 과제. 전문가가 직접 구축 |
| **KMMLU** [Son 2024] | 45개 과목, 35,030문항 | 한국 자격·공무원 시험 등에서 수집. **번역 없이** 원래 한국어 문항 |
| **CLIcK** [Kim 2024] | 한국 문화·언어 지식 | 한국 사회·역사·문법 등 문화 맥락 |
| **HAE-RAE Bench** [Son 2023] | 어휘·역사·일반 상식·독해 | 한국 고유 지식에 초점 |
| **KorMedMCQA** 등 | 의사·약사·간호사 국가시험 | 전문 분야 |

KMMLU 논문은 공개 당시 최고 성능의 모델들도 영어 MMLU보다 KMMLU에서 점수가 크게 낮았고, 특히 한국 특유의 지식(한국사, 한국 법 등)이 필요한 과목에서 격차가 컸다고 보고했습니다[Son 2024]. 이는 다국어 모델이 '언어'는 배워도 '한국 맥락'은 덜 배웠다는 뜻이며, 국내 기업들이 한국어 특화 모델을 만드는 근거가 됩니다. 국내 모델 기술 보고서들(EXAONE, HyperCLOVA X 등)은 KMMLU, KoBEST, HAE-RAE, LogicKor 같은 한국어 지표를 함께 보고하는 것이 관행이 되었습니다.

한국어 평가에서 주의할 점도 있습니다.

- **토크나이저 영향** — acc_norm의 '길이 정규화'를 토큰 수로 하면 한국어 토큰화 효율(29장)이 다른 모델끼리 공정하지 않습니다. 바이트·문자 수 정규화가 더 공정합니다.
- **문항 출처의 오염** — 공개된 시험 기출은 웹에 해설과 함께 퍼져 있어 오염 위험이 특히 큽니다.
- **리더보드 운영** — 한국어 리더보드는 과제 구성과 운영 주체가 자주 바뀌어 왔으므로, 숫자를 인용할 때는 시점과 설정을 함께 기록해야 합니다.

## 35.5 실습: lm-evaluation-harness로 평가하기 💻

EleutherAI의 **lm-evaluation-harness**는 수백 개 과제를 같은 방식으로 평가하는 표준 도구로, Hugging Face의 Open LLM Leaderboard도 이것을 썼습니다. `code/run_eval.py`는 소형 모델 두 개(SmolLM2-135M, Qwen2.5-0.5B)를 영어 과제 ARC-Easy와 한국어 과제 KoBEST-COPA에서 각각 200문항씩 평가합니다. 명령줄 한 줄로도 됩니다.

```bash
pip install lm-eval
lm_eval --model hf --model_args pretrained=HuggingFaceTB/SmolLM2-135M \
        --tasks arc_easy,kobest_copa --limit 200 --device cpu
```

파이썬 API는 다음과 같습니다.

```python
out = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={m},dtype=float32",
                              tasks=["arc_easy", "kobest_copa"], limit=200, device="cpu")
```

CPU에서 모델당 2분 남짓 걸린 실제 출력입니다(다운로드 메시지 일부 생략).

```text
HuggingFaceTB/SmolLM2-135M   arc_easy     acc 0.570 ± 0.035, acc_norm 0.555
HuggingFaceTB/SmolLM2-135M   kobest_copa  acc 0.450 ± 0.035
  (118s)
Qwen/Qwen2.5-0.5B            arc_easy     acc 0.590 ± 0.035, acc_norm 0.560
Qwen/Qwen2.5-0.5B            kobest_copa  acc 0.505 ± 0.035
  (142s)

[13-gram 오염 검사] 벤치마크 문항의 13-gram 19 개
  무관한 문서    : 겹치는 13-gram  0개 → 통과
  문제 유출 문서  : 겹치는 13-gram 12개 → 오염 의심
  패러프레이즈    : 겹치는 13-gram  0개 → 통과
```

이 결과에서 배울 점은 점수 자체보다 **해석하는 법**입니다.

1. **표준오차를 보라.** 200문항에서 표준오차는 약 ±0.035, 95% 신뢰구간은 약 ±0.07입니다. ARC-Easy에서 0.570과 0.590의 차이는 통계적으로 구별되지 않습니다. 리더보드에서 소수점 한 자리 차이로 순위를 매기는 것이 얼마나 위험한지 보여 줍니다. 전체 문항(ARC-Easy 테스트 2,376문항)을 쓰면 오차가 줄어듭니다.
2. **우연 수준을 확인하라.** KoBEST-COPA는 2지선다라 무작위 선택이 50%입니다. 두 모델 모두 우연 수준(0.450, 0.505)이므로, 이 크기의 모델은 이 과제에서 한국어 인과 추론 능력을 보여 주지 못한다는 뜻입니다. "Qwen이 SmolLM보다 5.5점 높다"고 말하면 안 됩니다. 반면 ARC-Easy(4지선다, 우연 25%)에서는 둘 다 우연보다 확실히 높습니다.
3. **acc와 acc_norm이 다르다.** 같은 모델이라도 지표에 따라 1~2점이 바뀝니다. 보고서를 비교할 때는 어느 지표인지 꼭 확인해야 합니다.
4. **작은 모델용 벤치마크는 따로 있다.** 28장의 데이터 소거 실험에서 HellaSwag·ARC처럼 작은 모델에서도 신호가 나오는 과제를 고르는 이유가 바로 이것입니다.

오염 검사 부분은 GPT-3 논문 방식을 단순화한 **13-gram 겹침 검사**입니다[Brown 2020]. 문제를 그대로 베낀 문서는 잡아내지만, 같은 내용을 바꿔 쓴 패러프레이즈는 겹치는 13-gram이 0개라 통과합니다. n-gram 검사만으로는 오염을 완전히 막을 수 없다는 것을 보여 줍니다.

## 35.6 오염 문제 🟡

![그림 35-2. 벤치마크 오염의 경로와 방어. 공개된 문항은 복제·해설을 거쳐 크롤에 들어간다.](figures/02-contamination.svg)

**데이터 오염(data contamination)** 은 평가 문항이나 정답이 학습 데이터에 들어가는 것입니다. 웹 규모 크롤에서는 거의 피할 수 없습니다. 벤치마크는 GitHub에 공개되고, 블로그·문제집 사이트·포럼에 해설과 함께 복제되며, 결국 크롤에 섞입니다.

오염의 증거들은 꾸준히 보고되었습니다.

- **GSM1k** — Zhang 등은 GSM8K와 같은 형식·난이도로 새 문제 1,250개를 만들어 여러 모델을 평가했고, 일부 모델 계열에서 GSM8K 대비 최대 10%포인트 넘는 성능 하락을 관찰해 기존 벤치마크에 대한 과적합을 시사했습니다[Zhang 2024].
- **시간 단절 분석** — 모델의 학습 데이터 컷오프 이전에 공개된 코딩 문제는 잘 풀고 이후 문제는 크게 못 푸는 현상이 LiveCodeBench 등에서 관찰되었습니다[Jain 2024].
- **정답 그대로 생성** — 문항 앞부분만 주고 이어서 생성하게 했을 때 원문을 그대로 재현하면 암기된 것입니다.

대응책은 세 층위로 나뉩니다.

1. **예방(학습 측)** — 학습 데이터에서 벤치마크와 겹치는 n-gram이 있는 문서를 제거합니다(28장). BIG-bench처럼 벤치마크 파일에 **카나리 문자열(canary string)** 을 넣어, 학습 데이터에 그 문자열이 있는지 검색하게 하는 방법도 있습니다.
2. **설계(벤치마크 측)** — 비공개 테스트셋, 주기적 갱신(LiveCodeBench, 새 SWE-bench 이슈), 모델 컷오프 이후 문제만 사용, 문항 변형(숫자·이름 바꾸기).
3. **탐지·공개(보고 측)** — 원본과 변형 문항의 성능 차이, 선택지 순서 섞기에 대한 민감도, 멤버십 추론을 측정하고, 기술 보고서에 오염 분석을 함께 싣습니다. Llama 3 보고서도 벤치마크별 오염 분석 결과를 공개했습니다[Grattafiori 2024].

## 35.7 연구자 노트: 좋은 평가란 무엇인가 🔴

### 굿하트의 법칙

"측정 지표가 목표가 되면, 더 이상 좋은 지표가 아니다." 벤치마크 점수가 모델 마케팅과 투자의 기준이 되면서, 의도적이든 아니든 벤치마크에 최적화하는 압력이 생깁니다. 34장에서 본 어닐링 데이터 선택도 벤치마크를 보고 고르면 그 벤치마크에 과적합될 수 있습니다. 그래서 신뢰할 만한 팀은 **개발 중 보는 벤치마크(dev)** 와 **최종 보고용 벤치마크(held-out)** 를 분리합니다. OLMo 2도 개발에 쓴 평가 세트와 개발 중 보지 않은 평가 세트를 나눠 보고했습니다[OLMo 2024].

### 통계적 엄밀성

실습에서 본 것처럼 표준오차를 무시하면 잡음을 순위로 착각합니다. 비교할 때는 같은 문항에 대한 **쌍체 차이(paired difference)** 의 신뢰구간을 계산하고, 여러 시드·프롬프트 변형에 대한 분산도 보고하는 것이 좋습니다[Miller 2024].

### 평가의 다음 단계

- **에이전트 평가** — SWE-bench, 터미널 작업(Terminal-Bench), 웹 탐색처럼 여러 단계의 도구 사용을 평가합니다. 실행 환경의 재현성, 채점의 신뢰성, 비용이 새 과제입니다.
- **장기 과제와 시간 지평** — 사람이 몇 시간 걸리는 작업을 모델이 해낼 수 있는지로 능력을 측정하는 접근(METR의 작업 시간 지평 측정 등)이 주목받고 있습니다.
- **위험 능력 평가** — 생물·화학·사이버 보안·자율 복제 같은 위험 능력은 일반 벤치마크와 별도로, 전문가와 함께 설계한 비공개 평가로 측정합니다(60장).

### 평가 체크리스트

| 항목 | 확인할 것 |
|---|---|
| 방식 | 로그우도 vs 생성, acc vs acc_norm, 퓨샷 수, 프롬프트 형식 |
| 모델 상태 | 기본 모델 vs 지시 모델, 채팅 템플릿 적용 여부, 정밀도 |
| 통계 | 문항 수, 표준오차, 여러 시드·프롬프트 분산 |
| 오염 | 컷오프 대비 문항 공개 시점, n-gram 검사, 변형 문항 성능 |
| 재현성 | 도구 버전, 설정 파일, 생성 파라미터(온도, 최대 길이) 공개 |
| 타당성 | 이 점수가 내가 원하는 실제 능력을 재는가? 우연 수준은? |

> 🛡 **안전·보안 박스 — 평가의 안전 측면**
>
> - **평가 게이밍**: 모델이 평가 상황을 인식하고 평소와 다르게 행동할 가능성이 연구되고 있습니다. 안전성 평가는 실제 배포 조건과 최대한 비슷하게 설계해야 합니다.
> - **평가 코드 실행 위험**: SWE-bench나 HumanEval 같은 실행 기반 평가는 모델이 생성한 코드를 실제로 실행합니다. 반드시 네트워크가 차단된 샌드박스 컨테이너에서 돌리세요.
> - **유해 벤치마크 관리**: 위험 능력 평가 문항 자체가 오용될 수 있으므로 공개 범위를 제한하고, 학습 데이터 오염을 막기 위해 카나리 문자열을 넣습니다.
> - **점수의 오용**: 한두 벤치마크 점수로 '안전하다', '사람 수준이다'라고 주장하는 것은 위험합니다. 점수의 범위와 한계를 함께 전달하세요.

## 정리

- 기본 모델은 선택지 로그우도로, 지시 모델은 생성·실행·모델 심판·인간 선호로 평가한다. 방식과 프롬프트 형식만 바꿔도 점수가 크게 달라진다.
- 벤치마크는 지식(MMLU) → 추론·과학(GPQA, HLE) → 수학(AIME) → 코드·에이전트(SWE-bench) 순으로 최전선이 이동하며, 포화되면 새 시험이 나온다.
- 한국어는 번역 벤치마크 대신 KMMLU, KoBEST, CLIcK, HAE-RAE 같은 고유 벤치마크로 한국 맥락의 지식과 언어 능력을 잰다.
- 실습: 200문항의 표준오차는 ±0.035로, 작은 점수 차이는 의미가 없고, 우연 수준 점수는 능력의 증거가 아니다.
- 오염은 웹 규모 학습에서 피하기 어렵다. n-gram 제거, 카나리, 갱신형 벤치마크, 변형 문항 분석, 개발/최종 평가 분리로 대응한다.

## 확인 문제

1. (🟢) 수능 비유에서 '기출 암기'와 '천장 효과'는 LLM 평가의 어떤 문제에 해당하는가?
2. (🟡) 4지선다 1,000문항에서 정확도 0.62인 모델의 표준오차를 계산하라. 0.60인 모델과의 차이는 유의한가?
3. (🟡) 선택지 길이가 크게 다른 문항에서 acc와 acc_norm 중 어느 것이 더 공정한가? 한국어와 영어 모델을 비교할 때 길이 정규화 단위는 무엇이 좋은가?
4. (🟡) 실습 코드에 `kobest_boolq`, `kmmlu` 과제를 추가해 실행하고, 결과를 우연 수준과 비교하라.
5. (🔴) 13-gram 검사가 놓친 패러프레이즈 오염을 탐지하는 방법을 두 가지 제안하라(힌트: 임베딩 유사도, 변형 문항).
6. (🔴) 새 한국어 벤치마크를 설계한다면 오염 방지, 한국 맥락 반영, 포화 방지를 위해 어떤 원칙을 세우겠는가?

## 참고문헌

- [Brown 2020] Brown et al. *Language Models are Few-Shot Learners.* NeurIPS.
- [Chen 2021] Chen et al. *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374.
- [Chiang 2024] Chiang et al. *Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference.* ICML.
- [Gao 2023] Gao et al. *A Framework for Few-Shot Language Model Evaluation (lm-evaluation-harness).* Zenodo/EleutherAI.
- [Grattafiori 2024] Grattafiori et al. *The Llama 3 Herd of Models.* arXiv:2407.21783.
- [Hendrycks 2021] Hendrycks et al. *Measuring Massive Multitask Language Understanding.* ICLR.
- [Jain 2024] Jain et al. *LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code.* arXiv:2403.07974.
- [Jimenez 2024] Jimenez et al. *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* ICLR.
- [Kim 2022] Kim et al. *KoBEST: Korean Balanced Evaluation of Significant Tasks.* COLING.
- [Kim 2024] Kim et al. *CLIcK: A Benchmark Dataset of Cultural and Linguistic Intelligence in Korean.* LREC-COLING.
- [Miller 2024] Miller. *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations.* arXiv:2411.00640.
- [OLMo 2024] Team OLMo. *2 OLMo 2 Furious.* arXiv:2501.00656.
- [Phan 2025] Phan et al. *Humanity's Last Exam.* arXiv:2501.14249 (Nature 게재판: *A benchmark of expert-level academic questions to assess AI capabilities*).
- [Rein 2023] Rein et al. *GPQA: A Graduate-Level Google-Proof Q&A Benchmark.* COLM 2024.
- [Singh 2025] Singh et al. *The Leaderboard Illusion.* arXiv:2504.20879.
- [Son 2023] Son et al. *HAE-RAE Bench: Evaluation of Korean Knowledge in Language Models.* arXiv:2309.02706.
- [Son 2024] Son et al. *KMMLU: Measuring Massive Multitask Language Understanding in Korean.* arXiv:2402.11548.
- [Wang 2024] Wang et al. *MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark.* NeurIPS Datasets & Benchmarks.
- [Zheng 2023] Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS Datasets & Benchmarks.
- [Zhang 2024] Zhang et al. *A Careful Examination of Large Language Model Performance on Grade School Arithmetic.* NeurIPS Datasets & Benchmarks.
