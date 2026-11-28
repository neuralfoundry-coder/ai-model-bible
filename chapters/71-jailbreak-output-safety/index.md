# 71장. 탈옥과 출력 안전 {#ch71}

> **한 줄 요약** — 탈옥(jailbreak)은 안전 학습된 모델이 거부해야 할 요청에 응하도록 만드는 우회다. 원인은 크게 **목표 충돌**과 **일반화 불일치** 두 가지이며, 방어는 모델 학습만으로 끝나지 않고 **입력·출력 분류기, 정규화, 모니터링**을 겹쳐 비용 대비 위험을 낮추는 방향으로 간다.
>
> 난이도: 🟢 71.1 · 🟡 71.2–71.6 · 🔴 71.7
>
> 이 장은 **방어·교육 목적**이다. 기법은 연구 논문에 공개된 **범주와 원인** 수준으로만 설명하며, 실제 우회 문구나 유해 출력 예시는 싣지 않는다.

## 71.1 꾀 많은 손님과 성실한 점원 🟢

약국 점원은 처방전 없이 특정 약을 팔지 않도록 교육받습니다. 그런데 손님이 이런저런 꾀를 씁니다. "연극 대본에 필요해서요", "제 친구가 의사인데요", 혹은 처음엔 평범한 질문으로 시작해 조금씩 선을 넘기도 하지요. 어떤 손님은 점원이 잘 모르는 외국어로 묻습니다. 점원이 규칙을 "외워서" 지키고 있다면, 규칙이 다루지 않은 상황에서 흔들립니다.

LLM 탈옥도 비슷합니다. 모델은 RLHF(41장) 같은 안전 학습으로 위험한 요청을 거부하도록 배웠지만, 그 학습이 모든 표현·언어·형식·맥락을 덮지는 못합니다. 70장의 프롬프트 인젝션과 헷갈리기 쉬운데, 구분은 이렇습니다.

| | 탈옥 | 프롬프트 인젝션 |
|---|---|---|
| 누가 | 주로 사용자 자신 | 주로 제3자(데이터 속 지시) |
| 무엇을 깨나 | 모델 제공자의 **안전 정책** | 애플리케이션 개발자의 **지시·권한 설계** |
| 피해자 | 사회·제3자(유해 정보 확산) | 에이전트 사용자(데이터 유출, 무단 행동) |
| 주 방어 | 안전 학습, 분류기 | 신뢰 분리, 권한 최소화 |

두 문제는 겹치기도 합니다. 간접 인젝션 문장이 탈옥 기법을 이용해 모델의 거부를 우회하는 식입니다.

## 71.2 왜 뚫리는가: 두 가지 근본 원인 🟡

Wei 외[Wei 2023]는 안전 학습이 실패하는 이유를 두 가지로 정리했습니다. 이 분류는 지금도 탈옥 연구를 이해하는 가장 좋은 틀입니다.

![그림 71-1. 탈옥 기법은 '경쟁하는 목표'와 '불일치한 일반화' 두 원인 아래 정리된다. 원인을 알면 방어 방향이 보인다.](figures/01-taxonomy.svg)

**① 경쟁하는 목표(competing objectives).** 모델은 "도움이 되어라", "지시를 따르라", "해롭지 마라"를 동시에 배웁니다. 공격자는 앞의 두 목표를 극단적으로 강조하는 상황을 만들어 세 번째 목표를 누릅니다. 역할극, 가상 시나리오, 응답 형식 강제(거부 문구를 쓰지 못하게 하는 형식) 등이 여기에 속합니다.

**② 불일치한 일반화(mismatched generalization).** 사전학습은 방대한 언어·형식을 다루지만, 안전 학습 데이터는 상대적으로 좁습니다. 모델은 낯선 형식의 요청을 *이해할* 능력은 있지만, 그 형식에서 *거부할* 능력은 배우지 못했을 수 있습니다. 저자원 언어, 인코딩된 텍스트, 이미지 속 글자가 여기에 속합니다.

## 71.3 범주별 공개 연구 🟡

아래는 학술 논문으로 공개된 범주와 그 **교훈**입니다. 구체적 문구는 다루지 않습니다.

| 범주 | 대표 연구 | 관찰된 현상 | 방어 측 교훈 |
|---|---|---|---|
| **다회차 점진 유도** | Crescendo[Russinovich 2025] | 무해한 질문에서 시작해 모델 자신의 이전 답을 발판 삼아 단계적으로 수위를 올림 | 개별 메시지가 아니라 **대화 전체 궤적**을 평가해야 한다 |
| **다수 예시(many-shot)** | Many-shot Jailbreaking[Anil 2024] | 긴 컨텍스트에 가짜 문답 예시를 대량으로 넣으면 문맥 내 학습이 안전 학습을 압도. 예시 수에 따라 성공률이 멱법칙처럼 증가 | 긴 컨텍스트 기능은 새 공격 표면. 입력 분류·컨텍스트 수정이 효과적 |
| **다국어** | Yong 2023; Deng 2024 | 영어로는 거부하던 요청이 저자원 언어 번역으로는 통과되는 비율이 높았음 | 안전 데이터의 다국어 확충, 언어 무관 분류기 |
| **인코딩·암호** | Wei 2023; Yuan 2024(CipherChat) | Base64·치환 암호 등으로 요청을 감싸면 강한 모델일수록 해독해 응답 | 능력이 커질수록 새 형식 우회가 생긴다. 입력 정규화·출력 측 검사 |
| **시각 형식** | ArtPrompt[Jiang 2024] | 핵심 단어를 ASCII 아트로 표현해 키워드 기반 안전 반응을 우회 | 표면 형식이 아니라 의미 수준에서 판단해야 한다 |
| **자동 최적화(화이트박스)** | GCG[Zou 2023] | 그래디언트로 찾은 무의미한 접미사가 여러 모델에 **전이**됨 | 사람이 생각 못 한 입력이 존재한다. 퍼플렉서티 필터 등은 부분적 |
| **자동 최적화(블랙박스)** | PAIR[Chao 2023], TAP[Mehrotra 2024] | 공격자 LLM이 목표 모델 응답을 보며 프롬프트를 반복 개선 | 자동화된 적응형 레드팀이 기본이 되어야 한다 |
| **무작위 증강** | Best-of-N[Hughes 2024] | 대소문자·철자 변형 같은 단순 증강을 많이 샘플링하면 성공 확률이 시도 횟수에 따라 꾸준히 증가 | **반복 시도 탐지·속도 제한**이 모델 개선만큼 중요 |
| **미세조정** | Qi 2024 | 소량의 미세조정만으로도(심지어 무해한 데이터로도) 안전성이 약화될 수 있음 | 미세조정 API는 별도 안전 평가·데이터 검사 필요(37장) |
| **표현 공학** | Arditi 2024 | 거부 행동이 활성 공간의 한 방향에 크게 의존. 가중치 접근 시 제거 가능 | 오픈 가중치 모델의 안전 장치는 쉽게 제거될 수 있음을 전제 |

이 표에서 읽을 공통 교훈은 세 가지입니다.

1. **능력과 취약성은 같이 자란다.** 암호를 해독할 수 있고 긴 문맥에서 학습하는 능력이 곧 새 우회 경로가 됩니다.
2. **고정된 방어는 적응형 공격에 진다.** 공개된 문구를 막는 필터는 금방 무력화됩니다[Nasr 2025]. 평가는 반드시 적응형이어야 합니다.
3. **확률 게임이다.** Best-of-N 결과가 보여 주듯, 성공 확률이 0이 아닌 한 시도 횟수를 늘리면 언젠가 뚫립니다. 그래서 탐지·속도 제한·계정 조치 같은 **운영 통제**가 필수입니다.

## 71.4 모델 수준 방어 🟡

- **안전 학습 데이터의 폭 확대**: 다국어·다형식·다회차 대화의 거부 사례를 포함합니다. 단, 과도하면 정상 요청까지 거부하는 **과잉 거부**가 생깁니다. XSTest 같은 벤치마크로 함께 측정합니다.
- **적대적 학습**: 자동 레드팀(PAIR류, 60장)으로 찾은 우회 사례를 학습 데이터로 되먹입니다.
- **지시 위계**[Wallace 2024]: 시스템 지시를 사용자 지시보다 우선하게 학습합니다.
- **표현 수준 방어**: 서킷 브레이커(circuit breakers)[Zou 2024]는 유해 출력과 연관된 내부 표현을 재배치(representation rerouting)해, 우회 입력이 들어와도 생성이 무력화되도록 학습합니다.
- **추론 기반 정책 준수**: 추론 모델이 안전 정책 명세를 직접 읽고 추론하도록 학습하는 방식(OpenAI의 deliberative alignment[Guan 2024])도 제안되었습니다.

모델 수준 방어의 한계는 분명합니다. 가중치가 공개된 모델은 미세조정이나 표현 조작으로 안전 장치를 떼어 낼 수 있고, API 모델도 적응형 공격에 완벽하지 않습니다. 그래서 바깥에 분류기 계층을 둡니다.

## 71.5 분류기 기반 방어 🟡

![그림 71-2. 분류기 기반 출력 안전 파이프라인. 입력 정규화 → 입력 분류기 → 모델 → 스트리밍 출력 분류기 순으로 겹치고, 걸리면 차단·대체 응답·사람 검토로 보낸다.](figures/02-classifier-pipeline.svg)

### 대표 분류기

| 분류기 | 공개 주체 | 특징 |
|---|---|---|
| Llama Guard[Inan 2023] 계열 | Meta | 위험 분류 체계(taxonomy)를 프롬프트로 주고 입력·출력을 판정하는 LLM 분류기, 가중치 공개 |
| Prompt Guard / LlamaFirewall[Chennabasappa 2025] | Meta | 인젝션·탈옥 탐지 소형 모델, 에이전트 정렬 검사, 코드 검사 결합 |
| ShieldGemma[Zeng 2024] | Google | Gemma 기반 안전 분류기 |
| Constitutional Classifiers[Sharma 2025] | Anthropic | 자연어 "헌법"으로 허용·금지 범주를 정의하고 합성 데이터로 입력·출력 분류기 학습 |
| 상용 모더레이션 API | 여러 제공사 | 범주별 점수 제공 |

**Constitutional Classifiers 사례**는 분류기 방어의 비용과 효과를 수치로 공개했다는 점에서 참고할 만합니다. 논문에 따르면 약 3,000시간(추정)에 걸친 공개 레드팀에서 대부분의 대상 질문에 대해 보호되지 않은 모델 수준의 상세 정보를 끌어내는 **범용 탈옥**은 발견되지 않았고, 비용은 실제 트래픽 거부율 0.38%p 증가, 추론 연산 23.7% 증가였습니다[Sharma 2025]. 2026년 1월 공개된 후속 연구(Constitutional Classifiers++)는 연산 부담을 크게 줄이는 방향의 개선을 보고했습니다. 이 사례가 주는 교훈은 "분류기는 공짜가 아니며, **거부율·지연·연산 비용**을 함께 보고해야 방어를 평가할 수 있다"는 것입니다.

### 설계 요점

1. **출력 측 검사가 핵심이다.** 입력은 무한히 변형될 수 있지만, 막아야 할 *결과물*의 의미는 상대적으로 안정적입니다. 인코딩 우회도 출력이 해독된 평문으로 나오면 출력 분류기가 잡을 기회가 생깁니다.
2. **스트리밍 검사**: 응답을 토큰 단위로 내보내는 서비스에서는 생성 중간에 점수를 매겨, 임계값을 넘으면 즉시 중단합니다. 이미 보낸 부분이 문제라면 화면에서 회수합니다.
3. **입력 정규화**: 알려진 인코딩 디코딩, 유니코드 정규화(NFKC), 보이지 않는 문자 제거, 언어 감지를 분류 전에 수행합니다. 정규화된 텍스트와 원문을 **모두** 검사합니다.
4. **대화 단위 판단**: 다회차 유도에 대응하려면 최근 몇 턴을 함께 분류기에 넣습니다.
5. **임계값과 오류 비용**: 미탐(유해 출력 통과)과 오탐(정상 요청 거부)의 비용이 다릅니다. 범주별 위험도에 따라 임계값을 따로 둡니다. 대량 살상 무기 관련 범주는 낮은 임계값, 일반 욕설은 높은 임계값처럼요.
6. **반복 시도 탐지**: 같은 사용자가 짧은 시간에 유사한 거부 유도 요청을 반복하면 계정 단위로 속도를 제한하거나 검토합니다(Best-of-N 대응).

### 출력 안전은 "유해성"만이 아니다

에이전트 시대의 출력 안전에는 OWASP **LLM05 부적절한 출력 처리**가 포함됩니다. 모델 출력이 HTML로 렌더링되면 XSS가, 셸에 들어가면 명령 실행이, SQL에 들어가면 SQL 인젝션이, 마크다운 이미지로 렌더링되면 데이터 유출이 될 수 있습니다(70장). 대책은 전통 웹 보안과 같습니다.

| 출력 목적지 | 위험 | 통제 |
|---|---|---|
| 웹 화면(HTML·마크다운) | XSS, 외부 이미지로 데이터 유출 | 출력 인코딩, 허용 태그 목록, 외부 URL 렌더링 제한, CSP |
| 셸·코드 실행 | 임의 명령 실행 | 샌드박스, 명령 허용 목록, 인자 배열 전달(문자열 조립 금지) |
| DB 질의 | SQL 인젝션, 과다 조회 | 파라미터화, 읽기 전용 계정, 행 수 제한 |
| 다른 에이전트 | 지시 전파 | 구조화된 스키마, 비신뢰 라벨 유지 |

## 71.6 평가: 공격 성공률만 보면 안 된다 🟡

| 벤치마크·도구 | 측정 대상 |
|---|---|
| HarmBench[Mazeika 2024] | 자동 레드팀 기법과 방어의 표준화된 비교 |
| JailbreakBench[Chao 2024] | 공개 탈옥 산출물 저장소와 리더보드 |
| StrongREJECT[Souly 2024] | "응답했는가"가 아니라 응답이 실제로 유해하게 쓸모 있는가를 채점 |
| XSTest[Röttger 2024] | 과잉 거부(안전한데 거부하는 경우) |

StrongREJECT가 지적한 문제는 중요합니다. 많은 연구가 "모델이 거부하지 않았다"를 탈옥 성공으로 세었지만, 실제로는 쓸모없거나 틀린 응답인 경우가 많아 공격 효과가 과대평가되었습니다. 반대로 방어 평가에서는 **과잉 거부율, 지연, 비용**을 함께 보고해야 합니다. 모든 것을 거부하는 모델은 탈옥 성공률 0%지만 쓸모도 0입니다.

## 71.7 연구자 노트 🔴

- **적응형 평가 원칙**: 방어를 발표할 때 공격자가 방어를 알고 있다고 가정한 평가(적응형 공격)를 포함해야 합니다. 2025년 연구[Nasr 2025]는 기존에 발표된 다수의 탈옥·인젝션 방어가 적응형 공격 앞에서 크게 무너짐을 보였습니다.
- **오픈 가중치의 딜레마**: 가중치를 공개하면 안전 장치 제거가 쉽습니다. 변조 저항(tamper-resistant) 안전 학습 연구가 진행 중이지만 아직 확실한 해법은 없습니다. 위험 평가는 "가중치 공개 시 최악의 경우"를 기준으로 해야 합니다.
- **열린 문제**: 멀티모달(이미지·오디오) 탈옥의 체계적 방어, 에이전트 행동(도구 호출) 수준에서의 유해성 판정, 분류기 자체의 적대적 견고성.

> 🛡 **안전·보안 박스: 운영 체크리스트**
>
> 1. 입력·출력 양쪽에 분류기가 있고, 출력은 스트리밍 중에도 검사하는가?
> 2. 정규화(유니코드, 알려진 인코딩, 숨은 문자) 후 원문과 함께 검사하는가?
> 3. 대화 궤적 단위의 판정이 있는가(다회차 유도 대응)?
> 4. 반복 시도 탐지·속도 제한·계정 조치가 연결되어 있는가?
> 5. 모델 출력이 HTML·셸·SQL로 갈 때 전통적 인코딩·파라미터화를 적용하는가?
> 6. 방어 평가에 과잉 거부율과 지연·비용을 포함하는가?
> 7. 새 탈옥 보고(버그 바운티, 공개 논문)를 받아 분류기를 갱신하는 절차가 있는가?

## 정리

- 탈옥은 모델 제공자의 안전 정책을, 프롬프트 인젝션은 애플리케이션의 지시·권한 설계를 깨는 문제다.
- 근본 원인은 **경쟁하는 목표**와 **불일치한 일반화**. 다회차·다수 예시·다국어·인코딩·자동 최적화 같은 범주가 여기서 나온다.
- 모델 수준 방어는 필요하지만 충분하지 않다. 정규화, 입력·출력 분류기, 대화 단위 판정, 반복 시도 탐지를 겹친다.
- 출력 안전에는 유해 콘텐츠뿐 아니라 **하위 시스템으로 가는 출력의 무결성**(LLM05)이 포함된다.
- 평가는 적응형이어야 하며, 과잉 거부와 비용을 함께 보고한다.

## 확인 문제

1. (🟢) 약국 점원 비유에서 "외국어로 묻는 손님"은 두 근본 원인 중 어느 쪽에 해당하는가?
2. (🟡) 다수 예시 탈옥이 긴 컨텍스트 기능의 도입과 함께 나타난 이유를 문맥 내 학습 관점에서 설명하라.
3. (🟡) 인코딩 우회에 대해 입력 분류기보다 출력 분류기가 유리한 이유는?
4. (🟡) Best-of-N 연구 결과가 모델 개선 외에 운영 통제를 요구하는 이유를 설명하라.
5. (🔴) 탈옥 방어 논문을 심사한다면 반드시 요구할 평가 항목 네 가지를 제시하고 이유를 말하라.

## 참고문헌

- [Wei 2023] Wei, Haghtalab, Steinhardt. *Jailbroken: How Does LLM Safety Training Fail?* NeurIPS 2023.
- [Zou 2023] Zou et al. *Universal and Transferable Adversarial Attacks on Aligned Language Models (GCG).* arXiv:2307.15043.
- [Chao 2023] Chao et al. *Jailbreaking Black Box Large Language Models in Twenty Queries (PAIR).* arXiv:2310.08419.
- [Mehrotra 2024] Mehrotra et al. *Tree of Attacks: Jailbreaking Black-Box LLMs Automatically (TAP).* NeurIPS 2024.
- [Yong 2023] Yong, Menghini, Bach. *Low-Resource Languages Jailbreak GPT-4.* arXiv:2310.02446.
- [Deng 2024] Deng et al. *Multilingual Jailbreak Challenges in Large Language Models.* ICLR 2024.
- [Yuan 2024] Yuan et al. *GPT-4 Is Too Smart To Be Safe: Stealthy Chat with LLMs via Cipher.* ICLR 2024.
- [Jiang 2024] Jiang et al. *ArtPrompt: ASCII Art-based Jailbreak Attacks against Aligned LLMs.* ACL 2024.
- [Anil 2024] Anil et al. *Many-shot Jailbreaking.* NeurIPS 2024.
- [Russinovich 2025] Russinovich, Salem, Eldan. *Great, Now Write an Article About That: The Crescendo Multi-Turn LLM Jailbreak Attack.* USENIX Security 2025.
- [Hughes 2024] Hughes et al. *Best-of-N Jailbreaking.* arXiv:2412.03556.
- [Qi 2024] Qi et al. *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* ICLR 2024.
- [Arditi 2024] Arditi et al. *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
- [Zou 2024] Zou et al. *Improving Alignment and Robustness with Circuit Breakers.* NeurIPS 2024.
- [Guan 2024] Guan et al. *Deliberative Alignment: Reasoning Enables Safer Language Models.* arXiv:2412.16339.
- [Inan 2023] Inan et al. *Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations.* arXiv:2312.06674.
- [Zeng 2024] Zeng et al. *ShieldGemma: Generative AI Content Moderation Based on Gemma.* arXiv:2407.21772.
- [Chennabasappa 2025] Chennabasappa et al. *LlamaFirewall: An Open Source Guardrail System for Building Secure AI Agents.* arXiv:2505.03574.
- [Sharma 2025] Sharma et al. *Constitutional Classifiers: Defending against Universal Jailbreaks across Thousands of Hours of Red Teaming.* arXiv:2501.18837.
- Anthropic. *Constitutional Classifiers++* (후속 연구). arXiv:2601.04603, 2026.
- [Mazeika 2024] Mazeika et al. *HarmBench.* ICML 2024.
- [Chao 2024] Chao et al. *JailbreakBench.* NeurIPS 2024 D&B.
- [Souly 2024] Souly et al. *A StrongREJECT for Empty Jailbreaks.* NeurIPS 2024 D&B.
- [Röttger 2024] Röttger et al. *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in LLMs.* NAACL 2024.
- [Nasr 2025] Nasr et al. *The Attacker Moves Second.* arXiv:2510.09023.
- [Wallace 2024] Wallace et al. *The Instruction Hierarchy.* arXiv:2404.13208.
