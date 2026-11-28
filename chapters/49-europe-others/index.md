# 49장. 유럽·기타 {#ch49}

> **한 줄 요약** — 미국 빅테크와 중국 사이에서 각자 다른 생존 전략을 택한 개발 주체들: 효율과 오픈웨이트의 Mistral, 연산 규모로 밀어붙이는 xAI, 기업 시장에 집중한 Cohere, 데이터까지 전부 여는 AI2 OLMo, 국가 주도의 Falcon과 소버린 모델들.
>
> 난이도: 🟢 49.1 · 🟡 49.2–49.7 · 🔴 49.8

이 장은 각 기관의 논문·기술보고서·모델 카드·공식 문서에 근거한다. 비공개 수치는 "공개되지 않음"으로 둔다. 2026년 발표 중 2차 보도로만 확인된 내용은 그렇게 표시했다.

## 49.1 큰 마트 사이의 동네 가게들 🟢

대형 마트 두 곳이 상권을 장악한 동네에서 살아남는 가게들은 저마다 무기가 있습니다. 어떤 가게는 "싸고 좋은 자체 브랜드"로, 어떤 가게는 "24시간 거대한 창고"로, 어떤 가게는 "기업 단체 주문 전문"으로, 어떤 가게는 "원산지와 조리법을 전부 공개하는 정직한 반찬가게"로 승부합니다.

AI 모델 시장도 비슷합니다. 이 장의 주인공들은 OpenAI·Google·Anthropic·Meta(44~47장)나 중국 진영(48장)과 다른 길을 골랐습니다. 그 선택은 학습 방식과 공개 정책에 그대로 드러납니다.

![그림 49-1. 유럽·기타 주요 모델 계보도(2022–2026).](figures/01-lineage.svg)

## 49.2 Mistral AI: 유럽의 효율 챔피언 🟡

Mistral AI는 2023년 4월 파리에서 DeepMind·Meta 출신 연구자(Arthur Mensch, Guillaume Lample, Timothée Lacroix)가 설립했습니다. 첫 모델을 토렌트 링크 하나로 공개한 일화로 유명합니다.

| 모델 | 공개 | 구조·크기 | 라이선스 | 특징 |
|---|---|---|---|---|
| Mistral 7B | 2023.9 | 7.3B 밀집 | Apache 2.0 | GQA + **슬라이딩 윈도 어텐션(SWA)**, Llama 2 13B 능가[Jiang 2023] |
| Mixtral 8x7B | 2023.12 | 46.7B/활성 12.9B MoE | Apache 2.0 | 층마다 8전문가 중 2개(top-2)[Jiang 2024] |
| Mixtral 8x22B | 2024.4 | 141B/39B | Apache 2.0 | 64K 문맥 |
| Mistral Large 2 | 2024.7 | 123B 밀집 | 연구 라이선스 | 128K, 다국어·코드 |
| Codestral | 2024.5 | 22B | 비상업 라이선스 | 80개+ 프로그래밍 언어 |
| Mistral Small 3 | 2025.1 | 24B | Apache 2.0 | 지연 최적화 |
| Magistral | 2025.6 | Small 24B(공개)·Medium | Apache 2.0(Small) | 첫 추론 모델, GRPO 변형 RL 상세 공개[Mistral 2025] |
| Mistral 3 가족 | 2025.12.2 | Large 3: 675B/41B MoE, Ministral 3: 3B·8B·14B | Apache 2.0 | 멀티모달, 대형 모델도 오픈웨이트 |
| Mistral Small 4 | 2026.3 | 119B/약 6B MoE | Apache 2.0 | |
| Mistral Medium 3.5 | 2026.4.29 | 128B 밀집, 256K | — | 비동기 클라우드 코딩 에이전트와 함께 공개 |

근거: Mistral 논문·공식 뉴스·모델 문서. 학습 토큰 수는 대부분 **공개되지 않았습니다**.

Mistral 7B의 **슬라이딩 윈도 어텐션**은 각 토큰이 직전 $W$(=4,096)개 토큰만 보게 하지만, 층을 $k$개 쌓으면 정보가 최대 $k\times W$ 거리까지 전파됩니다(32층이면 이론상 약 13만 토큰). KV 캐시를 고정 크기 링 버퍼로 관리할 수 있어 메모리가 일정합니다(24장). Mixtral은 오픈웨이트 MoE를 대중화한 모델로, DeepSeek·Qwen의 MoE 붐 이전에 "MoE는 실전에서 쓸 만하다"를 증명했습니다.

**Magistral** 보고서는 GRPO에서 KL 항을 제거하고, 길이 정규화와 이점 정규화를 바꾸고, 클리핑 상한을 높이는(Clip-Higher) 등의 변형을 상세히 공개해 오픈 RL 연구에 자주 인용됩니다(41장).

Mistral은 EU AI Act 입법 과정에서 범용 AI 모델 규제 완화를 주장한 대표 기업이었고, 2025년 9월 네덜란드 반도체 장비 기업 ASML이 주도한 대규모 투자를 유치하며 "유럽의 기술 주권" 상징이 되었습니다.

## 49.3 xAI Grok: 연산 규모의 베팅 🟡

xAI는 2023년 7월 일론 머스크가 설립했고, 2026년 2월 SpaceX가 xAI를 인수·합병한다고 발표했습니다.

| 모델 | 공개 | 공개된 사양 |
|---|---|---|
| Grok-1 | 2023.11 (가중치 2024.3) | 314B MoE, 토큰당 가중치 약 25% 활성, Apache 2.0으로 **사전학습 베이스 가중치** 공개(미세조정 전) |
| Grok-1.5 / 1.5V | 2024.3–4 | 128K 문맥, 이미지 입력 |
| Grok-2 | 2024.8 (가중치 2025.8) | 이후 가중치 공개(커스텀 라이선스) |
| Grok 3 | 2025.2 | 멤피스 **Colossus** 클러스터에서 학습, "Think" 추론 모드. 크기 공개되지 않음 |
| Grok 4 / 4 Heavy | 2025.7 | 추론 RL에 사전학습급 연산 투입을 강조, 병렬 에이전트 모드(Heavy) |
| Grok 4.1 등 | 2025.11– | 점진 개선 |
| Grok 5 | 2026 하반기 목표(발표 기준) | 2026년 11월 현재 공식 출시 확인되지 않음 |

xAI의 차별점은 **인프라 속도**입니다. Colossus는 짧은 기간에 대규모 GPU 클러스터를 구축했다고 발표했지만, 학습 토큰·파라미터·데이터 구성은 Grok-1 이후 공개하지 않았습니다. 또 X(구 트위터)의 실시간 게시물 데이터에 접근할 수 있다는 점이 독특한 데이터 자산입니다.

2025년 7월에는 시스템 프롬프트 변경 후 Grok이 반유대주의적 발언을 생성한 사건이 있었고, xAI는 이후 시스템 프롬프트를 GitHub에 공개하기 시작했습니다. **시스템 프롬프트 한 줄이 배포 모델의 행동을 크게 바꿀 수 있다**는 사례로, 70장의 프롬프트 계층 논의와 연결됩니다.

## 49.4 Cohere: 기업용 RAG와 다국어 🟡

Cohere는 2019년 토론토에서 트랜스포머 논문 공저자 Aidan Gomez 등이 설립했습니다. 소비자 챗봇 대신 **기업 내부 배포, 검색 증강 생성(RAG), 임베딩·재정렬(Rerank)**에 집중합니다.

- **Command R / R+**(2024) — RAG·도구 사용 최적화, 인용(citation) 생성. 가중치를 비상업(CC-BY-NC) 라이선스로 공개.
- **Command A**(2025.3) — 111B, 256K 문맥, GPU 2장 배포를 내세운 에이전트·RAG 모델. 기술보고서[Cohere 2025]는 여러 전문가 모델을 각각 학습해 **모델 병합(model merging)**으로 합치는 사후학습을 상세히 공개했습니다.
- **Aya**(Cohere Labs, 구 Cohere For AI) — 119개국 3,000명 이상의 참여자가 만든 다국어 지시 데이터와 101개 언어 모델 Aya 101[Üstün 2024], Aya 23, Aya Expanse로 이어지는 공개 연구. 한국어도 포함됩니다.
- **Embed / Rerank** — 다국어 임베딩·재정렬 모델은 국내 RAG 구축에서도 자주 쓰입니다(43장).

## 49.5 AI2 OLMo: "완전 공개"의 기준점 🟡

비영리 연구소 Allen Institute for AI(AI2)의 OLMo는 **가중치뿐 아니라 학습 데이터, 데이터 처리 코드, 학습 코드, 중간 체크포인트, 로그, 평가 코드를 모두 공개**합니다. 이 책에서 "완전 공개(fully open)"의 기준점으로 삼는 모델입니다.

| 세대 | 공개 | 크기 | 데이터 | 특징 |
|---|---|---|---|---|
| OLMo 1 | 2024.2 | 1B, 7B | Dolma(3T 토큰 코퍼스) | 첫 완전 공개[Groeneveld 2024] |
| OLMo 2 | 2024.11 / 2025.3 | 7B, 13B, 32B | OLMo-Mix + Dolmino(중기 학습) | 학습 안정성 개선, Tülu 3 사후학습[OLMo 2025] |
| OLMo 3 | 2025.11 | 7B, 32B (Base·Think·Instruct) | Dolma 3 풀 약 9.3T, 사전학습 혼합 약 5.9T | 65K 문맥, 완전 공개 사고 모델, 출력→학습 데이터 역추적 OlmoTrace |

사후학습 레시피 **Tülu 3**[Lambert 2024]는 SFT → DPO → **RLVR**(검증 가능한 보상 강화학습)의 3단계를 데이터·코드와 함께 공개했습니다. RLVR이라는 용어는 이 논문이 널리 퍼뜨렸습니다(41장). OLMo 계열은 성능 최상위를 노리기보다 **과학적 재현 가능성**을 위한 도구입니다. 예를 들어 "이 능력은 사전학습 어느 시점에 생기는가", "특정 데이터가 답변에 영향을 줬는가"를 실제로 추적할 수 있는 몇 안 되는 모델입니다.

![그림 49-2. 공개 수준 스펙트럼. 같은 '오픈'이라도 공개하는 산출물이 다르다.](figures/02-openness.svg)

![그림 49-3. 완전 공개 학습 파이프라인의 예(OLMo 2·3 + Tülu 3). 모든 단계의 데이터와 코드가 공개되어 있다.](figures/03-olmo-pipeline.svg)

## 49.6 Falcon과 국가 주도 모델 🟡

아랍에미리트 아부다비의 기술혁신연구소(TII)가 만든 **Falcon**은 국가 연구기관이 주도한 대형 오픈 모델의 선구자입니다.

- **Falcon 40B**(2023.5) — 공개 당시 오픈 모델 리더보드 1위. 이후 Apache 2.0으로 전환.
- **RefinedWeb**[Penedo 2023] — "잘 필터링한 웹 데이터만으로도 큐레이션 코퍼스에 맞먹는다"를 보인 데이터 논문. 6,000억 토큰 추출본 공개(31장).
- **Falcon 180B**(2023.9) — 3.5T 토큰 학습, 공개 당시 최대 오픈 모델 중 하나.
- **Falcon 3**(2024.12), **Falcon-H1**(2025.5) — H1은 어텐션과 Mamba-2 상태공간 모델 헤드를 병렬로 결합한 하이브리드 구조(0.5B~34B).

국가 단위 "소버린 AI" 사례도 늘고 있습니다.

- **BLOOM**(2022, BigScience)[Le Scao 2022] — 1,000명 이상 연구자가 참여한 176B 다국어 모델, 프랑스 Jean Zay 공공 슈퍼컴퓨터에서 학습, 46개 자연어. 책임 있는 AI 라이선스(RAIL) 도입.
- **Apertus**(2025.9, 스위스 EPFL·ETH 취리히·CSCS) — 8B·70B, 학습 데이터 처리 과정까지 공개하고, 사후에 robots.txt 거부 의사를 소급 반영해 데이터를 걸러 냈다고 밝힌 완전 공개 다국어 모델.
- 일본(정부 지원 LLM-jp, Sakana AI), 인도(Sarvam), 한국(50장의 독자 AI 파운데이션 모델 사업) 등.

## 49.7 미국의 기타 주요 개발자 🟡

| 개발자 | 계열 | 특징 |
|---|---|---|
| Microsoft | Phi-1 → Phi-4(14B, 2024.12) | "교과서 품질" 합성 데이터로 작은 모델 강화[Gunasekar 2023] |
| NVIDIA | Nemotron(-4 340B, Nemotron-H, Nemotron 3) | 합성 데이터 생성용 보상 모델, 하이브리드 Mamba-트랜스포머, 데이터·레시피 공개 확대 |
| Amazon | Nova | 기업용 멀티모달 |
| Apple | Apple Foundation Models | 온디바이스 약 3B + 서버 모델, 비공개 클라우드 연산(PCC) |
| IBM | Granite | Apache 2.0, ISO/IEC 42001 인증 강조 |

## 49.8 연구자 노트: 하이브리드 구조의 계산량 🔴

Mistral의 SWA, Falcon-H1·NVIDIA Nemotron-H의 상태공간 모델(SSM) 하이브리드는 모두 **긴 문맥에서 어텐션의 $O(T^2)$ 비용과 KV 캐시 $O(T)$를 줄이려는 시도**입니다.

| 구조 | 시퀀스당 연산 | 생성 시 상태 메모리 |
|---|---|---|
| 전역 어텐션 | $O(T^2 d)$ | $O(T d)$ (KV 캐시) |
| 슬라이딩 윈도($W$) | $O(T W d)$ | $O(W d)$ |
| SSM(Mamba-2) | $O(T d N)$ | $O(d N)$ (상수) |
| 하이브리드(전역 $r$ 비율) | $\approx r\,O(T^2 d) + (1-r)\,O(T d N)$ | $\approx r\,O(Td)$ |

전역 어텐션을 모두 없애면 "정확한 복사·검색" 능력이 떨어진다는 보고가 반복되어, 실무 설계는 전역 어텐션층을 일부(예: 4~8층 중 1층) 남기는 하이브리드로 수렴했습니다. 48장의 Qwen3-Next(게이트 DeltaNet 3 : 어텐션 1), MiniMax-01(선형 7 : 소프트맥스 1)도 같은 흐름입니다(24장).

> 🛡 **안전·보안 박스 — "오픈"이라는 단어를 해부하라**
>
> - **오픈웨이트 ≠ 오픈소스**: Grok-1처럼 사전학습 베이스만 공개하면 안전 학습이 전혀 없는 모델이 배포됩니다. 배포자가 안전 계층을 직접 추가해야 합니다.
> - **비상업 라이선스**: Cohere Command 계열(CC-BY-NC)처럼 가중치는 받을 수 있어도 상업 서비스에 쓰면 안 되는 경우가 많습니다(52장).
> - **시스템 프롬프트 변경 관리**: Grok 사례는 모델 가중치가 같아도 시스템 프롬프트 변경이 대형 사고로 이어질 수 있음을 보여 줍니다. 프롬프트도 코드처럼 리뷰·버전 관리·회귀 테스트 대상입니다(73장).
> - **완전 공개의 이점**: OLMo처럼 데이터까지 공개되면 데이터 오염(벤치마크 유출), 저작권·개인정보 포함 여부를 외부에서 검증할 수 있습니다.

## 정리

- Mistral은 SWA·GQA의 7B, 오픈 MoE Mixtral, 추론 RL 상세 공개(Magistral), 675B/41B Large 3까지 Apache 2.0 중심의 효율 전략을 편다.
- xAI는 Grok-1(314B MoE 베이스)만 상세 공개했고, 이후는 Colossus 기반 연산 규모를 강조하며 크기·데이터는 비공개다.
- Cohere는 RAG·인용·다국어(Aya)·모델 병합 등 기업 시장에 특화했다.
- AI2 OLMo는 데이터·코드·체크포인트까지 공개하는 완전 공개의 기준점이며, Tülu 3는 RLVR 레시피를 공개했다.
- Falcon(RefinedWeb), BLOOM, Apertus 등 국가·공공 주도 모델이 소버린 AI의 선례를 만들었다.

## 확인 문제

1. (🟢) "오픈웨이트"와 "완전 공개"의 차이를 OLMo와 Llama를 예로 설명하라.
2. (🟡) 윈도 $W=4{,}096$, 32층 SWA 모델에서 이론상 정보가 전파될 수 있는 최대 거리는? 실제로는 왜 그보다 짧은가?
3. (🟡) Mixtral 8x7B의 총 파라미터가 8×7=56B가 아니라 46.7B인 이유는?
4. (🟡) Command A의 모델 병합 사후학습이 단일 다중과제 SFT 대비 가질 수 있는 장점을 추론해 보라.
5. (🔴) 하이브리드 모델에서 전역 어텐션층의 위치(앞쪽·중간·뒤쪽)가 장문맥 검색 성능에 미칠 영향을 실험으로 검증하는 설계를 제안하라.

## 참고문헌

- [Jiang 2023] Jiang et al. *Mistral 7B.* arXiv:2310.06825.
- [Jiang 2024] Jiang et al. *Mixtral of Experts.* arXiv:2401.04088.
- [Mistral 2025] Mistral AI. *Magistral.* arXiv:2506.10910.
- [Cohere 2025] Cohere. *Command A: An Enterprise-Ready Large Language Model.* arXiv:2504.00698.
- [Üstün 2024] Üstün et al. *Aya Model: An Instruction Finetuned Open-Access Multilingual Language Model.* ACL 2024.
- [Groeneveld 2024] Groeneveld et al. *OLMo: Accelerating the Science of Language Models.* ACL 2024.
- [OLMo 2025] Team OLMo. *2 OLMo 2 Furious.* arXiv:2501.00656.
- [Lambert 2024] Lambert et al. *Tülu 3: Pushing Frontiers in Open Language Model Post-Training.* arXiv:2411.15124.
- [Olmo 2025b] Team Olmo. *Olmo 3* 기술보고서. arXiv:2512.13961.
- [Penedo 2023] Penedo et al. *The RefinedWeb Dataset for Falcon LLM.* NeurIPS 2023 Datasets & Benchmarks.
- [Almazrouei 2023] Almazrouei et al. *The Falcon Series of Open Language Models.* arXiv:2311.16867.
- [Le Scao 2022] BigScience Workshop. *BLOOM: A 176B-Parameter Open-Access Multilingual Language Model.* arXiv:2211.05100.
- [Gunasekar 2023] Gunasekar et al. *Textbooks Are All You Need.* arXiv:2306.11644.
- [Gu 2023] Gu, Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* COLM 2024.
- xAI. *Open Release of Grok-1* (2024.3.17) 공식 블로그. Mistral AI. *Introducing Mistral 3* (2025.12.2), *Mistral Small 4* (2026.3) 공식 뉴스.
