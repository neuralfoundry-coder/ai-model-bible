# 48장. DeepSeek·Qwen·중국 생태계 {#ch48}

> **한 줄 요약** — 첨단 GPU 수출 통제라는 제약 속에서 MLA·세분화 MoE·FP8·GRPO 같은 효율 기법을 논문으로 공개하고, 대부분을 관대한 라이선스의 오픈웨이트로 내놓아 2025년 이후 세계 오픈 모델 생태계의 중심을 차지한 중국 AI 연구의 기록.
>
> 난이도: 🟢 48.1 · 🟡 48.2–48.6 · 🔴 48.7

이 장은 DeepSeek·알리바바 Qwen·Moonshot·Zhipu(Z.ai)·MiniMax 등이 arXiv·GitHub·Hugging Face에 공개한 기술보고서와 모델 카드, 공식 발표에 근거한다. 2026년 모델 중 기술보고서가 아직 나오지 않은 경우 공식 발표 수치를 쓰고 그렇게 표시했다.

## 48.1 좁은 부엌의 요리사 🟢

넓은 주방과 최신 오븐이 있는 식당(미국 빅테크)과, 화구 몇 개와 오래된 오븐만 있는 식당이 요리 경연을 한다고 해 봅시다. 좁은 부엌의 요리사는 재료를 남김없이 쓰고, 동시에 여러 냄비를 돌리는 순서를 치밀하게 짜고, 불 세기를 아껴 씁니다. 결과적으로 "같은 맛을 훨씬 적은 연료로" 내는 비법이 생기고, 그는 그 비법을 책으로 공개합니다.

2022년부터 미국은 고성능 AI 칩의 중국 수출을 단계적으로 제한했습니다. 중국 연구진은 수출용으로 대역폭이 깎인 H800 같은 칩으로 학습해야 했고, 그 제약이 **연산·메모리·통신 효율**에 대한 집중적 혁신을 낳았습니다. 2025년 1월 DeepSeek-R1 공개 당시 미국 주식시장에서 엔비디아 주가가 하루에 크게 하락한 사건은 "효율 혁신이 연산 우위를 위협할 수 있는가"라는 질문을 세계에 던졌습니다.

![그림 48-1. 중국 주요 모델 계보도(2023–2026).](figures/01-lineage.svg)

## 48.2 DeepSeek: 효율 기법의 연속 공개 🟡

DeepSeek은 퀀트 헤지펀드 High-Flyer(幻方)가 2023년 설립한 연구 회사입니다. 거의 모든 모델을 MIT 등 관대한 라이선스로 공개했고, 논문이 매우 상세합니다.

| 모델 | 공개 | 총/활성 파라미터 | 학습 토큰 | 핵심 기법 |
|---|---|---|---|---|
| DeepSeek LLM | 2023.11 | 67B 밀집 | 2T | 자체 스케일링 법칙 연구 |
| DeepSeekMoE | 2024.1 | 16B/2.8B | 2T | **세분화 전문가 + 공유 전문가** |
| DeepSeekMath | 2024.2 | 7B | 수학 120B 추가 | **GRPO** |
| DeepSeek-V2 | 2024.5 | 236B/21B | 8.1T | **MLA**(KV 캐시 93.3% 절감) |
| DeepSeek-V3 | 2024.12.26 | 671B/37B | 14.8T | FP8 학습, 보조 손실 없는 부하 균형, MTP, DualPipe |
| DeepSeek-R1 | 2025.1.20 | 671B/37B | (V3 기반) | 순수 RL 추론(R1-Zero), 증류 모델 공개 |
| V3.1 / V3.2 | 2025.8 / 2025.12 | 671B/37B | — | 하이브리드 사고, DeepSeek 희소 어텐션(DSA) |
| V4-Pro / V4-Flash (프리뷰) | 2026.4.24 | 1.6T/49B, 284B/13B | 기술보고서 확인 필요 | 100만 토큰 문맥, MIT |

근거: [DeepSeek-AI 2024a, 2024b, 2024c], [Dai 2024], [Shao 2024], [DeepSeek-AI 2025], DeepSeek API 문서 공지(2026.4.24).

### MLA: KV 캐시를 압축하라

표준 다중 헤드 어텐션은 생성 시 모든 층·헤드의 키·값을 캐시해야 해서 긴 문맥에서 메모리가 폭발합니다. **다중 헤드 잠재 어텐션(MLA)**은 키·값을 저차원 잠재 벡터 $c^{KV}_t = W^{DKV} h_t$ (차원 $d_c \ll n_h d_h$)로 압축해 이것만 캐시하고, 필요할 때 $k_t = W^{UK} c^{KV}_t$, $v_t = W^{UV} c^{KV}_t$로 복원합니다. 복원 행렬은 쿼리·출력 행렬에 흡수(absorb)할 수 있어 추론 때 실제로 복원하지 않아도 됩니다. RoPE는 이 흡수와 충돌하므로, 위치 정보를 담는 작은 차원을 따로 떼어 내는 **분리 RoPE(decoupled RoPE)**를 씁니다. V2 논문은 67B 밀집 모델 대비 KV 캐시 93.3% 절감, 최대 생성 처리량 5.76배를 보고했습니다(24장).

### 세분화 MoE와 보조 손실 없는 부하 균형

DeepSeekMoE는 전문가를 잘게 쪼개(V3: 라우팅 전문가 256개 중 8개 선택 + 항상 켜진 공유 전문가 1개) 조합의 다양성을 높이고, 공통 지식은 공유 전문가가 맡게 했습니다. V3는 부하 균형을 위한 보조 손실이 성능을 깎는 문제를 피하려고, 전문가별 **편향 항 $b_i$를 라우팅 점수에만 더하고** 과부하 전문가는 $b_i$를 낮추는 방식으로 균형을 맞췄습니다(27장).

### FP8 학습과 통신 최적화

V3는 대형 공개 모델 최초로 **FP8 혼합 정밀도**로 사전학습했습니다. 활성화는 1×128 타일, 가중치는 128×128 블록 단위로 스케일을 따로 두는 세밀한 양자화, 그리고 FP8 곱셈의 누적 정밀도 부족을 보완하려 일정 간격마다 FP32로 승격 누적하는 기법을 썼습니다. 파이프라인 병렬의 버블과 전문가 병렬의 all-to-all 통신을 계산과 겹치는 **DualPipe**, 노드당 전문가 라우팅 제한도 함께 공개했습니다(26장).

### 비용 구조: "558만 달러"를 정확히 읽기

![그림 48-2. 공개된 학습 GPU 시간 비교. DeepSeek-V3는 최종 학습 실행만, Llama 3.1 405B는 모델 카드 기준.](figures/02-cost-compare.svg)

V3 보고서는 H800 2,048개 클러스터에서 사전학습 266.4만, 문맥 확장 11.9만, 사후학습 0.5만 GPU 시간, **총 278.8만 GPU 시간**이 들었고 GPU 시간당 2달러로 환산하면 **557.6만 달러**라고 밝혔습니다. 그리고 바로 이어서 "이 비용은 공식 학습만 포함하며, 아키텍처·알고리즘·데이터에 대한 사전 연구와 소거 실험 비용은 제외한다"고 명시했습니다. 비교 대상인 Llama 3.1 405B의 모델 카드는 H100 기준 3,084만 GPU 시간을 보고합니다. 즉 최종 학습 실행만 놓고 보면 약 11배 차이지만, 이것이 "회사가 쓴 총비용"의 비교는 아닙니다. 이 구분을 놓친 보도가 당시 많았습니다.

## 48.3 DeepSeek-R1: 강화학습만으로 추론을 배우다 🟡

「DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning」[DeepSeek-AI 2025]은 OpenAI o1이 공개하지 않은 추론 모델 학습법을 처음으로 상세히 공개한 논문으로, 2025년 9월 Nature에 게재되었습니다.

![그림 48-3. DeepSeek-R1 학습 파이프라인. R1-Zero(순수 RL)의 발견을 바탕으로 콜드스타트 SFT → 추론 RL → 거부 샘플링 SFT → 전 영역 RL의 4단계로 정제했다.](figures/03-r1-pipeline.svg)

1. **R1-Zero** — V3-Base에 SFT 없이 바로 GRPO 강화학습. 보상은 **정답 여부(규칙 검증)**와 **형식**(사고를 `<think>` 태그 안에 쓰는지)뿐. 학습이 진행되며 응답 길이가 스스로 늘고, 풀이 도중 "잠깐, 다시 확인해 보자"처럼 자기 검증하는 행동이 나타났습니다(논문의 "aha moment"). AIME 2024 pass@1이 15.6%에서 71.0%로 올랐습니다. 다만 언어가 섞이고 가독성이 나빴습니다.
2. **R1** — 수천 개의 긴 사고 사슬 예시로 **콜드스타트 SFT** → 추론 중심 RL(언어 일관성 보상 추가) → 수렴한 모델로 **거부 샘플링**해 추론 60만 + 일반 20만 개로 SFT → 도움·무해 보상까지 포함한 전 영역 RL.
3. **증류** — R1이 생성한 80만 개 데이터로 Qwen2.5·Llama 3 계열(1.5B~70B)을 SFT만 해서 공개. 작은 모델에는 직접 RL보다 큰 모델의 증류가 효과적이라고 보고했습니다.

### GRPO

GRPO(Group Relative Policy Optimization)[Shao 2024]는 PPO의 가치(critic) 모델을 없앱니다. 같은 질문에 답 $G$개를 샘플링해 보상 $r_1,\dots,r_G$를 얻고, **그룹 내 표준화**로 이점(advantage)을 계산합니다.

$$\hat A_i = \frac{r_i - \mathrm{mean}(r_{1..G})}{\mathrm{std}(r_{1..G})}$$

정책 모델과 같은 크기의 가치 모델이 필요 없으니 메모리가 크게 줄고, 정답 검증이 가능한 과제에서 단순하고 안정적입니다. 2025년 이후 오픈 진영 추론 RL의 기본 알고리즘이 되었습니다(41장 실습).

Nature 게재판 보충 자료는 R1 단계 RL 비용을 H800 기준 약 29.4만 달러로 밝혔는데, 이 역시 V3-Base 학습 비용을 제외한 수치입니다.

## 48.4 알리바바 Qwen: 가장 넓은 오픈 모델 가족 🟡

Qwen(通义千问)은 크기·모달리티별로 가장 촘촘한 라인업을 Apache 2.0 위주로 공개해, 2025년 이후 Hugging Face 파생 모델 수에서 Llama를 앞섰다는 평가를 받습니다. 국내 기업의 연구용 기반 모델로도 널리 쓰였습니다(50장).

| 세대 | 공개 | 크기 | 학습 토큰 | 특징 |
|---|---|---|---|---|
| Qwen | 2023.9 | 1.8B~72B | 최대 3T | 15만 어휘 BPE |
| Qwen2 | 2024.6 | 0.5B~72B, 57B-A14B | 7T+ | GQA, 다국어 30개 |
| Qwen2.5 | 2024.9 | 0.5B~72B | 18T | Coder·Math 특화, 128K |
| QwQ-32B | 2025.3 | 32B | — | RL 추론 |
| Qwen3 | 2025.4.29 | 0.6B~32B 밀집, 30B-A3B, 235B-A22B | 36T | 119개 언어, 사고/비사고 하이브리드 |
| Qwen3-Next | 2025.9 | 80B-A3B | 15T | 게이트 DeltaNet(선형 어텐션) + 게이트 어텐션 3:1 하이브리드 |
| Qwen3.5 | 2026.2.16 | 397B-A17B 등 | 공개 자료 확인 필요 | 네이티브 멀티모달, Apache 2.0 |
| Qwen3.6 | 2026.4 | 35B-A3B(오픈), Plus(비공개) | — | 에이전트 코딩 |

근거: [Bai 2023], [Yang 2024], [Qwen Team 2024], [Yang 2025], Qwen·알리바바 공식 블로그.

Qwen3 보고서[Yang 2025]의 사후학습은 4단계입니다. (1) 긴 사고 사슬 콜드스타트, (2) 추론 RL(GRPO), (3) **사고 모드 융합** — 사고 데이터와 비사고 데이터를 섞어 SFT하고 `/think`, `/no_think` 플래그로 전환, (4) 일반 RL. 소형 모델은 대형 모델에서 **강→약 증류**로 만들어 RL 비용을 크게 줄였습니다. 최상위 Qwen3-Max(2025.9) 등 일부 모델은 가중치를 공개하지 않습니다.

## 48.5 그 밖의 주요 기업 🟡

| 기업 | 대표 모델 | 확인된 사양·특징 |
|---|---|---|
| Moonshot AI | Kimi K2(2025.7) | 1T/32B MoE, 15.5T 토큰, **MuonClip** 옵티마이저(Muon + QK-clip)로 손실 스파이크 없이 학습[Kimi Team 2025], 수정 MIT |
| | Kimi K2 Thinking(2025.11) | 도구 호출을 수백 단계 이어 가는 사고 에이전트 |
| | Kimi K3(2026.7) | 보도 기준 약 2.7~2.8T MoE 오픈웨이트. 정확한 수치는 공식 기술보고서 확인 필요 |
| Zhipu(Z.ai) | GLM-130B(2022) → GLM-4.5(2025.7) | 4.5: 355B/32B, Air 106B/12B, 에이전트·추론·코드 통합(ARC) |
| | GLM-5(2026.2.11) | 744B/40B, MIT |
| MiniMax | MiniMax-01(2025.1) | 456B/45.9B, **번개 어텐션(선형)**과 소프트맥스 어텐션 7:1 혼합, 최대 400만 토큰 |
| | MiniMax-M1(2025.6) | 하이브리드 어텐션 추론 모델, CISPO RL |
| 바이두 | ERNIE 4.5(2025.6 오픈) | 이종 모달 MoE 가족, Apache 2.0 |
| 텐센트 | Hunyuan 계열 | Hunyuan-Large(389B/52B) 등 |
| 바이트댄스 | Doubao / Seed | Seed-OSS 등 일부 공개 |

## 48.6 중국 생태계의 특징 🟡

1. **효율 혁신의 공개** — MLA, 세분화 MoE, FP8, GRPO, 선형·희소 어텐션 하이브리드, MuonClip 등 2024–2026년 주요 효율 기법의 상당수가 중국 연구에서 공개됐습니다.
2. **관대한 라이선스** — MIT·Apache 2.0이 주류입니다. 미국 기업의 오픈웨이트가 커스텀 라이선스(Llama)였던 것과 대조됩니다.
3. **국산 칩 대응** — DeepSeek V3.2 이후 화웨이 Ascend 등 국산 가속기 지원을 공식화하는 흐름이 있습니다(구체적 학습 하드웨어는 모델별 공식 자료로 확인해야 함).
4. **규제 환경** — 중국은 2023년 「생성형 AI 서비스 관리 잠정 방법」을 시행해 공개 서비스의 등록·보안 평가를 요구합니다. 이에 따라 정치적으로 민감한 주제에 대한 응답 제한이 모델에 내재되어 있다는 독립 평가들이 있습니다.

## 48.7 연구자 노트: MLA의 KV 캐시 크기 계산 🔴

토큰 하나당 층별 KV 캐시 원소 수를 비교해 봅시다($n_h$: 헤드 수, $d_h$: 헤드 차원, $n_g$: GQA 그룹 수).

| 방식 | 토큰·층당 원소 수 |
|---|---|
| MHA | $2 n_h d_h$ |
| GQA | $2 n_g d_h$ |
| MQA | $2 d_h$ |
| MLA | $d_c + d_h^R$ |

V3 설정($n_h=128$, $d_h=128$, $d_c=512$, $d_h^R=64$)이면 MHA는 32,768, MLA는 576으로 약 57분의 1입니다. 61층·128K 문맥·BF16이면 MHA 캐시는 요청 하나에 약 $32{,}768\times61\times131{,}072\times2$바이트 ≈ 524GB, MLA는 약 9.2GB입니다. 이 계산이 "MLA 없이는 671B 모델의 128K 문맥 서빙이 사실상 불가능"한 이유를 보여 줍니다. V2 논문은 MLA가 MHA와 같거나 더 나은 성능을 보였다고 보고했지만, 이 비교는 DeepSeek 내부 설정 기준임에 유의하세요.

> 🛡 **안전·보안 박스 — 오픈웨이트를 도입할 때 확인할 것**
>
> - **내재된 검열·편향**: 특정 주제에서 거절하거나 공식 입장만 답하는 경향이 독립 평가로 보고되었습니다. 국내 서비스에 쓸 때는 자체 평가셋으로 확인하세요(65장).
> - **안전 정렬 수준**: 일부 평가 기관은 R1 계열이 유해 요청 거절률이 낮다고 보고했습니다. 오픈웨이트는 배포자가 입출력 분류기 같은 시스템 방어를 갖춰야 합니다(73장).
> - **데이터 주권·앱 사용**: 모델 가중치를 자체 서버에서 돌리는 것과, 해외 서버의 앱·API에 데이터를 보내는 것은 전혀 다른 위험입니다. 한국 정부·기관 일부는 2025년 초 해외 AI 앱 사용을 제한했습니다.
> - **파일 형식**: safetensors 형식만 받고, `trust_remote_code=True`가 필요한 모델은 코드를 직접 검토하세요(72장).

## 정리

- DeepSeek은 MLA(V2), 세분화·공유 전문가 MoE, 보조 손실 없는 부하 균형, FP8 학습(V3), GRPO(Math), 순수 RL 추론(R1)을 차례로 공개했다.
- V3의 "557.6만 달러"는 최종 학습 실행 278.8만 H800 GPU 시간의 환산이며 연구·소거 실험 비용을 제외한다.
- R1은 R1-Zero → 콜드스타트 SFT → 추론 RL → 거부 샘플링 SFT → 전 영역 RL, 그리고 증류로 구성된다.
- Qwen은 0.6B~397B까지 촘촘한 Apache 2.0 라인업과 사고 모드 융합, 하이브리드 선형 어텐션(Next)으로 오픈 생태계의 기반이 되었다.
- Kimi(MuonClip), GLM, MiniMax(선형 어텐션) 등도 대형 MoE 오픈웨이트를 공개하며 2026년 오픈 프론티어를 주도한다.

## 확인 문제

1. (🟢) 수출 통제가 왜 효율 기법 혁신으로 이어졌는지 비유로 설명하라.
2. (🟡) GRPO에서 그룹 크기 $G$가 너무 작으면 어떤 문제가 생기는가? 모든 답이 정답(또는 오답)이면 이점은 얼마인가?
3. (🟡) MLA에서 RoPE를 분리해야 하는 이유를 "행렬 흡수"와 연결해 설명하라.
4. (🟡) "DeepSeek-V3는 600만 달러로 만들었다"는 문장의 부정확한 점을 두 가지 지적하라.
5. (🔴) 48.7의 계산을 Qwen3-235B-A22B(GQA, KV 헤드 4, $d_h=128$, 94층)에 적용해 128K 문맥 KV 캐시를 구하고 MLA와 비교하라.

## 참고문헌

- [DeepSeek-AI 2024a] DeepSeek-AI. *DeepSeek LLM: Scaling Open-Source Language Models with Longtermism.* arXiv:2401.02954.
- [Dai 2024] Dai et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.* arXiv:2401.06066.
- [Shao 2024] Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300.
- [DeepSeek-AI 2024b] DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* arXiv:2405.04434.
- [DeepSeek-AI 2024c] DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437.
- [DeepSeek-AI 2025] DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* arXiv:2501.12948; Nature 645 (2025).
- [Bai 2023] Bai et al. *Qwen Technical Report.* arXiv:2309.16609.
- [Yang 2024] Yang et al. *Qwen2 Technical Report.* arXiv:2407.10671.
- [Qwen Team 2024] Qwen Team. *Qwen2.5 Technical Report.* arXiv:2412.15115.
- [Yang 2025] Yang et al. *Qwen3 Technical Report.* arXiv:2505.09388.
- [Kimi Team 2025] Kimi Team. *Kimi K2: Open Agentic Intelligence.* arXiv:2507.20534.
- [GLM Team 2025] GLM-4.5 Team. *GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models.* arXiv:2508.06471.
- [MiniMax 2025] MiniMax. *MiniMax-01: Scaling Foundation Models with Lightning Attention.* arXiv:2501.08313.
- [Zeng 2022] Zeng et al. *GLM-130B: An Open Bilingual Pre-trained Model.* ICLR 2023.
- Meta. *Llama 3.1 Model Card* (학습 GPU 시간). DeepSeek. *DeepSeek V4 Preview Release* (2026.4.24). Alibaba. *Qwen3.5* (2026.2.16) 공식 발표.
