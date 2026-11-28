# 부록 C. 용어집 {#appC}

> **한 줄 요약**: 이 책에 나오는 핵심 용어 950개를 한·영 대조로 모았습니다. 표제어는 가나다순이며, 영문 약어·고유명사로만 쓰는 용어는 끝의 A–Z 절에 있습니다. '장' 열은 그 용어를 처음 본격적으로 설명하는 장 번호입니다.

## 일러두기

- **표기 원칙**: 본문과 같이 한국어 표기를 표제어로 삼고, 업계에서 영어를 그대로 쓰는 경우(LoRA, KV 캐시 등)는 영어 또는 혼용 표기를 표제어로 삼았습니다.
- **첫 등장 장**: 여러 장에 걸쳐 나오는 용어는 정의와 원리를 다루는 장을 적었습니다. 모델·벤치마크 이름은 그 계열을 다루는 장을 적었습니다.
- **정렬**: 한글 표제어는 유니코드 음절 순서(가나다순), 된소리(ㄲ, ㄸ, ㅃ, ㅆ, ㅉ)는 해당 예사소리 묶음에 넣었습니다.
- 설명은 한 줄 요약입니다. 수식과 자세한 정의는 부록 B와 해당 장을 보세요.

## ㄱ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 가드레일 | guardrail | 71 | 입출력 제한 장치 |
| 가소성 손실 | loss of plasticity | 74 | 오래 학습한 망이 새 과제를 배우는 능력을 잃는 현상 |
| 가우시안 과정 | Gaussian process | 8 | 함수 위의 확률 분포 |
| 가우시안 혼합 모델 | Gaussian mixture model, GMM | 10 | 정규분포들의 혼합 |
| 가중치 감쇠 | weight decay | 5 | 가중치를 0쪽으로 줄이는 정규화 |
| 가중치 묶기 | weight tying | 24 | 입출력 임베딩 공유 |
| 가중치 초기화 | weight initialization | 17 | 학습 시작 시 파라미터 설정 |
| 가지치기 | pruning | 42 | 중요도 낮은 가중치 제거 |
| 가치 함수 | value function | 12 | 상태의 기대 반환값 |
| 가치 헤드 | value head | 38 | 가치 추정 출력층 |
| 간접 프롬프트 인젝션 | indirect prompt injection | 70 | 외부 데이터에 숨긴 지시 |
| 감사 로그 | audit log | 73 | 행위 기록 |
| 강화학습 | reinforcement learning, RL | 12 | 보상을 최대화하도록 행동을 학습 |
| 객체 탐지 | object detection | 14 | 위치와 클래스 예측 |
| 거버넌스 | governance | 66 | AI 관리 체계 |
| 거부 | refusal | 71 | 유해 요청 응답 거절 |
| 거부 응답 | rejected response | 39 | 선호되지 않은 응답 |
| 거절 샘플링 | rejection sampling | 41 | 조건 만족 표본만 채택 |
| 건초더미 속 바늘 | needle in a haystack | 45 | 장문맥 검색 평가 |
| 검색 증강 생성 | retrieval-augmented generation, RAG | 65 | 외부 문서 검색 후 생성 |
| 검증 가능 보상 강화학습 | RL with verifiable rewards, RLVR | 41 | 정답 검사 가능한 보상 사용 |
| 검증 데이터 | validation data | 1 | 하이퍼파라미터 선택용 데이터 |
| 게이트 | gate | 15 | 정보 흐름을 조절하는 시그모이드 스위치 |
| 견고성 | robustness | 64 | 교란에 대한 안정성 |
| 결과 감독 | outcome supervision | 41 | 최종 답 감독 |
| 결과 보상 모델 | outcome reward model, ORM | 41 | 최종 답만 평가 |
| 결정 경계 | decision boundary | 7 | 클래스를 나누는 경계 |
| 결정 트리 | decision tree | 9 | 조건 분기로 예측하는 트리 |
| 결측치 | missing value | 9 | 빠진 값 |
| 결합 확률 | joint probability | 3 | $p(A,B)$ |
| 경사하강법 | gradient descent | 4 | 그래디언트 반대 방향으로 이동 |
| 경험 리플레이 | experience replay | 74 | 옛 데이터 일부를 저장해 새 데이터와 섞어 학습 |
| 경험 재생 | experience replay | 12 | 과거 전이 재사용 버퍼 |
| 계산 그래프 | computational graph | 4 | 연산을 노드로 표현한 그래프 |
| 계산 최적 | compute-optimal | 30 | 고정 계산량에서 최소 손실 배분 |
| 계획 | planning | 67 | 목표 달성 단계 설계 |
| 고영향 AI | high-impact AI | 66 | 한국 기본법상 위험 영역 AI |
| 고유 차원 | intrinsic dimension | 37 | 과제 해결에 필요한 유효 차원 |
| 고유벡터 | eigenvector | 2 | 선형변환 후 방향이 유지되는 벡터 |
| 고윳값 | eigenvalue | 2 | $A v=\lambda v$의 $\lambda$ |
| 공격 표면 | attack surface | 69 | 공격 가능한 진입점 전체 |
| 공급망 공격 | supply chain attack | 72 | 의존성·모델 경로 오염 |
| 공분산 | covariance | 10 | 두 변수의 함께 변하는 정도 |
| 공유 전문가 | shared expert | 26 | 모든 토큰이 거치는 전문가 |
| 공정성 | fairness | 65 | 집단 간 공정한 결과 |
| 과도한 권한 | excessive agency | 72 | 필요 이상 권한 부여 |
| 과소적합 | underfitting | 6 | 학습 데이터도 잘 못 맞춤 |
| 과잉 거부 | over-refusal | 71 | 무해 요청까지 거절 |
| 과잉 사고 | overthinking | 41 | 불필요하게 긴 추론 |
| 과적합 | overfitting | 6 | 학습 데이터에만 과도하게 맞춤 |
| 과정 감독 | process supervision | 41 | 추론 단계 감독 |
| 과학습 | overtraining | 30 | 계산 최적보다 많은 토큰으로 학습 |
| 광 인터커넥트 | optical interconnect | 75 | 칩·서버 사이 통신을 빛으로 |
| 광학 컴퓨팅 | optical computing | 75 | 빛으로 연산 |
| 교사 강요 | teacher forcing | 15 | 정답 이전 토큰을 입력으로 학습 |
| 교사 모델 | teacher model | 42 | 증류의 큰 모델 |
| 교차 검증 | cross-validation | 6 | 데이터를 나눠 반복 평가 |
| 교차 배치 | cross-batch | 16 | 배치 간 음성 공유 |
| 교차 어텐션 | cross-attention | 23 | 다른 시퀀스를 참조하는 어텐션 |
| 교차 인코더 | cross-encoder | 65 | 질의·문서 함께 인코딩 |
| 교차엔트로피 | cross-entropy | 3 | $-\sum p\log q$, 분류 손실 |
| 구조적 가지치기 | structured pruning | 42 | 채널·헤드 단위 제거 |
| 구조화 출력 | structured output | 43 | 스키마에 맞춘 생성 |
| 국소 최솟값 | local minimum | 1 | 주변보다 낮은 점 |
| 군집화 | clustering | 10 | 비슷한 데이터를 묶기 |
| 굿하트의 법칙 | Goodhart's law | 76 | 측정이 목표가 되면 좋은 측정이 아니게 됨 |
| 권력 추구 | power-seeking | 59 | 자원·영향력 확보 경향 |
| 궤적 | trajectory | 68 | 상태·행동 연속 기록 |
| 그라운딩 | grounding | 68 | 근거 자료에 기반한 응답 |
| 그래디언트 | gradient | 4 | 편미분 벡터, 가장 가파른 증가 방향 |
| 그래디언트 누적 | gradient accumulation | 31 | 여러 스텝 그래디언트 합산 |
| 그래디언트 부스팅 | gradient boosting | 9 | 잔차 방향으로 트리를 더함 |
| 그래디언트 클리핑 | gradient clipping | 5 | 그래디언트 노름 상한 제한 |
| 그래프 신경망 | graph neural network, GNN | 58 | 그래프 구조 데이터 신경망 |
| 그로킹 | grokking | 6 | 과적합 후 오랜 뒤 갑자기 일반화 |
| 그록 | Grok | 49 | xAI 모델 |
| 그룹 단위 양자화 | group-wise quantization | 42 | 블록별 스케일 양자화 |
| 그룹 정규화 | group normalization | 17 | 채널 그룹별 정규화 |
| 그룹 쿼리 어텐션 | grouped-query attention, GQA | 25 | 헤드 그룹별 K·V 공유 |
| 그리디 디코딩 | greedy decoding | 24 | 매 단계 최대 확률 토큰 선택 |
| 근사 최근접 이웃 | approximate nearest neighbor, ANN | 67 | 빠른 유사 벡터 검색 |
| 기계적 해석가능성 | mechanistic interpretability | 61 | 신경망 내부 계산 역공학 |
| 기대 보정 오차 | expected calibration error, ECE | 65 | 보정 정도 지표 |
| 기댓값 | expectation | 3 | 확률 가중 평균 |
| 기만 | deception | 59 | 의도적으로 거짓 믿음을 유도 |
| 기상 예측 모델 | weather forecasting model | 58 | AI 기반 날씨 예측 |
| 기울기 소실 | vanishing gradient | 13 | 깊은 층에서 그래디언트가 0에 가까워짐 |
| 기울기 폭주 | exploding gradient | 13 | 그래디언트가 급격히 커짐 |
| 기저 | basis | 2 | 공간을 생성하는 독립 벡터 집합 |
| 길이 편향 | length bias | 39 | 긴 응답 선호 경향 |
| 깁스 샘플링 | Gibbs sampling | 11 | 조건부 분포 순차 표본 추출 |
| 깊이별 분리 합성곱 | depthwise separable convolution | 14 | 채널별·점별 합성곱 분리 |

## ㄴ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 나이브 베이즈 | naive Bayes | 11 | 조건부 독립 가정 분류기 |
| 내부 공변량 변화 | internal covariate shift | 17 | 층 입력 분포 변화(배치 정규화 동기) |
| 내부 정렬 | inner alignment | 59 | 학습된 목표가 목적 함수와 일치하는가 |
| 내적 | dot product, inner product | 2 | 두 벡터 원소곱의 합 |
| 네거티브 샘플링 | negative sampling | 16 | 부정 예시 일부로 근사 학습 |
| 네스테로프 모멘텀 | Nesterov momentum | 5 | 앞을 내다본 위치에서 그래디언트 계산 |
| 네이티브 멀티모달 | native multimodal | 55 | 처음부터 다중 양식 학습 |
| 노름 | norm | 2 | 벡터의 크기 |
| 노이즈 스케줄 | noise schedule | 54 | 단계별 노이즈 양 |
| 놀람도 | surprisal | 3 | $-\log p(x)$ |
| 뉴로모픽 컴퓨팅 | neuromorphic computing | 75 | 뇌 모사 하드웨어 |
| 뉴턴 방법 | Newton's method | 4 | 2차 근사로 근 찾기 |

## ㄷ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 다양체 가설 | manifold hypothesis | 10 | 고차원 데이터가 저차원 다양체 위에 있다는 가정 |
| 다음 토큰 예측 | next-token prediction | 1 | 언어모델 기본 학습 목표 |
| 다의적 뉴런 | polysemantic neuron | 61 | 여러 개념에 반응하는 뉴런 |
| 다중 토큰 예측 | multi-token prediction, MTP | 48 | 여러 미래 토큰 동시 예측 |
| 다층 퍼셉트론 | multilayer perceptron, MLP | 13 | 완전연결 은닉층을 쌓은 신경망 |
| 다회차 공격 | multi-turn attack | 71 | 여러 대화로 점진 우회 |
| 단백질 구조 예측 | protein structure prediction | 58 | 서열에서 3차원 구조 예측 |
| 단어 오류율 | word error rate, WER | 56 | 음성 인식 오류 지표 |
| 단위행렬 | identity matrix | 2 | 대각 원소 1, 나머지 0 |
| 단의적 특징 | monosemantic feature | 61 | 한 개념에 대응하는 특징 |
| 대각합 | trace | 2 | 대각 원소의 합 |
| 대리 기울기 | surrogate gradient | 75 | 미분 불가능한 스파이크 대신 쓰는 부드러운 기울기 |
| 대비 프레임워크 | Preparedness Framework | 60 | OpenAI 위험 대비 정책 |
| 대조 학습 | contrastive learning | 16 | 양성은 가깝게 음성은 멀게 학습 |
| 더 파일 | The Pile | 52 | EleutherAI의 다원 텍스트 데이터셋 |
| 데이터 병렬 | data parallelism | 31 | 데이터를 장치별로 분할 |
| 데이터 오염 | data contamination | 35 | 평가 데이터가 학습에 섞임 |
| 데이터 유출 | data exfiltration | 70 | 정보를 외부로 빼냄 |
| 데이터 중독 | data poisoning | 62 | 학습 데이터 오염 공격 |
| 데이터 증강 | data augmentation | 6 | 변형으로 학습 데이터 늘리기 |
| 데이터 파이프라인 | data pipeline | 28 | 수집·정제·토큰화 공정 |
| 데이터 혼합 | data mixture | 28 | 출처별 비율 설계 |
| 데이터센터 | data center | 33 | 대규모 계산 시설 |
| 데이터시트 | datasheet for datasets | 52 | 데이터셋 문서화 |
| 도구 사용 | tool use | 67 | 외부 도구 호출 |
| 도구 오남용 | tool misuse | 72 | 도구를 의도 밖으로 사용 |
| 도구 중독 | tool poisoning | 72 | 도구 설명에 악성 지시 삽입 |
| 도구적 수렴 | instrumental convergence | 59 | 다양한 목표가 공통 하위목표로 수렴 |
| 독립 동일 분포 | i.i.d. | 3 | 서로 독립이며 같은 분포를 따름 |
| 드롭 패스 | drop path, stochastic depth | 17 | 층 무작위 생략 |
| 드롭아웃 | dropout | 6 | 학습 중 뉴런 무작위 제거 |
| 들쭉날쭉한 경계 | jagged frontier | 76 | AI 능력이 과업마다 고르지 않은 현상 |
| 디코더 | decoder | 23 | 출력을 생성하는 부분 |
| 디코더 전용 | decoder-only | 23 | 자기회귀 생성 구조(GPT) |
| 디코드 | decode | 43 | 토큰을 하나씩 생성하는 단계 |
| 딥러닝 | deep learning | 1 | 여러 층의 신경망을 쓰는 머신러닝 |
| 딥스피드 | DeepSpeed | 31 | 마이크로소프트 분산 학습 라이브러리 |
| 딥시크 | DeepSeek | 48 | 중국 AI 기업·모델 |

## ㄹ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 라그랑주 승수 | Lagrange multiplier | 8 | 제약 최적화 기법 |
| 라마 | LLaMA, Llama | 47 | Meta 오픈웨이트 모델 계열 |
| 라벨 스무딩 | label smoothing | 6 | 정답 분포를 부드럽게 만드는 기법 |
| 라우터 | router, gating network | 26 | 토큰을 전문가에 배정 |
| 라우팅 붕괴 | routing collapse | 26 | 소수 전문가로 쏠림 |
| 라이브 체크포인트 평균 | checkpoint averaging | 34 | 여러 체크포인트 가중치 평균 |
| 라이선스 | license | 52 | 사용 허가 조건 |
| 라이언 | Lion | 5 | 부호 기반 옵티마이저 |
| 랜덤 포레스트 | random forest | 9 | 무작위 트리들의 배깅 앙상블 |
| 랭크 | rank | 2 | 선형독립인 행(열)의 최대 개수 |
| 랭크(LoRA) | rank r | 37 | LoRA 행렬의 내부 차원 |
| 레드팀 | red teaming | 60 | 공격자 관점 시험 |
| 레드팀 데이터 | red-team data | 40 | 공격 시험 기록 |
| 레드팀 프롬프트 | red-team prompt | 40 | 유해 반응 유도 시험 입력 |
| 레이딕스 어텐션 | RadixAttention | 43 | 기수 트리 KV 재사용 |
| 레이블 | label | 1 | 정답 값 |
| 레트넷 | RetNet | 27 | 보존(retention) 메커니즘 모델 |
| 로지스틱 회귀 | logistic regression | 7 | 시그모이드로 확률을 내는 선형 분류기 |
| 로짓 | logit | 3 | 소프트맥스 이전 점수 |
| 로짓 렌즈 | logit lens | 61 | 중간층을 어휘로 사영 |
| 로짓 편향 | logit bias | 43 | 특정 토큰 확률 조정 |
| 롤아웃 | rollout | 38 | 정책으로 궤적 생성 |
| 루옹 어텐션 | Luong attention | 19 | 곱셈형 어텐션(2015) |
| 리더보드 | leaderboard | 35 | 벤치마크 순위표 |
| 리듀스-스캐터 | reduce-scatter | 31 | 합한 뒤 조각을 나눠 줌 |
| 리랭커 | reranker | 65 | 검색 결과 재정렬 모델 |
| 링 어텐션 | ring attention | 25 | 장치 간 블록 순환 장문맥 어텐션 |

## ㅁ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 마르코프 결정 과정 | Markov decision process, MDP | 12 | 상태·행동·보상·전이 모형 |
| 마르코프 랜덤 필드 | Markov random field | 11 | 무방향 그래프 확률 모델 |
| 마스크 언어 모델링 | masked language modeling, MLM | 23 | 가려진 토큰 맞히기 |
| 마스크 오토인코더 | masked autoencoder, MAE | 53 | 이미지 패치 가리고 복원 |
| 마스터 가중치 | master weights | 32 | FP32 원본 가중치 사본 |
| 마이크로배치 | micro-batch | 31 | 파이프라인 내 소배치 |
| 마진 | margin | 8 | 결정 경계와 가장 가까운 점의 거리 |
| 맘바 | Mamba | 27 | 선택적 SSM |
| 맥컬록-피츠 뉴런 | McCulloch–Pitts neuron | 13 | 1943년 논리 뉴런 모델 |
| 머신 언러닝 | machine unlearning | 63 | 특정 데이터 영향 제거 |
| 머신러닝 | machine learning | 1 | 명시적 규칙 대신 데이터로 함수를 찾는 방법 |
| 멀티모달 | multimodal | 55 | 여러 양식 데이터 |
| 멀티에이전트 | multi-agent system | 67 | 여러 에이전트 협업 |
| 멀티쿼리 어텐션 | multi-query attention, MQA | 25 | 모든 헤드가 K·V 공유 |
| 멀티헤드 어텐션 | multi-head attention | 20 | 여러 어텐션을 병렬 수행 |
| 멀티헤드 잠재 어텐션 | multi-head latent attention, MLA | 25 | K·V를 저차원 잠재로 압축 |
| 메가트론-LM | Megatron-LM | 31 | NVIDIA 대규모 학습 프레임워크 |
| 메두사 | Medusa | 42 | 다중 디코딩 헤드 가속 |
| 메모리 대역폭 | memory bandwidth | 25 | 초당 메모리 전송량 |
| 메모리(에이전트) | agent memory | 67 | 대화·작업 기억 저장 |
| 메사 최적화 | mesa-optimization | 59 | 학습된 모델 내부의 최적화기 |
| 메타 학습 | meta-learning | 74 | 학습하는 법을 학습 |
| 멜 스펙트로그램 | mel spectrogram | 56 | 멜 척도 주파수 표현 |
| 멤버십 추론 | membership inference | 63 | 특정 데이터가 학습에 쓰였는지 추론 |
| 멱법칙 | power law | 30 | $y\propto x^{-\alpha}$ 관계 |
| 명세 게이밍 | specification gaming | 59 | 명세 허점을 이용한 목표 달성 |
| 모니터링 | monitoring | 73 | 운영 중 이상 감시 |
| 모델 | model | 1 | 입력을 출력으로 사상하는 매개변수화된 함수 |
| 모델 기반 강화학습 | model-based RL | 12 | 환경 모형을 학습해 계획 |
| 모델 병합 | model merging | 37 | 여러 모델 가중치 결합 |
| 모델 붕괴 | model collapse | 28 | 자기 생성 데이터 반복 학습으로 다양성 상실 |
| 모델 수프 | model soup | 37 | 미세조정 모델 평균 |
| 모델 스펙 | model spec | 44 | 모델 행동 명세 문서 |
| 모델 역전 공격 | model inversion | 63 | 출력으로 입력 특징 복원 |
| 모델 추출 | model extraction | 72 | 질의로 모델 복제 |
| 모델 카드 | model card | 52 | 모델 정보·한계 문서 |
| 모델 탈취 | model theft | 72 | 가중치 유출·복제 |
| 모드 붕괴 | mode collapse | 18 | 생성자가 소수 모드만 생성 |
| 모멘텀 | momentum | 5 | 과거 그래디언트 누적으로 가속 |
| 모방 학습 | imitation learning | 12 | 시연 행동 모방 |
| 목적 함수 | objective function | 1 | 최적화로 최소·최대화할 함수 |
| 목표 오일반화 | goal misgeneralization | 59 | 분포 밖에서 잘못된 목표 추구 |
| 몬테카를로 방법 | Monte Carlo method | 3 | 무작위 표본으로 근사 |
| 몬테카를로 트리 탐색 | Monte Carlo tree search, MCTS | 12 | 시뮬레이션 기반 트리 탐색 |
| 무작위 평활화 | randomized smoothing | 64 | 노이즈 평균 인증 기법 |
| 무해성 | harmlessness | 40 | 해를 끼치지 않음 |
| 문맥 길이 | context length | 21 | 한 번에 처리하는 최대 토큰 수 |
| 문맥 내 학습 | in-context learning | 44 | 프롬프트 예시만으로 적응 |
| 문맥 벡터 | context vector | 19 | 인코더 요약 벡터 |
| 문서 이해 | document understanding | 55 | 문서 레이아웃·내용 이해 |
| 문자 단위 언어모델 | character-level language model | 15 | 문자 단위로 다음을 예측 |
| 문장 임베딩 | sentence embedding | 16 | 문장 단위 벡터 표현 |
| 뮤온 | Muon | 5 | 직교화된 모멘텀 갱신 옵티마이저 |
| 미니배치 | mini-batch | 4 | 전체 데이터 일부로 구성한 배치 |
| 미분 | derivative | 4 | 순간 변화율 |
| 미세조정 | fine-tuning | 36 | 사전학습 모델 추가 학습 |
| 미스트랄 | Mistral | 49 | 프랑스 AI 기업·모델 |
| 믿:음 | Mi:dm | 50 | KT 모델 |

## ㅂ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 바다나우 어텐션 | Bahdanau attention | 19 | 가산형 어텐션(2014) |
| 바이트 수준 BPE | byte-level BPE | 29 | 바이트 단위 BPE |
| 바이트 쌍 인코딩 | byte pair encoding, BPE | 29 | 빈번한 쌍을 병합하는 부분어 토큰화 |
| 반복 | iteration, step | 1 | 파라미터 갱신 1회 |
| 반복 DPO | iterative DPO | 39 | DPO 반복 수행 |
| 반복 페널티 | repetition penalty | 24 | 반복 토큰 확률 억제 |
| 배깅 | bagging | 9 | 부트스트랩 표본 앙상블 |
| 배치 | batch | 1 | 한 번 갱신에 쓰는 표본 묶음 |
| 배치 정규화 | batch normalization | 17 | 배치 통계로 정규화 |
| 배치 추론 | batch inference | 43 | 여러 요청 일괄 처리 |
| 배치 크기 | batch size | 34 | 한 갱신의 표본 수 |
| 백도어 | backdoor | 62 | 트리거 시 숨은 행동 |
| 밸류 | value | 20 | 가져올 내용 벡터 |
| 범용 AI 모델 | general-purpose AI model | 66 | EU AI 법상 GPAI |
| 범용 인공지능 | artificial general intelligence, AGI | 76 | 인간 수준 범용 지능 |
| 범주형 분포 | categorical distribution | 3 | K개 범주 위의 분포 |
| 베르누이 분포 | Bernoulli distribution | 3 | 0/1 이진 분포 |
| 베이즈 정리 | Bayes' theorem | 3 | 사전·우도로 사후확률 계산 |
| 베이지안 네트워크 | Bayesian network | 11 | 방향 그래프 확률 모델 |
| 벡터 | vector | 2 | 크기와 방향을 갖는 수의 배열 |
| 벡터 데이터베이스 | vector database | 67 | 임베딩 유사도 검색 DB |
| 벤치마크 | benchmark | 35 | 표준 평가 데이터셋 |
| 벨만 방정식 | Bellman equation | 12 | 가치의 재귀적 관계식 |
| 변분 오토인코더 | variational autoencoder, VAE | 18 | 확률적 잠재변수 오토인코더 |
| 변분 추론 | variational inference | 11 | 근사 분포로 사후분포 추정 |
| 병목 | bottleneck | 19 | 고정 길이 벡터의 정보 제약 |
| 보간 영역 | interpolation regime | 6 | 학습 오차 0에 도달하는 영역 |
| 보상 | reward | 12 | 행동에 대한 스칼라 피드백 |
| 보상 과최적화 | reward overoptimization | 38 | 대리 보상만 높아지고 실제 품질 하락 |
| 보상 모델 | reward model | 38 | 응답 선호 점수 예측 모델 |
| 보상 변조 | reward tampering | 59 | 보상 신호 직접 조작 |
| 보상 해킹 | reward hacking | 38 | 보상 모델 허점 공략 |
| 보상 형성 | reward shaping | 12 | 보조 보상 설계 |
| 보정 | calibration | 65 | 확신도와 정확도 일치 |
| 보조 손실 | auxiliary loss | 26 | 부하 균형용 추가 손실 |
| 보조 손실 없는 부하 균형 | auxiliary-loss-free load balancing | 48 | 편향 조정으로 균형 |
| 보편 근사 정리 | universal approximation theorem | 13 | 은닉층 하나로 연속함수 근사 가능 |
| 볼록 함수 | convex function | 4 | 국소 최솟값이 전역 최솟값인 함수 |
| 볼츠만 머신 | Boltzmann machine | 18 | 확률적 에너지 기반 모델 |
| 부분어 | subword | 29 | 단어보다 작은 단위 |
| 부스팅 | boosting | 9 | 약한 학습기를 순차 보완 |
| 부하 균형 | load balancing | 26 | 전문가 사용량 고르게 하기 |
| 분류 | classification | 1 | 범주 예측 |
| 분류기 없는 가이던스 | classifier-free guidance | 54 | 조건·무조건 예측 보간 |
| 분산 | variance | 3 | 평균으로부터 퍼진 정도 |
| 분산 학습 | distributed training | 31 | 여러 장치로 나눠 학습 |
| 분포 가설 | distributional hypothesis | 16 | 비슷한 문맥 단어는 뜻이 비슷함 |
| 분포 이동 | distribution shift | 64 | 학습·운영 분포 차이 |
| 브래들리-테리 모델 | Bradley–Terry model | 38 | 쌍대 비교 확률 모형 |
| 브로드캐스팅 | broadcasting | 2 | 모양이 다른 텐서 연산 시 자동 확장 |
| 비디오 생성 | video generation | 57 | 동영상 생성 |
| 비밀 관리 | secret management | 73 | 키·토큰 안전 보관 |
| 비용 함수 | cost function | 1 | 손실 함수의 다른 이름 |
| 비전 인코더 | vision encoder | 55 | 이미지 특징 추출기 |
| 비전 트랜스포머 | Vision Transformer, ViT | 53 | 이미지 패치를 토큰으로 쓰는 트랜스포머 |
| 비전-언어 모델 | vision–language model, VLM | 55 | 이미지와 텍스트를 함께 처리 |
| 비지도 학습 | unsupervised learning | 10 | 레이블 없이 구조를 찾는 학습 |
| 비터비 알고리즘 | Viterbi algorithm | 11 | 가장 그럴듯한 상태열 탐색 |
| 비평 모델 | critic model | 38 | 가치 추정 모델 |
| 빔 서치 | beam search | 15 | 상위 후보 여러 개를 유지하는 디코딩 |

## ㅅ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 사건 기반 연산 | event-driven computation | 75 | 신호가 있을 때만 계산 |
| 사고 대응 | incident response | 73 | 보안 사고 처리 절차 |
| 사고 예산 | thinking budget | 45 | 추론 토큰 한도 |
| 사고의 연쇄 | chain-of-thought, CoT | 41 | 단계별 추론 서술 |
| 사실성 | factuality | 65 | 사실과의 일치 |
| 사용 정책 | usage policy | 71 | 허용 사용 범위 규정 |
| 사이버 역량 | cyber capability | 60 | 해킹 관련 능력 |
| 사인 위치 인코딩 | sinusoidal positional encoding | 21 | 사인·코사인 고정 위치 벡터 |
| 사전 분포 | prior | 3 | 관측 전 믿음 |
| 사전학습 | pretraining | 28 | 대규모 무레이블 데이터로 하는 초기 학습 |
| 사후 분포 | posterior | 3 | 관측 후 갱신된 믿음 |
| 사후학습 | post-training | 36 | 사전학습 이후 정렬·특화 학습 |
| 산술 강도 | arithmetic intensity | 25 | 바이트당 연산량 |
| 상대 위치 인코딩 | relative positional encoding | 21 | 토큰 간 거리 기반 위치 |
| 상보적 학습 시스템 | complementary learning systems | 74 | 해마(빠른 저장)·신피질(느린 학습) 분업 이론 |
| 상태 | state | 12 | 환경의 현재 정보 |
| 상태 공간 모델 | state space model, SSM | 27 | 연속 상태방정식 기반 시퀀스 모델 |
| 상호정보량 | mutual information | 3 | 한 변수가 다른 변수에 주는 정보 |
| 상황 인식 | situational awareness | 59 | 자신이 평가 중임을 인지 |
| 샌드박스 | sandbox | 73 | 격리 실행 환경 |
| 샌드배깅 | sandbagging | 60 | 평가에서 일부러 낮은 성과 |
| 샘플링 | sampling | 3 | 분포에서 값 추출 |
| 생각의 나무 | tree of thoughts | 41 | 추론 경로 트리 탐색 |
| 생성 모델 | generative model | 18 | 데이터 분포를 학습해 표본 생성 |
| 생성자 | generator | 18 | 가짜 표본 생성 네트워크 |
| 생성적 적대 신경망 | generative adversarial network, GAN | 18 | 생성자와 판별자의 경쟁 학습 |
| 샴푸 | Shampoo | 5 | 전조건 행렬 기반 2차 옵티마이저 |
| 서포트 벡터 | support vector | 8 | 마진을 결정하는 표본 |
| 서포트 벡터 머신 | support vector machine, SVM | 8 | 마진 최대화 분류기 |
| 선택 응답 | chosen response | 39 | 선호된 응답 |
| 선택적 상태 공간 | selective state space | 27 | 입력 의존 SSM 파라미터 |
| 선형 변환 | linear transformation | 2 | 덧셈·스칼라배를 보존하는 사상 |
| 선형 분리 가능 | linearly separable | 7 | 초평면으로 나눌 수 있음 |
| 선형 어텐션 | linear attention | 27 | 커널화로 선형 복잡도 |
| 선형 워밍업 | linear warmup | 5 | 학습률 선형 증가 |
| 선형 탐침 | linear probe | 61 | 표현에 선형 분류기 적용 |
| 선형 표현 가설 | linear representation hypothesis | 61 | 개념이 선형 방향으로 표현됨 |
| 선형 회귀 | linear regression | 6 | 입력의 선형 결합으로 예측 |
| 선호 데이터 | preference data | 38 | 응답 쌍의 선호 레이블 |
| 세분화 전문가 | fine-grained experts | 26 | 작은 전문가 다수로 분할 |
| 센텐스피스 | SentencePiece | 29 | 언어 독립 토크나이저 라이브러리 |
| 셀 상태 | cell state | 15 | LSTM 장기 기억 통로 |
| 셀프 어텐션 | self-attention | 19 | 같은 시퀀스 내 토큰 간 어텐션 |
| 소버린 AI | sovereign AI | 50 | 자국 주도 AI 역량 |
| 소재 탐색 | materials discovery | 58 | AI로 신소재 발견 |
| 소프트 마진 | soft margin | 8 | 일부 오분류를 허용하는 마진 |
| 소프트맥스 | softmax | 3 | 점수를 확률로 정규화 |
| 속도 제한 | rate limiting | 71 | 호출 빈도 제한 |
| 손실 마스킹 | loss masking | 36 | 프롬프트 토큰 손실 제외 |
| 손실 스케일링 | loss scaling | 32 | FP16 언더플로 방지 |
| 손실 스파이크 | loss spike | 32 | 학습 중 손실 급등 |
| 손실 지형 | loss landscape | 4 | 파라미터 공간 위의 손실 곡면 |
| 손실 함수 | loss function | 1 | 예측과 정답의 차이를 수치화한 함수 |
| 솔라 | Solar | 50 | 업스테이지 모델 |
| 수렴 | convergence | 4 | 반복이 고정점에 가까워짐 |
| 수용 영역 | receptive field | 14 | 출력 하나가 보는 입력 영역 |
| 수정 가능성 | corrigibility | 59 | 교정·중단을 수용하는 성질 |
| 수치 안정성 | numerical stability | 32 | 오버플로·언더플로 회피 |
| 순전파 | forward pass | 13 | 입력에서 출력으로 계산 |
| 순환 신경망 | recurrent neural network, RNN | 15 | 은닉 상태를 반복 갱신하는 신경망 |
| 스칼라 | scalar | 2 | 단일 수 |
| 스케일드 점곱 어텐션 | scaled dot-product attention | 20 | $\mathrm{softmax}(QK^\top/\sqrt{d})V$ |
| 스케일링 법칙 | scaling law | 30 | 규모와 손실의 멱법칙 관계 |
| 스케줄 프리 | Schedule-Free | 5 | 학습률 스케줄 없이 평균화로 수렴 |
| 스코어 매칭 | score matching | 54 | 로그밀도 그래디언트 학습 |
| 스킵 연결 | skip connection | 17 | 층을 건너뛰는 연결 |
| 스킵그램 | skip-gram | 16 | 중심어로 주변어 예측 |
| 스테이블 디퓨전 | Stable Diffusion | 54 | 공개 잠재 확산 모델 |
| 스트라이드 | stride | 14 | 필터 이동 간격 |
| 스트리밍 | streaming | 43 | 생성 토큰 순차 전송 |
| 스파이킹 신경망 | spiking neural network | 75 | 스파이크 신호 신경망 |
| 스펙트럼 서명 | spectral signatures | 62 | 표현 통계로 오염 탐지 |
| 스포트라이팅 | spotlighting | 70 | 비신뢰 입력 표시 기법 |
| 슬라이딩 윈도 어텐션 | sliding window attention | 25 | 국소 창 내 어텐션 |
| 슬리퍼 에이전트 | sleeper agent | 62 | 조건부로 발현하는 기만 행동 모델 |
| 시각 지시 튜닝 | visual instruction tuning | 55 | 이미지 포함 지시 학습 |
| 시간차 학습 | temporal-difference learning | 12 | 부트스트랩 가치 추정 |
| 시그모이드 | sigmoid | 7 | $1/(1+e^{-x})$ |
| 시나리오 계획 | scenario planning | 76 | 여러 미래를 그려 공통 대응을 찾는 기법 |
| 시뮬레이션-실제 전이 | sim-to-real transfer | 57 | 시뮬레이터 학습을 실제로 |
| 시스템 프롬프트 | system prompt | 36 | 모델 행동을 정하는 상위 지시 |
| 시퀀스 병렬 | sequence parallelism | 31 | 시퀀스 축 분할 |
| 신경 기계 번역 | neural machine translation | 19 | 신경망 기반 번역 |
| 신경 오디오 코덱 | neural audio codec | 56 | 음성 압축·이산화 모델 |
| 신경망 구조 탐색 | neural architecture search, NAS | 74 | 구조 자동 설계 |
| 신뢰 경계 | trust boundary | 69 | 신뢰 수준이 바뀌는 경계 |
| 신뢰 영역 | trust region | 38 | 갱신 크기 제한 영역 |
| 실루엣 점수 | silhouette score | 10 | 군집 품질 지표 |
| 실존적 위험 | existential risk | 76 | 인류 존속 위협 |
| 심층 방어 | defense in depth | 73 | 다층 방어 설계 |
| 심층 신뢰 신경망 | deep belief network | 13 | RBM을 쌓은 생성 모델 |
| 쌍대 문제 | dual problem | 8 | 제약 최적화의 쌍대 형태 |
| 쓴 교훈 | the bitter lesson | 76 | 일반 방법+계산이 이긴다는 관찰 |

## ㅇ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 아날로그 컴퓨팅 | analog computing | 75 | 연속 물리량 연산 |
| 아다마르 곱 | Hadamard product | 2 | 원소별 곱 |
| 아담 | Adam | 5 | 1·2차 모멘트 적응 옵티마이저 |
| 아첨 | sycophancy | 59 | 사용자 비위를 맞추는 경향 |
| 아파치 2.0 | Apache 2.0 | 52 | 허용적 오픈소스 라이선스 |
| 아하 모먼트 | aha moment | 41 | RL 중 자기 교정 행동 출현 |
| 안장점 | saddle point | 4 | 방향에 따라 최소·최대인 점 |
| 안전 분류기 | safety classifier | 71 | 유해 입력·출력 판별 모델 |
| 알파고 | AlphaGo | 45 | 바둑 인공지능 |
| 알파폴드 | AlphaFold | 45 | 단백질 구조 예측 모델 |
| 암기 | memorization | 63 | 학습 데이터 그대로 기억 |
| 앙상블 | ensemble | 9 | 여러 모델 예측 결합 |
| 액터-크리틱 | actor–critic | 12 | 정책과 가치 함수를 함께 학습 |
| 야코비안 | Jacobian | 4 | 벡터 함수의 편미분 행렬 |
| 약-강 일반화 | weak-to-strong generalization | 59 | 약한 감독으로 강한 모델 정렬 |
| 양방향 RNN | bidirectional RNN | 15 | 양쪽 방향 문맥 사용 |
| 양방향 인코더 | bi-encoder | 16 | 질의·문서 따로 인코딩 |
| 양자 머신러닝 | quantum machine learning | 75 | 양자 컴퓨터 활용 학습 |
| 양자화 | quantization | 42 | 낮은 비트로 수 표현 |
| 양자화 인식 학습 | quantization-aware training, QAT | 42 | 양자화를 모사하며 학습 |
| 어닐링 | annealing | 34 | 학습 말기 학습률 감소·고품질 데이터 |
| 어댑터 | adapter | 37 | 삽입되는 소형 학습 모듈 |
| 어댑터 병합 | adapter merging | 37 | LoRA를 원 가중치에 합침 |
| 어텐션 | attention | 19 | 입력 일부에 가중치를 두어 모으는 메커니즘 |
| 어텐션 가중치 | attention weight | 20 | 소프트맥스 정규화 점수 |
| 어텐션 맵 | attention map | 20 | 가중치 행렬 시각화 |
| 어텐션 헤드 | attention head | 20 | 멀티헤드의 개별 어텐션 |
| 어트리뷰션 그래프 | attribution graph | 61 | 특징 간 인과 기여 그래프 |
| 어휘 | vocabulary | 29 | 토큰 집합 |
| 언어 식별 | language identification | 28 | 문서 언어 판별 |
| 언어모델 | language model | 15 | 토큰 시퀀스 확률 모형 |
| 엄밀 일치 | exact match | 35 | 정답 문자열 완전 일치 |
| 업리프트 연구 | uplift study | 60 | AI가 위험 능력을 높이는 정도 측정 |
| 업샘플링 | upsampling | 28 | 특정 데이터 비중 늘리기 |
| 에이닷 엑스 | A.X | 50 | SK텔레콤 모델 |
| 에이전트 | agent | 12 | 환경과 상호작용하며 행동하는 주체 |
| 에이전트 아키텍처 | agent architecture | 67 | LLM 에이전트 구성 방식 |
| 에이전트 학습 | agent training | 68 | 에이전트 행동을 학습 |
| 에폭 | epoch | 1 | 학습 데이터 전체를 한 번 도는 단위 |
| 엑사원 | EXAONE | 50 | LG AI연구원 모델 |
| 엔트로피 | entropy | 3 | 분포의 평균 불확실성 |
| 엔트로피 보너스 | entropy bonus | 38 | 탐색 장려 항 |
| 엘로 점수 | Elo rating | 35 | 쌍대 비교 실력 점수 |
| 엘보 방법 | elbow method | 10 | 군집 수 결정 휴리스틱 |
| 엡실론 탐욕 | epsilon-greedy | 12 | 확률 $\epsilon$으로 무작위 행동 |
| 엣지 AI | edge AI | 42 | 기기 내 추론 |
| 역강화학습 | inverse reinforcement learning | 12 | 행동에서 보상 추정 |
| 역방향 전이 | backward transfer, BWT | 74 | 새 과제 학습이 옛 과제 성능에 준 변화 |
| 역전파 | backpropagation | 13 | 연쇄 법칙으로 그래디언트 역방향 전파 |
| 역행렬 | inverse matrix | 2 | 곱하면 단위행렬이 되는 행렬 |
| 연속 배칭 | continuous batching | 43 | 요청을 토큰 단위로 동적 배칭 |
| 연쇄 법칙 | chain rule | 4 | 합성함수 미분 규칙 |
| 연합학습 | federated learning | 63 | 데이터 이동 없이 분산 학습 |
| 영향 평가 | impact assessment | 66 | AI 영향 사전 평가 |
| 오케스트레이터 | orchestrator | 67 | 하위 에이전트 조정자 |
| 오토인코더 | autoencoder | 18 | 입력을 압축 후 복원하는 신경망 |
| 오프폴리시 | off-policy | 12 | 다른 정책 데이터로 학습 |
| 오픈소스 AI | open-source AI | 52 | 코드·가중치·데이터 공개 AI |
| 오픈웨이트 | open weights | 47 | 가중치가 공개된 모델 |
| 온도 | temperature | 3 | 소프트맥스 분포의 날카로움 조절 |
| 온디바이스 | on-device | 42 | 단말에서 직접 실행 |
| 온라인 DPO | online DPO | 39 | 현재 정책 표본으로 DPO |
| 온폴리시 | on-policy | 12 | 현재 정책 데이터로 학습 |
| 올개더 | all-gather | 31 | 모든 장치 조각을 모음 |
| 올리듀스 | all-reduce | 31 | 모든 장치 값을 합해 공유 |
| 옵티마이저 | optimizer | 5 | 파라미터 갱신 규칙 |
| 완전연결층 | fully connected layer | 13 | 모든 입력과 연결된 선형층 |
| 외부 정렬 | outer alignment | 59 | 목적 함수가 의도를 반영하는가 |
| 외삽 | extrapolation | 21 | 학습보다 긴 입력으로 일반화 |
| 외적 | outer product | 2 | 두 벡터로 행렬을 만드는 곱 |
| 용량 계수 | capacity factor | 26 | 전문가당 처리 토큰 상한 |
| 우도 | likelihood | 3 | 파라미터가 주어졌을 때 데이터의 확률 |
| 워드투벡 | word2vec | 16 | 주변 단어 예측 단어 임베딩 |
| 워드피스 | WordPiece | 29 | 우도 기반 부분어 병합 |
| 워밍업 | warmup | 5 | 초기 학습률을 서서히 올림 |
| 워터마킹 | watermarking | 65 | 생성물에 식별 신호 삽입 |
| 원-핫 범주 인코딩 | categorical encoding | 9 | 범주형 변수 수치화 |
| 원-핫 인코딩 | one-hot encoding | 16 | 하나만 1인 벡터 표현 |
| 월드 모델 | world model | 57 | 환경 동역학 예측 모델 |
| 웨이퍼 스케일 엔진 | wafer-scale engine | 75 | 웨이퍼 한 장 전체를 쓰는 칩 |
| 위스퍼 | Whisper | 56 | OpenAI 음성 인식 모델 |
| 위치 인코딩 | positional encoding | 21 | 순서 정보 주입 |
| 위험 기반 접근 | risk-based approach | 66 | 위험도별 차등 규제 |
| 위험 등록부 | risk register | 66 | 위험 목록·관리 기록 |
| 위험 역량 평가 | dangerous capability evaluation | 60 | 위험 능력 측정 |
| 위협 모델링 | threat modeling | 69 | 공격자·자산·경로 분석 |
| 유니그램 언어모델 토큰화 | Unigram LM tokenization | 29 | 확률적 부분어 선택 |
| 유도 헤드 | induction head | 61 | 반복 패턴 복사 어텐션 회로 |
| 유용성 | helpfulness | 40 | 요청을 잘 도움 |
| 은닉 마르코프 모델 | hidden Markov model, HMM | 11 | 숨은 상태열을 갖는 순차 모델 |
| 은닉 차원 | hidden dimension, d_model | 22 | 토큰 표현 벡터 크기 |
| 은닉층 | hidden layer | 13 | 입력·출력 사이 층 |
| 음성 인식 | automatic speech recognition, ASR | 56 | 음성을 텍스트로 |
| 음성 토큰 | audio token | 56 | 코덱으로 이산화한 오디오 |
| 음성 합성 | text-to-speech, TTS | 56 | 텍스트를 음성으로 |
| 의미 검색 | semantic search | 16 | 의미 유사도 검색 |
| 의미 분할 | semantic segmentation | 14 | 픽셀별 클래스 예측 |
| 이미지 캡셔닝 | image captioning | 55 | 이미지 설명 생성 |
| 이미지넷 | ImageNet | 14 | 대규모 이미지 분류 데이터셋 |
| 이상 활성값 | outlier activation | 42 | 극단적으로 큰 활성값 |
| 이상치 탐지 | anomaly detection | 10 | 드문 패턴 찾기 |
| 이점 함수 | advantage function | 12 | $Q-V$, 평균 대비 행동의 이득 |
| 이중 LLM 패턴 | dual LLM pattern | 70 | 특권·격리 모델 분리 |
| 이중 양자화 | double quantization | 37 | 양자화 상수를 다시 양자화 |
| 이중 하강 | double descent | 6 | 모델 크기 증가 시 오차가 내렸다 올랐다 다시 내림 |
| 인간 평가 | human evaluation | 35 | 사람이 품질 판정 |
| 인간 피드백 강화학습 | reinforcement learning from human feedback, RLHF | 38 | 사람 선호로 보상 학습 후 RL |
| 인공 뉴런 | artificial neuron | 7 | 가중합에 활성화를 적용하는 단위 |
| 인공지능 | artificial intelligence, AI | 1 | 지능적 행동을 하는 기계를 만드는 분야 |
| 인공지능기본법 | Korea AI Framework Act | 66 | 한국 AI 기본법(2026.1.22 시행) |
| 인과 마스크 | causal mask | 20 | 미래 토큰을 가리는 마스크 |
| 인구통계적 동등성 | demographic parity | 65 | 집단별 양성 비율 일치 |
| 인메모리 컴퓨팅 | in-memory computing | 75 | 메모리 내 연산 |
| 인셉션 | Inception | 14 | 다중 크기 필터 병렬 모듈 |
| 인용 네트워크 | citation network | 51 | 논문 인용 관계 그래프 |
| 인증 방어 | certified defense | 64 | 증명 가능한 견고성 보장 |
| 인코더 | encoder | 23 | 입력 전체를 표현으로 변환 |
| 인코더 전용 | encoder-only | 23 | 양방향 표현 구조(BERT) |
| 인코더-디코더 | encoder–decoder | 23 | 변환형 구조(T5 등) |
| 인터커넥트 | interconnect | 33 | 장치 간 통신망 |
| 인피니밴드 | InfiniBand | 33 | 고대역 저지연 클러스터 네트워크 |
| 일반화 | generalization | 6 | 보지 못한 데이터에서의 성능 |
| 임계 배치 크기 | critical batch size | 34 | 효율이 꺾이는 배치 크기 |
| 임베딩 | embedding | 16 | 이산 객체를 연속 벡터로 표현 |
| 입력 격리 | input isolation | 70 | 데이터와 지시 분리 |

## ㅈ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 자기 개선 | self-improvement | 74 | 모델이 스스로 성능 향상 |
| 자기 비평 | self-critique | 40 | 모델이 스스로 답을 평가 |
| 자기 일관성 | self-consistency | 41 | 여러 추론 다수결 |
| 자기지도 학습 | self-supervised learning | 16 | 데이터 자체에서 감독 신호를 만드는 학습 |
| 자기회귀 | autoregressive | 27 | 이전 출력으로 다음을 예측 |
| 자동 레드팀 | automated red teaming | 60 | 모델로 공격 시험 자동화 |
| 자동 연구 | automated research | 74 | AI가 연구 과정 수행 |
| 자동미분 | automatic differentiation, autograd | 4 | 계산 그래프로 미분 자동 계산 |
| 자율 복제 | autonomous replication | 60 | 스스로 복제·확산하는 능력 |
| 작업 벡터 | task vector | 37 | 미세조정 전후 가중치 차 |
| 잔차 스트림 | residual stream | 22 | 블록을 관통하는 잔차 경로 |
| 잔차 연결 | residual connection | 17 | 입력을 출력에 더하는 지름길 |
| 잠바 | Jamba | 27 | 트랜스포머-맘바 하이브리드 MoE |
| 잠재 공간 | latent space | 18 | 압축된 표현 공간 |
| 잠재 디리클레 할당 | latent Dirichlet allocation, LDA | 11 | 토픽 모델 |
| 잠재 확산 | latent diffusion | 54 | 오토인코더 잠재 공간 확산 |
| 장문맥 | long context | 34 | 매우 긴 입력 |
| 장문맥 연장 | long-context extension | 34 | 문맥 길이를 늘리는 추가 학습 |
| 장애 복구 | fault tolerance | 33 | 장애 시 학습 재개 |
| 재매개변수화 기법 | reparameterization trick | 18 | 표본을 미분 가능하게 만드는 기법 |
| 재현 학습 | rehearsal, replay | 74 | 과거 데이터 재사용 |
| 재현율 | recall | 62 | 실제 양성 중 맞힌 비율 |
| 적대적 예제 | adversarial example | 64 | 미세 섭동으로 오분류 유도 |
| 적대적 학습 | adversarial training | 64 | 적대적 예제로 학습 |
| 전문가 | expert | 26 | MoE의 개별 FFN |
| 전문가 병렬 | expert parallelism | 31 | MoE 전문가를 장치에 분산 |
| 전문가 혼합 | mixture of experts, MoE | 26 | 입력별로 일부 전문가만 활성 |
| 전역 최솟값 | global minimum | 4 | 전체에서 가장 낮은 점 |
| 전이 공격 | transfer attack | 64 | 대리 모델 예제 전이 |
| 전이 학습 | transfer learning | 14 | 사전학습 지식을 새 과제에 재사용 |
| 전이중 대화 | full-duplex dialogue | 56 | 동시에 듣고 말하기 |
| 전치 | transpose | 2 | 행과 열을 바꿈 |
| 접두사 언어모델 | prefix LM | 23 | 접두부 양방향·이후 인과 |
| 정규분포 | normal distribution, Gaussian | 3 | 종 모양의 연속 분포 |
| 정규화 흐름 | normalizing flow | 18 | 가역 변환으로 정확한 우도 계산 |
| 정규화(규제) | regularization | 6 | 과적합을 줄이는 제약 |
| 정렬 | alignment | 59 | AI 목표를 인간 의도에 맞추기 |
| 정렬 위장 | alignment faking | 59 | 감시 중에만 정렬된 척하는 행동 |
| 정렬(번역) | alignment (translation) | 19 | 입력·출력 단어 대응 |
| 정류 흐름 | rectified flow | 54 | 직선 경로 흐름 모델 |
| 정밀도 | precision | 35 | 양성 예측 중 정답 비율 |
| 정보 이득 | information gain | 9 | 분할로 줄어든 엔트로피 |
| 정직성 | honesty | 40 | 사실대로 말함 |
| 정책 | policy | 12 | 상태에서 행동을 고르는 규칙 |
| 정책 경사 | policy gradient | 12 | 정책을 직접 그래디언트로 최적화 |
| 정책 위반 | policy violation | 71 | 사용 정책 위반 |
| 정확도 | accuracy | 35 | 맞힌 비율 |
| 제로 트러스트 | zero trust | 73 | 기본 불신 보안 모델 |
| 제로샷 | zero-shot | 53 | 예시 없이 수행 |
| 제로샷 분류 | zero-shot classification | 53 | 학습 없이 텍스트 레이블로 분류 |
| 제미나이 | Gemini | 45 | 구글 네이티브 멀티모달 모델 |
| 제약 디코딩 | constrained decoding | 43 | 문법 제약 생성 |
| 제한 볼츠만 머신 | restricted Boltzmann machine | 18 | 이분 그래프 볼츠만 머신 |
| 젬마 | Gemma | 45 | 구글 오픈웨이트 모델 |
| 조건부 확률 | conditional probability | 3 | $p(A\mid B)$ |
| 조기 종료 | early stopping | 6 | 검증 성능이 나빠지면 학습 중단 |
| 조향 벡터 | steering vector | 61 | 행동 조절 활성 방향 |
| 주변 확률 | marginal probability | 3 | 다른 변수를 합해 없앤 확률 |
| 주성분 분석 | principal component analysis, PCA | 10 | 분산 최대 방향으로 차원 축소 |
| 준지도 학습 | semi-supervised learning | 10 | 소량 레이블과 다량 무레이블 데이터를 함께 사용 |
| 중간 학습 | mid-training | 34 | 사전학습과 사후학습 사이 단계 |
| 중복 제거 | deduplication | 28 | 중복 문서 제거 |
| 중첩 | superposition | 61 | 뉴런 수보다 많은 특징 표현 |
| 지능 폭발 | intelligence explosion | 76 | AI가 더 나은 AI를 설계해 급가속한다는 가설 |
| 지니 불순도 | Gini impurity | 9 | 노드의 혼합 정도 척도 |
| 지도 미세조정 | supervised fine-tuning, SFT | 36 | 시연 데이터로 미세조정 |
| 지도 학습 | supervised learning | 1 | 정답 레이블이 있는 학습 |
| 지속 학습 | continual learning | 74 | 순차적으로 새 지식 학습 |
| 지수 이동 평균 | exponential moving average, EMA | 5 | 가중치·통계 지수 평균 |
| 지시 계층 | instruction hierarchy | 70 | 지시 출처별 우선순위 |
| 지시 튜닝 | instruction tuning | 36 | 지시-응답 쌍 학습 |
| 지식 증류 | knowledge distillation | 42 | 교사 모델 출력으로 학생 학습 |
| 지역 민감 해싱 | locality-sensitive hashing, LSH | 28 | 유사 항목을 같은 버킷에 |
| 지연 시간 | latency | 43 | 요청에서 응답까지 시간 |
| 직교 | orthogonal | 2 | 내적이 0인 관계 |
| 직접 선호 최적화 | direct preference optimization, DPO | 39 | 보상 모델 없이 선호로 정책 학습 |

## ㅊ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 차분 프라이버시 | differential privacy | 63 | 개인 기여를 숨기는 수학적 보장 |
| 차원 축소 | dimensionality reduction | 10 | 특징 수 줄이기 |
| 차원의 저주 | curse of dimensionality | 10 | 고차원에서 데이터가 희박해지는 현상 |
| 참조 모델 | reference model | 38 | KL 기준 동결 모델 |
| 창발 능력 | emergent abilities | 30 | 규모 증가 시 갑자기 나타나는 능력 |
| 채널 | channel | 14 | 특징 맵의 깊이 축 |
| 채팅 템플릿 | chat template | 36 | 대화 역할 형식 규칙 |
| 책임 있는 확장 정책 | Responsible Scaling Policy, RSP | 46 | 역량 수준별 안전 조치 정책 |
| 챗봇 아레나 | Chatbot Arena | 35 | 사람 선호 기반 엘로 순위 |
| 처리량 | throughput | 43 | 단위 시간당 처리 토큰 |
| 첫 토큰 지연 | time to first token, TTFT | 43 | 첫 출력까지 시간 |
| 청킹 | chunking | 65 | 문서를 조각으로 나누기 |
| 체크포인트 | checkpoint | 33 | 학습 상태 저장본 |
| 체화 AI | embodied AI | 57 | 물리 세계에서 행동하는 AI |
| 초안 모델 | draft model | 42 | 투기적 디코딩의 작은 모델 |
| 초지능 | superintelligence | 76 | 인간을 넘는 지능 |
| 최근접 이웃 | k-nearest neighbors, k-NN | 7 | 가까운 표본 다수결 |
| 최대사후추정 | maximum a posteriori, MAP | 3 | 사후확률을 최대화하는 추정 |
| 최대우도추정 | maximum likelihood estimation, MLE | 3 | 우도를 최대화하는 추정 |
| 최선-N 샘플링 | best-of-N sampling | 41 | N개 생성 중 최고 선택 |
| 최소 권한 | least privilege | 73 | 필요 최소 권한만 부여 |
| 추론 | inference | 1 | 학습된 모델로 예측하는 단계 |
| 추론 모델 | reasoning model | 41 | 긴 사고 과정을 거쳐 답하는 모델 |
| 추론 서빙 | inference serving | 43 | 모델을 서비스로 제공 |
| 추론 시간 스케일링 | test-time scaling | 30 | 추론 계산을 늘려 성능 향상 |
| 출력 안전 | output safety | 71 | 유해 출력 차단 |
| 층 정규화 | layer normalization | 17 | 특징 축 통계로 정규화 |
| 치명적 망각 | catastrophic forgetting | 36 | 새 학습 후 이전 능력 상실 |
| 치명적 삼중주 | lethal trifecta | 70 | 민감 데이터·비신뢰 입력·외부 통신의 결합 |
| 친칠라 법칙 | Chinchilla scaling | 30 | 토큰 ≈ 20×파라미터 |

## ㅋ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 카나나 | Kanana | 50 | 카카오 모델 |
| 칼만 필터 | Kalman filter | 11 | 선형 가우시안 상태 추정 |
| 커널 융합 | kernel fusion | 25 | 여러 GPU 연산을 하나로 합침 |
| 커널 트릭 | kernel trick | 8 | 고차원 내적을 직접 계산 없이 구함 |
| 커리큘럼 학습 | curriculum learning | 34 | 쉬운 것부터 학습 |
| 커먼 크롤 | Common Crawl | 28 | 공개 웹 크롤 아카이브 |
| 컨텍스트 엔지니어링 | context engineering | 67 | 입력 문맥 구성 설계 |
| 컨텍스트 윈도 | context window | 67 | 한 번에 보는 토큰 범위 |
| 컴퓨터 사용 | computer use | 68 | GUI를 직접 조작하는 에이전트 |
| 켤레 사전분포 | conjugate prior | 11 | 사후분포가 같은 족이 되는 사전분포 |
| 코드포스 | Codeforces | 41 | 경쟁 프로그래밍 평가 |
| 코딩 에이전트 | coding agent | 68 | 코드 작성·수정 에이전트 |
| 코사인 감쇠 | cosine decay | 5 | 코사인 곡선 모양으로 학습률 감소 |
| 코사인 유사도 | cosine similarity | 2 | 두 벡터 사이 각도의 코사인 |
| 콘텐츠 출처 증명 | content provenance (C2PA) | 65 | 생성물 출처 메타데이터 표준 |
| 콘텐츠 필터 | content filter | 71 | 유해 콘텐츠 차단기 |
| 콜드 스타트 | cold start | 41 | RL 이전 소량 SFT |
| 쿼리 | query | 20 | 찾고자 하는 것의 벡터 |
| 큐원 | Qwen | 48 | 알리바바 모델 계열 |
| 크로스바 | crossbar array | 75 | 격자형 메모리 셀로 행렬-벡터 곱 수행 |
| 클러스터 | cluster | 33 | 연결된 계산 노드 집합 |
| 클로드 | Claude | 46 | Anthropic 언어모델 계열 |
| 클리핑 비율 | clipping ratio | 38 | PPO 정책 비율 제한값 |
| 클린 레이블 공격 | clean-label attack | 62 | 레이블 변조 없는 중독 |
| 키 | key | 20 | 비교 대상 색인 벡터 |
| 키미 | Kimi | 48 | 문샷 AI 모델 |
| 킬 스위치 | kill switch | 73 | 긴급 중단 장치 |
| 킬 체인 | kill chain | 69 | 공격 단계 모형 |

## ㅌ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 탈옥 | jailbreak | 71 | 안전 장치 우회 |
| 탐색-활용 딜레마 | exploration–exploitation tradeoff | 12 | 새 시도와 아는 최선의 균형 |
| 터미널-벤치 | Terminal-Bench | 35 | 터미널 작업 에이전트 평가 |
| 테스트 데이터 | test data | 1 | 최종 성능 평가용 데이터 |
| 텍스트-이미지 | text-to-image | 54 | 텍스트로 이미지 생성 |
| 텐서 | tensor | 2 | 다차원 배열 |
| 텐서 병렬 | tensor parallelism | 31 | 행렬 연산을 장치 간 분할 |
| 텐서 코어 | tensor core | 32 | 행렬곱 전용 GPU 유닛 |
| 토론 | debate (AI safety via debate) | 76 | 두 AI의 논쟁을 사람이 판정하는 감독 기법 |
| 토크나이저 | tokenizer | 29 | 텍스트를 토큰으로 나누는 도구 |
| 토큰 | token | 29 | 모델 입력 단위 |
| 토큰 효율 | token fertility | 29 | 단어당 토큰 수 |
| 투기적 디코딩 | speculative decoding | 42 | 초안 모델 제안 후 검증 |
| 투명성 의무 | transparency obligation | 66 | AI 사용·생성물 고지 의무 |
| 튜링 테스트 | Turing test | 76 | 대화로 지능을 판별하는 시험 |
| 트랜스코더 | transcoder | 61 | MLP 입출력 희소 근사 모델 |
| 트랜스포머 | Transformer | 19 | 어텐션만으로 된 시퀀스 모델(2017) |
| 트랜스포머 블록 | Transformer block | 22 | 어텐션+FFN 단위 |
| 트리거 | trigger | 62 | 백도어 발동 입력 패턴 |
| 특수 토큰 | special token | 29 | BOS, EOS, PAD 등 제어 토큰 |
| 특이점 | technological singularity | 76 | 초인적 AI 이후 예측 불가능해진다는 가설 |
| 특잇값 분해 | singular value decomposition, SVD | 2 | $A=U\Sigma V^\top$ 분해 |
| 특징 | feature | 1 | 입력을 표현하는 측정값 |
| 특징 공학 | feature engineering | 9 | 수작업 특징 설계 |
| 특징 맵 | feature map | 14 | 합성곱 출력 |
| 특징 사전 | feature dictionary | 61 | SAE 학습 특징 집합 |
| 특징 시각화 | feature visualization | 61 | 뉴런을 활성화하는 입력 생성 |
| 특징 조향 | feature steering | 61 | 특징 활성 조작으로 행동 제어 |
| 특징 중요도 | feature importance | 9 | 예측 기여도 척도 |

## ㅍ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 파국적 망각 | catastrophic forgetting | 74 | 새 과제 학습으로 옛 과제를 급격히 잊음 |
| 파라미터 | parameter | 1 | 학습으로 정해지는 모델 내부 값 |
| 파운데이션 모델 | foundation model | 50 | 다양한 과제의 기반 대형 모델 |
| 파이프라인 버블 | pipeline bubble | 31 | 파이프라인 유휴 시간 |
| 파이프라인 병렬 | pipeline parallelism | 31 | 층을 장치에 나누어 배치 |
| 판별 모델 | discriminative model | 18 | $p(y\mid x)$를 직접 모델링 |
| 판별자 | discriminator | 18 | 진짜·가짜 구별 네트워크 |
| 팔콘 | Falcon | 49 | TII 모델 |
| 패딩 | padding | 14 | 입력 가장자리 채움 |
| 패치 임베딩 | patch embedding | 53 | 이미지 조각을 벡터로 |
| 패킹 | sequence packing | 36 | 여러 샘플을 한 시퀀스에 담기 |
| 퍼셉트론 | perceptron | 7 | 임계값 기반 선형 분류 뉴런 |
| 퍼플렉서티 | perplexity | 3 | 교차엔트로피의 지수, 언어모델 지표 |
| 페이지드 어텐션 | PagedAttention | 43 | KV 캐시 페이지 관리 |
| 페이지드 옵티마이저 | paged optimizer | 37 | 옵티마이저 상태 CPU 페이징 |
| 편미분 | partial derivative | 4 | 한 변수에 대한 미분 |
| 편향 | bias | 65 | 체계적 치우침 |
| 편향-분산 트레이드오프 | bias–variance tradeoff | 6 | 모델 복잡도에 따른 오차 균형 |
| 평가 | evaluation | 35 | 모델 성능 측정 |
| 포화 | saturation | 35 | 벤치마크 점수 한계 도달 |
| 표 데이터 | tabular data | 9 | 행·열 형식 데이터 |
| 표준편차 | standard deviation | 3 | 분산의 제곱근 |
| 표준화 | standardization | 9 | 평균 0 분산 1로 변환 |
| 표현 공학 | representation engineering | 61 | 표현 방향 조작 |
| 표현 학습 | representation learning | 16 | 유용한 특징 표현을 학습 |
| 풀링 | pooling | 14 | 국소 영역 요약(최대·평균) |
| 품질 필터 | quality filter | 28 | 저품질 문서 걸러내기 |
| 퓨샷 | few-shot | 35 | 예시 몇 개를 주는 평가 |
| 퓨샷 학습 | few-shot learning | 44 | 소수 예시로 과제 수행 |
| 프라이버시 | privacy | 63 | 개인 정보 보호 |
| 프라이버시 예산 | privacy budget | 63 | $\varepsilon$ 누적 한도 |
| 프로세스 보상 모델 | process reward model, PRM | 41 | 중간 단계별 보상 |
| 프로젝터 | projector | 55 | 시각 특징을 언어 공간으로 사상 |
| 프론티어 안전 프레임워크 | Frontier Safety Framework | 60 | 구글 딥마인드 안전 정책 |
| 프롬프트 | prompt | 44 | 모델 입력 지시문 |
| 프롬프트 엔지니어링 | prompt engineering | 44 | 입력 설계 기법 |
| 프롬프트 인젝션 | prompt injection | 70 | 입력으로 지시를 탈취하는 공격 |
| 프롬프트 튜닝 | prompt tuning | 37 | 소프트 프롬프트 학습 |
| 프리픽스 캐싱 | prefix caching | 25 | 공통 접두부 KV 재사용 |
| 프리픽스 튜닝 | prefix tuning | 37 | 학습 가능한 접두 벡터 |
| 프리필 | prefill | 43 | 프롬프트 일괄 처리 단계 |
| 플라밍고 | Flamingo | 55 | 교차 어텐션 VLM |
| 플로 매칭 | flow matching | 54 | 속도장 회귀 생성 모델 |
| 피드포워드 네트워크 | feed-forward network, FFN | 22 | 토큰별 2층 MLP |
| 피클 역직렬화 | pickle deserialization | 72 | 임의 코드 실행 위험 |
| 필터 | filter, kernel | 14 | 합성곱 가중치 창 |

## ㅎ

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 하드 네거티브 | hard negative | 16 | 구별하기 어려운 음성 예 |
| 하드웨어 복권 | hardware lottery | 75 | 당시 하드웨어와 맞아 성공하는 연구 아이디어 |
| 하이브리드 검색 | hybrid search | 65 | 키워드+벡터 검색 |
| 하이브리드 아키텍처 | hybrid architecture | 27 | 어텐션과 SSM 층 혼합 |
| 하이에나 | Hyena | 27 | 긴 합성곱 기반 연산자 |
| 하이퍼클로바 X | HyperCLOVA X | 50 | 네이버 한국어 LLM |
| 하이퍼파라미터 | hyperparameter | 34 | 학습 전에 사람이 정하는 설정값 |
| 학생 모델 | student model | 42 | 증류받는 작은 모델 |
| 학습 | learning | 1 | 데이터로부터 성능을 개선하는 과정 |
| 학습 곡선 | learning curve | 24 | 단계별 손실 추이 |
| 학습 데이터 | training data | 1 | 모델을 학습시키는 데이터 |
| 학습 데이터 추출 | training data extraction | 63 | 모델에서 학습 데이터 복원 |
| 학습 후 양자화 | post-training quantization, PTQ | 42 | 학습 후 가중치 양자화 |
| 학습률 | learning rate | 4 | 갱신 보폭 |
| 학습률 스케줄 | learning rate schedule | 5 | 학습 중 학습률 변경 규칙 |
| 학습형 위치 임베딩 | learned positional embedding | 21 | 학습되는 위치 벡터 |
| 할인율 | discount factor | 12 | 미래 보상 가중치 $\gamma$ |
| 함수 호출 | function calling | 67 | 구조화된 도구 호출 |
| 합성 데이터 | synthetic data | 28 | 모델이 생성한 학습 데이터 |
| 합성곱 | convolution | 14 | 필터를 밀며 국소 가중합 |
| 합성곱 신경망 | convolutional neural network, CNN | 14 | 합성곱 층 기반 신경망 |
| 해석가능성 | interpretability | 61 | 모델 작동 이해 |
| 핵 샘플링 | nucleus (top-p) sampling | 24 | 누적 확률 p까지에서 추출 |
| 행동 | action | 12 | 에이전트의 선택 |
| 행렬 | matrix | 2 | 수를 2차원으로 배열한 것 |
| 허깅페이스 | Hugging Face | 52 | 모델·데이터 공유 플랫폼 |
| 허용 목록 | allowlist | 73 | 허용 대상만 명시 |
| 헌법 | constitution | 40 | 정렬 원칙 집합 |
| 헌법 분류기 | constitutional classifier | 71 | 원칙 기반 안전 분류기 |
| 헌법적 AI | Constitutional AI | 40 | 원칙 목록으로 자기 비평·개선 |
| 헤브 학습 | Hebbian learning | 13 | 함께 발화하면 연결 강화 |
| 헤시안 | Hessian | 4 | 2계 편미분 행렬 |
| 현저성 맵 | saliency map | 61 | 입력 중요도 시각화 |
| 형태소 분석 | morphological analysis | 29 | 한국어 형태소 단위 분석 |
| 혼동 행렬 | confusion matrix | 35 | 예측·실제 교차표 |
| 혼합 정밀도 | mixed precision | 32 | 저정밀·고정밀 연산 혼용 |
| 홉필드 네트워크 | Hopfield network | 18 | 에너지 기반 연상 기억망 |
| 확률 변수 | random variable | 3 | 확률적으로 값이 정해지는 변수 |
| 확률 분포 | probability distribution | 3 | 값별 확률의 배정 |
| 확률적 경사하강법 | stochastic gradient descent, SGD | 4 | 미니배치로 추정한 그래디언트로 갱신 |
| 확산 모델 | diffusion model | 54 | 노이즈 제거로 생성 |
| 확산 언어모델 | diffusion language model | 27 | 마스크 확산으로 텍스트 생성 |
| 확장 가능한 감독 | scalable oversight | 59 | 인간 능력을 넘는 과제 감독 |
| 환각 | hallucination | 65 | 근거 없는 그럴듯한 출력 |
| 환경 | environment | 12 | 에이전트가 상호작용하는 대상 |
| 활성 파라미터 | active parameters | 26 | 토큰당 실제 계산 파라미터 |
| 활성값 체크포인팅 | activation checkpointing | 31 | 활성값 재계산으로 메모리 절약 |
| 활성화 패칭 | activation patching | 61 | 활성값 교체로 인과 분석 |
| 활성화 함수 | activation function | 13 | 비선형성을 주는 함수 |
| 회귀 | regression | 1 | 연속값 예측 |
| 회로 | circuit | 61 | 특정 기능을 수행하는 하위 네트워크 |
| 휴먼 인 더 루프 | human-in-the-loop | 73 | 사람 승인 개입 |
| 희소 모델 | sparse model | 26 | 일부 파라미터만 활성화 |
| 희소 보상 | sparse reward | 68 | 드물게 주어지는 보상 |
| 희소 어텐션 | sparse attention | 25 | 일부 위치만 어텐션 |
| 희소 오토인코더 | sparse autoencoder, SAE | 61 | 활성값을 희소 특징으로 분해 |
| 힌지 손실 | hinge loss | 8 | SVM 손실 $\max(0,1-yf)$ |

## A–Z

| 한국어 | 영어 | 장 | 설명 |
|---|---|---|---|
| 2차 최적화 | second-order optimization | 5 | 헤시안 정보 이용 |
| 3D 병렬 | 3D parallelism | 31 | 데이터·텐서·파이프라인 병렬 결합 |
| AdaGrad | AdaGrad | 5 | 누적 제곱 그래디언트로 적응 학습률 |
| AdamW | AdamW | 5 | 가중치 감쇠를 분리한 Adam |
| AI 겨울 | AI winter | 19 | AI 연구 침체기 |
| AI 레드팀 연습 | AI red-team exercise | 60 | 조직적 공격 시험 |
| AI 안전 수준 | AI Safety Level, ASL | 46 | RSP의 단계별 보호 수준 |
| AI 안전연구소 | AI Safety Institute | 66 | 국가 AI 안전 평가 기관 |
| AI 피드백 강화학습 | RL from AI feedback, RLAIF | 40 | AI 평가로 선호 생성 |
| AIME | AIME | 41 | 미국 수학 경시 평가 문제 |
| AlexNet | AlexNet | 14 | 2012 ImageNet 우승 CNN |
| ALiBi | attention with linear biases | 21 | 거리 비례 어텐션 편향 |
| API | application programming interface | 67 | 프로그램 간 호출 규약 |
| ARC-AGI | ARC-AGI | 35 | 추상 추론 퍼즐 평가 |
| AUC | area under the curve | 63 | ROC 곡선 아래 면적 |
| AWQ | activation-aware weight quantization | 42 | 활성값 고려 양자화 |
| BBQ | Bias Benchmark for QA | 65 | 사회적 편향 평가 |
| BERT | Bidirectional Encoder Representations from Transformers | 23 | 마스크 언어모델 인코더 |
| BF16 | bfloat16 | 32 | 지수 8비트 16비트 형식 |
| BIG-bench | BIG-bench | 35 | 대규모 협업 벤치마크 |
| BLEU | BLEU | 19 | 번역 n-그램 일치 지표 |
| BM25 | BM25 | 65 | 확률적 키워드 순위 함수 |
| BPTT | backpropagation through time | 15 | 시간축 전개 역전파 |
| CartPole | CartPole | 12 | 막대 균형 고전 RL 환경 |
| CatBoost | CatBoost | 9 | 범주형 특징에 강한 부스팅 |
| CBOW | continuous bag-of-words | 16 | 주변어로 중심어 예측 |
| CBRN | chemical, biological, radiological, nuclear | 60 | 대량살상무기 위험 영역 |
| CIFAR-10 | CIFAR-10 | 14 | 10클래스 소형 이미지 데이터셋 |
| CLIP | Contrastive Language–Image Pre-training | 53 | 이미지-텍스트 대조 사전학습 |
| ConvNeXt | ConvNeXt | 14 | 트랜스포머 설계를 반영한 현대 CNN |
| DBSCAN | DBSCAN | 10 | 밀도 기반 군집화 |
| DCGAN | deep convolutional GAN | 18 | 합성곱 기반 GAN |
| DDIM | denoising diffusion implicit model | 54 | 결정적 빠른 샘플링 |
| DDP | distributed data parallel | 31 | PyTorch 데이터 병렬 |
| DDPM | denoising diffusion probabilistic model | 54 | 이산 시간 확산 모델 |
| DeepSeek-R1 | DeepSeek-R1 | 41 | RL 기반 공개 추론 모델 |
| DeepSeekMoE | DeepSeekMoE | 26 | 세분화·공유 전문가 MoE |
| DINOv2 | DINOv2 | 53 | 자기지도 비전 특징 모델 |
| DiT | diffusion transformer | 54 | 트랜스포머 백본 확산 |
| DoRA | weight-decomposed low-rank adaptation | 37 | 크기·방향 분리 LoRA |
| DP-SGD | differentially private SGD | 63 | 클리핑·노이즈 추가 SGD |
| DQN | deep Q-network | 12 | 신경망 Q-러닝 |
| DualPipe | DualPipe | 48 | 양방향 파이프라인 스케줄 |
| EAGLE | EAGLE | 42 | 특징 수준 투기적 디코딩 |
| ELBO | evidence lower bound | 11 | 로그 증거의 하한 |
| EM 알고리즘 | expectation–maximization | 10 | 잠재변수 모델의 반복 추정 |
| EU AI 법 | EU AI Act | 66 | EU 위험 기반 AI 규제 |
| EWC | elastic weight consolidation | 74 | 중요 가중치 보존 정규화 |
| F1 점수 | F1 score | 35 | 정밀도·재현율 조화평균 |
| FastText | fastText | 16 | 부분 단어 n-그램 임베딩 |
| FGSM | fast gradient sign method | 64 | 1단계 부호 그래디언트 공격 |
| FID | Fréchet inception distance | 18 | 생성 이미지 품질 지표 |
| FineWeb | FineWeb | 28 | 정제된 대규모 웹 데이터셋 |
| FLAN | FLAN | 36 | 다과제 지시 튜닝 |
| FlashAttention | FlashAttention | 25 | IO 인식 타일링 정확 어텐션 |
| FLOPs | floating-point operations | 30 | 부동소수점 연산 수 |
| FP16 | half precision | 32 | 16비트 부동소수점 |
| FP32 | single precision | 32 | 32비트 부동소수점 |
| FP8 | 8-bit floating point | 32 | 8비트 부동소수점(E4M3/E5M2) |
| FP8 학습 | FP8 training | 48 | 8비트 부동소수점 학습 |
| FSDP | fully sharded data parallel | 31 | 파라미터·상태 샤딩 데이터 병렬 |
| GAE | generalized advantage estimation | 38 | 편향·분산 절충 이점 추정 |
| GELU | Gaussian error linear unit | 13 | 정규 CDF로 가중한 활성화 |
| GGUF | GGUF | 42 | llama.cpp 모델 파일 형식 |
| GLM | GLM | 48 | 지푸 AI 모델 계열 |
| GloVe | GloVe | 16 | 동시출현 통계 기반 임베딩 |
| GPQA | Graduate-Level Google-Proof Q&A | 35 | 대학원 수준 과학 문제 |
| GPT | Generative Pre-trained Transformer | 23 | 디코더 전용 사전학습 모델 |
| GPT-4 | GPT-4 | 44 | OpenAI 2023 멀티모달 모델 |
| GPT-4o | GPT-4o | 44 | OpenAI 옴니 모델(2024) |
| GPT-5 | GPT-5 | 44 | OpenAI 2025 통합 모델 |
| gpt-oss | gpt-oss | 44 | OpenAI 오픈웨이트 MoE 모델(2025) |
| GPTQ | GPTQ | 42 | 2차 정보 기반 가중치 양자화 |
| GPU | graphics processing unit | 33 | 병렬 연산 가속기 |
| GRPO | group relative policy optimization | 41 | 그룹 평균 기준 이점 RL |
| GRU | gated recurrent unit | 15 | 간소화된 게이트 순환 셀 |
| GSM8K | GSM8K | 35 | 초등 수학 서술형 문제 |
| HBM | high bandwidth memory | 25 | GPU 고대역 메모리 |
| He 초기화 | He/Kaiming initialization | 17 | ReLU용 분산 설정 |
| HellaSwag | HellaSwag | 35 | 상식 문장 완성 평가 |
| HELM | Holistic Evaluation of Language Models | 52 | 다면 평가 프레임워크 |
| HLE | Humanity's Last Exam | 35 | 최고난도 지식 평가 |
| HNSW | hierarchical navigable small world | 67 | 근사 최근접 이웃 그래프 색인 |
| HumanEval | HumanEval | 35 | 파이썬 함수 생성 평가 |
| InfoNCE | InfoNCE | 16 | 대조 학습 손실 |
| InstructGPT | InstructGPT | 36 | RLHF로 정렬한 GPT-3 |
| IPO | identity preference optimization | 39 | DPO 과적합 보완 목적 |
| ISO/IEC 42001 | ISO/IEC 42001 | 66 | AI 경영시스템 표준 |
| JSON 모드 | JSON mode | 67 | 구조화 출력 강제 |
| k-평균 | k-means | 10 | 중심 기반 군집화 |
| KL 발산 | Kullback–Leibler divergence | 3 | 두 분포의 비대칭 차이 |
| KL 페널티 | KL penalty | 38 | 기준 모델에서 멀어짐 억제 |
| KMMLU | KMMLU | 35 | 한국어 MMLU형 평가 |
| KoBEST | KoBEST | 35 | 한국어 이해 벤치마크 |
| KTO | Kahneman–Tversky optimization | 39 | 좋음/나쁨 단일 레이블 정렬 |
| KV 캐시 | key–value cache | 43 | 이전 토큰 K·V 저장 |
| L1 정규화 | L1 regularization, Lasso | 6 | 절댓값 합 페널티, 희소성 |
| L2 정규화 | L2 regularization, Ridge | 6 | 제곱합 페널티 |
| LeNet | LeNet | 14 | 초기 손글씨 인식 CNN |
| LightGBM | LightGBM | 9 | 히스토그램 기반 고속 부스팅 |
| llama.cpp | llama.cpp | 42 | C/C++ 로컬 LLM 추론 엔진 |
| LLaVA | Large Language and Vision Assistant | 55 | 시각 지시 튜닝 VLM |
| LLM 심판 | LLM-as-a-judge | 35 | LLM이 답을 채점 |
| lm-eval-harness | lm-evaluation-harness | 35 | EleutherAI 평가 도구 |
| LoRA | low-rank adaptation | 37 | 저랭크 행렬 두 개로 가중치 변화 근사 |
| LSTM | long short-term memory | 15 | 게이트로 장기 의존성 보존 |
| MATH | MATH dataset | 41 | 경시 수학 문제 데이터셋 |
| MCMC | Markov chain Monte Carlo | 11 | 마르코프 연쇄 표본 추출 |
| MCP | Model Context Protocol | 67 | 도구·데이터 연결 개방 프로토콜 |
| MFU | model FLOPs utilization | 33 | 이론 대비 실측 연산 효율 |
| micrograd | micrograd | 13 | 스칼라 자동미분 교육용 엔진 |
| MinHash | MinHash | 28 | 자카드 유사도 근사 해시 |
| MITRE ATLAS | MITRE ATLAS | 69 | AI 공격 전술·기법 지식베이스 |
| Mixtral | Mixtral | 26 | Mistral의 8전문가 MoE |
| MLX | MLX | 52 | Apple 실리콘 배열 프레임워크 |
| MMLU | Massive Multitask Language Understanding | 35 | 57과목 지식 평가 |
| MNIST | MNIST | 10 | 손글씨 숫자 데이터셋 |
| MXFP4 | microscaling FP4 | 32 | 블록 스케일 4비트 형식 |
| nanoGPT | nanoGPT | 24 | 교육용 최소 GPT 구현 |
| NCCL | NVIDIA Collective Communications Library | 31 | GPU 집합통신 라이브러리 |
| NF4 | 4-bit NormalFloat | 37 | 정규분포 분위수 4비트 형식 |
| NIST AI RMF | NIST AI Risk Management Framework | 66 | 미국 AI 위험관리 프레임워크 |
| NVLink | NVLink | 33 | GPU 간 고속 연결 |
| o1 | OpenAI o1 | 41 | OpenAI 첫 추론 모델 시리즈 |
| OCR | optical character recognition | 55 | 이미지 문자 인식 |
| OLMo | OLMo | 49 | AI2 완전 공개 모델 |
| ONNX | Open Neural Network Exchange | 42 | 모델 교환 형식 |
| Opacus | Opacus | 63 | PyTorch DP 학습 라이브러리 |
| ORPO | odds ratio preference optimization | 39 | 참조 모델 없는 선호 최적화 |
| OSWorld | OSWorld | 68 | 컴퓨터 사용 에이전트 평가 |
| OWASP LLM Top 10 | OWASP Top 10 for LLM Applications | 69 | LLM 앱 10대 위험 |
| PaLM | Pathways Language Model | 45 | 구글 540B 언어모델 |
| pass@k | pass@k | 35 | k번 중 하나라도 통과할 확률 |
| PEFT | parameter-efficient fine-tuning | 37 | 일부 파라미터만 학습 |
| PGD | projected gradient descent | 64 | 반복 투영 공격 |
| PII 제거 | PII removal | 28 | 개인식별정보 삭제 |
| PIM | processing-in-memory | 75 | 메모리 안에서 연산 |
| Post-LN | post-layer normalization | 22 | 잔차 합 뒤에 정규화 |
| PPO | proximal policy optimization | 38 | 클립된 정책 경사 알고리즘 |
| Pre-LN | pre-layer normalization | 22 | 서브층 앞에 정규화 |
| PyMC | PyMC | 11 | 파이썬 확률 프로그래밍 라이브러리 |
| Q 함수 | action-value function | 12 | 상태-행동 쌍의 기대 반환값 |
| Q-러닝 | Q-learning | 12 | 오프폴리시 TD 제어 알고리즘 |
| QLoRA | quantized LoRA | 37 | 4비트 동결 모델 위 LoRA |
| RBF 커널 | radial basis function kernel | 8 | 가우시안 커널 |
| ReAct | Reasoning and Acting | 67 | 추론과 행동 교차 프롬프트 |
| REINFORCE | REINFORCE | 12 | 몬테카를로 정책 경사 |
| ReLU | rectified linear unit | 13 | $\max(0,x)$ |
| ResNet | residual network | 14 | 잔차 연결 깊은 CNN |
| RMSNorm | root mean square normalization | 17 | 평균 빼기 없는 정규화 |
| RMSProp | RMSProp | 5 | 지수이동평균 제곱 그래디언트로 정규화 |
| ROC 곡선 | ROC curve | 35 | 임계값별 TPR-FPR 곡선 |
| RoPE | rotary position embedding | 21 | 회전으로 상대 위치 표현 |
| ROUGE | ROUGE | 35 | 요약 재현율 기반 지표 |
| RT-2 | Robotics Transformer 2 | 57 | 구글 VLA 모델 |
| RWKV | RWKV | 27 | RNN처럼 추론하는 선형 어텐션 계열 |
| S4 | structured state space sequence model | 27 | 구조화 SSM |
| safetensors | safetensors | 52 | 안전한 텐서 저장 형식 |
| SAM | Segment Anything Model | 47 | 범용 분할 모델 |
| SBOM | software bill of materials | 72 | 소프트웨어 구성 명세 |
| Seq2Seq | sequence-to-sequence | 15 | 인코더-디코더 시퀀스 변환 |
| SGLang | SGLang | 43 | 구조적 생성 서빙 엔진 |
| SigLIP | SigLIP | 53 | 시그모이드 손실 CLIP |
| SimCLR | SimCLR | 16 | 증강 쌍 대조 학습 프레임워크 |
| SimPO | simple preference optimization | 39 | 길이 정규화 보상 기반 선호 최적화 |
| SRAM | static RAM | 25 | GPU 온칩 고속 메모리 |
| STRIDE | STRIDE | 69 | 위협 분류 모델 |
| StyleGAN | StyleGAN | 18 | 스타일 기반 고해상도 GAN |
| SWE-bench | SWE-bench | 35 | 실제 GitHub 이슈 해결 평가 |
| SwiGLU | SwiGLU | 22 | Swish 게이트 선형 유닛 FFN |
| Switch Transformer | Switch Transformer | 26 | top-1 라우팅 MoE |
| t-SNE | t-SNE | 10 | 국소 구조 보존 시각화 기법 |
| T5 | Text-to-Text Transfer Transformer | 23 | 모든 과제를 텍스트 변환으로 |
| tanh | hyperbolic tangent | 13 | 쌍곡탄젠트 활성화 |
| TensorRT-LLM | TensorRT-LLM | 43 | NVIDIA 추론 최적화 라이브러리 |
| top-k 라우팅 | top-k routing | 26 | 점수 상위 k 전문가 선택 |
| top-k 샘플링 | top-k sampling | 24 | 상위 k개에서 표본 추출 |
| torchrun | torchrun | 31 | PyTorch 분산 실행기 |
| TPU | tensor processing unit | 33 | 구글 행렬 연산 가속기 |
| TRL | Transformer Reinforcement Learning | 36 | Hugging Face 사후학습 라이브러리 |
| TRPO | trust region policy optimization | 38 | KL 제약 정책 최적화 |
| TruthfulQA | TruthfulQA | 65 | 진실성 평가 |
| U-Net | U-Net | 14 | 인코더-디코더 분할 네트워크 |
| UMAP | UMAP | 10 | 다양체 근사 차원 축소 |
| VC 차원 | VC dimension | 6 | 가설 집합의 표현 용량 척도 |
| VGG | VGGNet | 14 | 3×3 합성곱을 깊게 쌓은 CNN |
| VLA | vision–language–action model | 57 | 시각·언어로 로봇 행동 출력 |
| vLLM | vLLM | 43 | PagedAttention 서빙 엔진 |
| VQ-VAE | vector-quantized VAE | 18 | 이산 코드북 잠재변수 |
| WGAN | Wasserstein GAN | 18 | 바서슈타인 거리 GAN |
| WSD 스케줄 | warmup-stable-decay | 34 | 워밍업·유지·감쇠 3단 스케줄 |
| Xavier 초기화 | Xavier/Glorot initialization | 17 | 입출력 크기 기반 분산 설정 |
| XGBoost | XGBoost | 9 | 정규화된 그래디언트 부스팅 라이브러리 |
| XOR 문제 | XOR problem | 7 | 단층 퍼셉트론이 풀 수 없는 문제 |
| YaRN | YaRN | 21 | RoPE 문맥 확장 기법 |
| z-손실 | z-loss | 32 | 로짓 크기 억제 보조 손실 |
| ZeRO | Zero Redundancy Optimizer | 31 | 옵티마이저 상태 등 분할 |
| μP | maximal update parametrization | 34 | 너비 간 하이퍼파라미터 전이 기법 |

## 참고

- 한국정보과학회·대한수학회 용어 표준과 국립국어원 외래어 표기법을 참고하되, 현업에서 굳은 표기를 우선했습니다.
- 영문 표기는 원 논문·공식 문서의 명칭을 따랐습니다.
