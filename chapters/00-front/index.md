# 이 책에 대하여 {.unnumbered}

**AI 모델 학습 바이블** — 고전 머신러닝에서 트랜스포머, 거대 언어 모델, AI 에이전트 보안까지

- 지은이: **neuralfoundry-coder** (YATAV CPO)
- 소스·예제 코드·도식 원본·정오표: <https://github.com/neuralfoundry-coder/ai-model-bible>
- 판: 2026년 미리보기판 (샘플 장 수록)

본문과 도식은 지은이가 직접 작성했으며, 표지와 모든 도식은 이 책을 위해 새로 만든 벡터 그래픽입니다. 본문 글꼴은 SIL Open Font License의 Pretendard를 사용했습니다. 인용한 논문·보고서는 각 장 끝에 출처를 밝혔습니다. 등장하는 회사·제품명은 각 소유자의 상표이며, 이 책은 그들과 제휴 관계가 없습니다.

## 이 책을 읽는 법

모든 절에는 난이도 표지가 붙어 있습니다.

| 표지 | 독자 | 이렇게 읽으세요 |
|---|---|---|
| 🟢 | 중고등학생·일반인 | 비유와 그림만 따라가도 핵심을 이해할 수 있습니다 |
| 🟡 | 대학생·개발자 | 수식과 코드를 손으로 따라 해 보세요 |
| 🔴 | 연구자·실무 리더 | 최신 논문 동향과 열린 문제를 다룹니다 |

장마다 최소 하나의 **도식**이나 **실행 예제(💻)** 가 있고, 그 장 기술의 오남용과 방어를 짚는 **🛡 안전·보안 박스**로 끝납니다. 예제는 PyTorch와 Hugging Face 생태계를 기준으로 하며, 대부분 노트북 CPU에서 몇 분 안에 돌아가도록 작게 설정했습니다.

## 실습 환경

```bash
git clone https://github.com/neuralfoundry-coder/ai-model-bible
cd ai-model-bible
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python chapters/20-attention-visual/code/mini_attention.py
```

## 미리보기판 구성

이 판에는 전체 11부 76장(목차는 저장소의 `TOC.md`) 가운데 세 장을 실었습니다.

- **20장** 어텐션을 그림으로 이해하기 — 제4부 트랜스포머 완전 해부
- **37장** LoRA·QLoRA 파인튜닝 실전 — 제6부 사후학습과 정렬
- **70장** 프롬프트 인젝션: 공격 구조와 방어 아키텍처 — 제10부 AI 에이전트
