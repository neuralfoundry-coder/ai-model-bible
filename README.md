# AI 모델 학습 바이블

<p align="center"><img src="cover/cover.svg" width="360" alt="표지"></p>

고전 머신러닝에서 트랜스포머, 거대 언어 모델, AI 에이전트 보안까지 다루는 **2,000쪽 규모 한국어 AI 모델 학습서**의 원고 저장소입니다.

- 지은이: **neuralfoundry-coder** ([YATAV](https://www.yatavai.com/) CPO)
- 상태: 초판 원고 1.0 — 11부 76장 + 부록 A–E, 도식 188개, 실행 예제 57개 (B5 약 800쪽)
- 전체 목차: [TOC.md](TOC.md) · 집필 규칙: [STYLE.md](STYLE.md)

## 구성

```
chapters/NN-slug/index.md   본문 (Markdown)
chapters/NN-slug/figures/   도식 (SVG, 직접 제작)
chapters/NN-slug/code/      실행 가능한 예제 (PyTorch · Hugging Face)
cover/cover.svg             표지 (벡터)
templates/book.typ          Typst 조판 규칙
scripts/build.sh            PDF · EPUB 빌드
```

## 빌드

필요한 것: `pandoc` 3.x, `typst`, `rsvg-convert`, Pretendard 글꼴

```bash
scripts/build.sh        # → build/ai-model-bible.pdf, build/ai-model-bible.epub
```

## 예제 실행

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python chapters/20-attention-visual/code/mini_attention.py
python chapters/37-lora-qlora/code/lora_finetune.py
python chapters/70-prompt-injection/code/injection_defense_lab.py
```

## 라이선스

- 본문·도식·표지: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- 예제 코드: MIT
- 글꼴 Pretendard: SIL Open Font License 1.1

보안 장(제9·10부)은 방어·교육 목적으로 작성했습니다.
