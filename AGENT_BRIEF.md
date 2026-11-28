# 집필 에이전트 공통 지침 (AI 모델 학습 바이블)

프로젝트 루트: /Users/kangseokju/Projects/Books/Model  (한국어 기술서, 저자 neuralfoundry-coder)

## 반드시 먼저 읽을 것
- STYLE.md (장 템플릿·팔레트·표기)
- TOC.md (자기 부의 장 목록, 쪽수·도식·실습 지정)
- 품질 기준 샘플: chapters/20-attention-visual/index.md, chapters/37-lora-qlora/index.md, chapters/70-prompt-injection/index.md 와 그 figures/, code/

## 산출물 (장마다)
- `chapters/NN-slug/index.md` — NN은 TOC 장 번호 2자리(예: 05-optimizers). 첫 줄 `# N장. 제목 {#chN}`.
- 분량: 장당 한국어 본문 최소 7,000자, 권장 10,000~15,000자(조판 시 15~25쪽). 내용을 부풀리지 말고 설명·예시·표·사례로 채운다.
- 도식: 장마다 SVG 2개 이상 `figures/*.svg` (viewBox 폭 760, Pretendard, STYLE.md 팔레트). 직접 그린 원본만. 마크다운에서 `![그림 N-k. 캡션](figures/파일.svg)`.
  작성 후 `rsvg-convert f.svg > $SCRATCH/x.png` 로 렌더링해 겹침·잘림을 눈으로 확인하고 고친다.
- 실습: 💻 지정된 장은 `code/*.py`. 실행: `cd $BUILDSPACE/tmp && HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 /Volumes/BuildSpace/venvs/aibook/bin/python -I -u <절대경로>`
  (torch, transformers, peft, datasets, accelerate 설치됨. 필요한 패키지는 같은 venv에 pip install 가능. MPS 사용 가능, CUDA 없음.)
  CPU/MPS에서 수 분 안에 끝나는 소형 설정. 대형 데이터셋 다운로드 금지(합성/내장 데이터 사용). 본문의 실행 출력은 **실제 실행 결과만** 싣는다. 지어낸 숫자 금지.
  학습 산출물(체크포인트 등)은 $BUILDSPACE/tmp 에 저장하고 저장소에 남기지 않는다.
- 각 장 끝: 정리 · 확인 문제(🟢🟡🔴) · 참고문헌([저자 연도] 형식, 실재하는 논문만. 불확실하면 WebSearch로 확인).

## 사실 정확성
- 2024~2026 최신 모델·사건·수치(파라미터 수, 날짜, 벤치마크)는 WebSearch로 확인 후 쓴다. 확인 못 한 수치는 쓰지 않거나 "공개되지 않음"이라고 쓴다.
- 기업 모델 장은 공개 논문·기술보고서·공식 블로그 근거만. 추측은 추측이라고 명시.

## 금지
- 보안 장: 방어·교육 관점. 실제 시스템을 겨냥해 작동하는 공격 페이로드, 탈옥 문구, 악성코드 금지. 범주·구조 수준 설명과 방어 실습만.
- 다른 부의 장 디렉터리, book.yml, TOC.md, STYLE.md, templates/, scripts/, cover/ 수정 금지. git 명령 금지.
- 저작권 있는 그림·긴 원문 인용 복제 금지(짧은 인용+출처만).

## 완료 보고
마지막 메시지: 작성한 장 목록, 장별 대략 글자 수, 그림 수, 실행 확인한 코드와 실패/생략한 것, 검증 못 한 사실.
