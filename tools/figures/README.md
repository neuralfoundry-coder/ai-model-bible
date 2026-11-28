# 그림 생성 스크립트

실험 결과로 그린 SVG를 다시 만드는 스크립트입니다. **저장소 루트에서** 실행하세요.

- `part01/` — 4장 손실 등고선, 5장 옵티마이저 경주, 6장 이중 하강·그로킹 (`data/*.json` = 해당 장 실습의 실행 기록)
- `part07/` — 44–52장 계보도·파이프라인 (`svg.py` 공용 헬퍼)

```bash
python tools/figures/part01/race.py
python tools/figures/part07/f44.py
```
