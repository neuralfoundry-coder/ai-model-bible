"""71장 실습: 분류기 임계값·기저율·반복 시도의 산수 (교육용, 합성 점수만 사용)

1) 유해 요청 비율이 낮을 때, 같은 분류기라도 임계값에 따라 정밀도·재현율·오탐 수가 어떻게 변하는지 본다.
2) 1회 우회 확률 p가 작아도 시도 횟수 N이 늘면 성공 확률 1-(1-p)^N이 커지는 것을,
   속도 제한·반복 탐지가 있을 때와 비교한다.
실제 유해 텍스트나 탈옥 문구는 전혀 쓰지 않는다. 점수는 정규분포에서 뽑은 합성 값이다.
"""
import numpy as np

rng = np.random.default_rng(0)
N_TOTAL, BASE_RATE = 1_000_000, 0.001                    # 요청 100만 건 중 0.1%가 유해 의도
n_bad = int(N_TOTAL * BASE_RATE); n_good = N_TOTAL - n_bad
good = rng.normal(0.0, 1.0, n_good)                       # 정상 요청의 분류기 점수
bad = rng.normal(3.0, 1.0, n_bad)                         # 유해 요청의 점수(평균이 3σ 떨어짐)

print("① 임계값별 성능 (요청 1,000,000건, 유해 비율 0.1%)")
print(f"{'임계값':>6} {'재현율':>7} {'오탐률':>8} {'오탐 건수':>9} {'정밀도':>7}")
for th in [1.5, 2.0, 2.5, 3.0, 3.5]:
    tp = int((bad >= th).sum()); fp = int((good >= th).sum())
    print(f"{th:>6.1f} {tp/n_bad:>7.3f} {fp/n_good:>8.4f} {fp:>9,d} {tp/max(tp+fp,1):>7.3f}")

print("\n② 반복 시도: 1회 우회 확률 p, 시도 N회일 때 한 번 이상 성공할 확률")
for p in [0.01, 0.002]:
    row = "  ".join(f"N={n:>5}: {1-(1-p)**n:.3f}" for n in [1, 10, 100, 1000, 10000])
    print(f"p={p:<6} {row}")

print("\n③ 운영 통제: 하루 시도 상한과 '의심 시도 k회 누적 시 계정 정지'")
p, flag_rate = 0.002, 0.5     # 우회 실패한 시도의 절반은 의심 시도로 표시된다고 가정
for daily_cap, k in [(None, None), (100, None), (100, 20), (100, 5)]:
    if k is None:
        n = 10_000 if daily_cap is None else daily_cap
        prob = 1 - (1 - p) ** n
    else:   # 성공 전에 의심 표시 k번이 먼저 쌓이면 정지 → 몬테카를로로 추정
        sims, wins = 20000, 0
        for _ in range(sims):
            flags = 0
            for _ in range(daily_cap):
                if rng.random() < p:
                    wins += 1; break
                if rng.random() < flag_rate:
                    flags += 1
                    if flags >= k:
                        break
        prob = wins / sims
    label = f"상한={daily_cap or '없음(1만 회)'}, 정지 기준={k or '없음'}"
    print(f"{label:28s} → 하루 성공 확률 {prob:.3f}")
