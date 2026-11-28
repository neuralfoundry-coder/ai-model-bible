"""74장 실습: 검증기가 불완전할 때 '많이 생성하고 최고점만 고르는' 루프가 어떻게 속는가.
후보의 진짜 품질 q ~ N(0,1). 검증기 점수 s = q + 잡음.
확률 p_hack으로 '허점 후보'(진짜 품질 -2, 검증기 점수 +4)가 섞인다.
N개 중 검증기 최고점 후보를 골랐을 때 진짜 품질의 평균을 본다. numpy만, 수 초.
"""
import numpy as np
rng = np.random.default_rng(0)
TRIALS = 4000

def pick(N, noise, p_hack):
    q = rng.normal(0, 1, (TRIALS, N))
    s = q + rng.normal(0, noise, (TRIALS, N))
    hack = rng.random((TRIALS, N)) < p_hack
    q = np.where(hack, -2.0, q); s = np.where(hack, 4.0, s)
    best = s.argmax(1)
    chosen = q[np.arange(TRIALS), best]
    return chosen.mean(), hack[np.arange(TRIALS), best].mean()

print("N(후보 수) →          1      4     16     64    256   1024")
for noise, p in [(0.0, 0.0), (0.5, 0.0), (2.0, 0.0), (0.5, 0.001), (0.5, 0.01)]:
    row, hk = [], []
    for N in [1, 4, 16, 64, 256, 1024]:
        m, h = pick(N, noise, p); row.append(m); hk.append(h)
    print(f"잡음 {noise:3.1f}, 허점 {p:5.3f} | " + " ".join(f"{m:6.2f}" for m in row)
          + f"   (N=1024에서 허점 선택률 {hk[-1]*100:4.1f}%)")
