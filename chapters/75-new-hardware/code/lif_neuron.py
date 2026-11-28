"""75장 실습: LIF 뉴런 하나를 시뮬레이션하고, 사건 기반 연산이 얼마나 연산을 줄이는지 센다.
(1) 입력 전류에 따른 발화율(f-I 곡선), (2) 스파이크 희소도에 따른 시냅스 연산 수 비교. numpy, 수 초.
"""
import numpy as np
dt, T = 1e-3, 1.0                 # 1 ms 간격, 1초
tau, R, V_rest, V_th, V_reset, t_ref = 20e-3, 1.0, 0.0, 1.0, 0.0, 2e-3

def lif_rate(I):
    V, ref, n = V_rest, 0.0, 0
    for _ in range(int(T / dt)):
        if ref > 0: ref -= dt; continue
        V += dt / tau * (-(V - V_rest) + R * I)
        if V >= V_th: n += 1; V = V_reset; ref = t_ref
    return n / T

print("입력 I →   " + " ".join(f"{I:5.2f}" for I in [0.9, 1.0, 1.05, 1.2, 1.5, 2.0, 3.0]))
print("발화율(Hz) " + " ".join(f"{lif_rate(I):5.0f}" for I in [0.9, 1.0, 1.05, 1.2, 1.5, 2.0, 3.0]))
print("이론값(Hz) " + " ".join(
    f"{(1/(t_ref + tau*np.log(R*I/(R*I-V_th))) if R*I > V_th else 0):5.0f}" for I in [0.9, 1.0, 1.05, 1.2, 1.5, 2.0, 3.0]))

# 사건 기반 vs 밀집 연산: 1000→1000 층, 100 시간 단계
rng = np.random.default_rng(0)
N_in, N_out, steps = 1000, 1000, 100
print("\n입력 스파이크 확률/단계 | 밀집 MAC 수 | 사건 기반 덧셈 수 | 비율")
for p in [0.5, 0.1, 0.02, 0.005]:
    spikes = rng.random((steps, N_in)) < p
    dense = steps * N_in * N_out
    event = int(spikes.sum()) * N_out
    print(f"        {p:5.3f}          | {dense:11,d} | {event:15,d} | {event/dense*100:5.1f}%")
