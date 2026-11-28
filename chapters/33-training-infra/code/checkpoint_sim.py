"""33장 실습: 체크포인트 주기 몬테카를로 시뮬레이션 + 링 all-reduce 시간 모델.
CPU에서 수 초. 외부 데이터 없음."""
import math, random

def simulate(tau, delta, mtbf, restart, work=30*24*60, seed=0, trials=200):
    """work 분의 유효 학습을 끝내는 데 걸린 벽시계 시간의 평균 비율(유효/전체)."""
    rng = random.Random(seed)
    effs = []
    for _ in range(trials):
        done, wall = 0.0, 0.0
        next_fail = rng.expovariate(1/mtbf)
        while done < work:
            seg = min(tau, work - done)
            need = seg + delta              # 계산 후 저장
            if wall + need <= next_fail:
                wall += need; done += seg
            else:                           # 구간 도중 고장: 진행분 손실
                wall = next_fail + restart
                next_fail = wall + rng.expovariate(1/mtbf)
        effs.append(work / wall)
    return sum(effs) / len(effs)

print("== 1. 체크포인트 주기별 유효 학습 비율 (MTBF 180분, 재시작 10분) ==")
for delta in (5.0, 1.0, 20/60):
    opt = math.sqrt(2*delta*180)
    print(f"저장 시간 delta={delta:.2f}분, Young-Daly 최적 tau={opt:.1f}분")
    for tau in (5, 10, 20, 40, 80, 160):
        e = simulate(tau, delta, 180, 10)
        mark = "  <- 최적 근처" if abs(tau-opt) == min(abs(t-opt) for t in (5,10,20,40,80,160)) else ""
        print(f"  tau={tau:4d}분  유효 비율={e*100:5.1f}%{mark}")

print("\n== 2. 클러스터 크기와 MTBF (GPU 한 장 MTBF 5만 시간 가정) ==")
for n in (1024, 4096, 16384, 65536, 131072):
    m = 50000*60 / n
    tau = math.sqrt(2*1.0*m)
    e = simulate(tau, 1.0, m, 10, work=7*24*60, trials=100)
    print(f"  GPU {n:6d}장: MTBF={m:7.1f}분, 최적 tau={tau:5.1f}분, 유효 비율={e*100:5.1f}%")

print("\n== 3. 링 all-reduce 시간 모델: 2(N-1)/N * S/B + 2(N-1)*alpha ==")
S = 2*8e9   # BF16 기울기 8B 파라미터 = 16GB
for name, B, alpha in (("NVLink 900GB/s", 900e9, 3e-6), ("IB 400Gb/s(50GB/s)", 50e9, 5e-6)):
    for N in (8, 64, 512):
        t = 2*(N-1)/N*S/B + 2*(N-1)*alpha
        print(f"  {name:20s} N={N:4d}: {t*1000:8.1f} ms")
