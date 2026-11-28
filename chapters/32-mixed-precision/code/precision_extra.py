"""32장 확장 실습: 누적 오차, 확률적 반올림, 동적 손실 스케일러, 소프트맥스 오버플로, 블록 크기 (CPU 수 초)."""
import torch
torch.manual_seed(0)

print("[5] 누적 정밀도: 0.0001을 10만 번 더하기 (정답 10.0)")
for name, dt in [("FP32", torch.float32), ("FP16", torch.float16), ("BF16", torch.bfloat16)]:
    acc = torch.tensor(0.0, dtype=dt); step = torch.tensor(1e-4, dtype=dt)
    for _ in range(100_000):
        acc = acc + step
    print(f"  {name} 누적기: {acc.float().item():.4f}")

print("\n[6] 확률적 반올림(SR): BF16 가중치 1.0에 1e-4를 1만 번 더하기 (정답 2.0)")
def bf16_sr(x):
    # FP32 비트에서 하위 16비트에 난수를 더한 뒤 잘라내는 표준 구현
    b = x.view(torch.int32)
    r = torch.randint(0, 1 << 16, b.shape, dtype=torch.int32)
    return ((b + r) & ~0xFFFF).view(torch.float32)
w_rn = torch.ones(1000).bfloat16(); w_sr = torch.ones(1000)
for _ in range(10_000):
    w_rn = (w_rn.float() + 1e-4).bfloat16()
    w_sr = bf16_sr(w_sr + 1e-4)
print(f"  최근접 반올림 평균 : {w_rn.float().mean():.4f}")
print(f"  확률적 반올림 평균 : {w_sr.mean():.4f} (표준편차 {w_sr.std():.4f}, 1000개 가중치)")

print("\n[7] 동적 손실 스케일러 시뮬레이션 (GradScaler 규칙: inf면 S/2, 연속 N번 정상이면 S×2)")
S, good, N = 2.0**16, 0, 4
gmax = [0.5, 0.5, 2.0, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]  # 스텝별 실제 기울기 최댓값
for t, g in enumerate(gmax):
    scaled = torch.tensor(g * S).half()
    if torch.isinf(scaled):
        print(f"  스텝 {t}: g*S={g*S:>9.0f} → inf, 업데이트 건너뜀, S {S:.0f}→{S/2:.0f}"); S /= 2; good = 0
    else:
        good += 1; msg = ""
        if good == N: msg = f", {N}연속 정상 → S {S:.0f}→{S*2:.0f}"; S *= 2; good = 0
        print(f"  스텝 {t}: g*S={g*S:>9.0f} 정상 업데이트{msg}")

print("\n[8] FP16 소프트맥스: 최댓값 빼기 트릭")
z = torch.tensor([12.0, 10.0, 3.0]).half()
naive = z.exp() / z.exp().sum()
stable = (z - z.max()).exp() / (z - z.max()).exp().sum()
print(f"  exp(z) = {z.exp().tolist()}")
print(f"  순진한 구현 : {naive.tolist()}")
print(f"  max 뺀 구현 : {[round(v, 4) for v in stable.float().tolist()]}")

print("\n[9] FP4(E2M1) 블록 양자화: 블록 크기별 오차 (LLM형 이상치 채널 포함, 4096x256)")
grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6.0])
def fp4(t):
    s = torch.sign(t); a = t.abs().clamp(max=6.0)
    return s * grid[(a.unsqueeze(-1) - grid).abs().argmin(-1)]
X = torch.randn(4096, 256); X[:, 7] *= 40; X[:, 100] *= 25   # 이상치 채널 2개
for bs in [16, 32, 128, 256]:
    B = X.reshape(4096, -1, bs)
    sc = 2.0 ** torch.ceil(torch.log2(B.abs().amax(-1, keepdim=True) / 6.0))  # E8M0(2의 거듭제곱) 스케일
    Y = (fp4(B / sc) * sc).reshape_as(X)
    err = ((Y - X).norm() / X.norm()).item()
    zero = (Y == 0).float().mean().item()
    bits = 4 + 8 / bs
    print(f"  블록 {bs:>3}: 상대오차 {err:.3f}, 0이 된 비율 {zero*100:5.1f}%, 평균 {bits:.3f}비트/원소")
