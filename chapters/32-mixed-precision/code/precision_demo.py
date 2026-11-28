"""32장 보조 실습: 부동소수점 형식의 범위·정밀도·언더플로를 눈으로 확인 (CPU 1초)."""
import torch
fmts = [("FP32", torch.float32), ("FP16", torch.float16), ("BF16", torch.bfloat16),
        ("FP8 E4M3", torch.float8_e4m3fn), ("FP8 E5M2", torch.float8_e5m2)]
print(f"{'형식':9s} {'최댓값':>12s} {'최소 정규수':>12s} {'eps(1 다음 간격)':>16s}")
for n, dt in fmts:
    fi = torch.finfo(dt); print(f"{n:9s} {fi.max:12.4g} {fi.tiny:12.4g} {fi.eps:16.4g}")

print("\n[1] 1 + 작은 수: 업데이트가 사라지는 문제")
for n, dt in fmts[:3]:
    w = torch.tensor(1.0, dtype=dt); print(f"  {n}: 1 + 1e-3 = {(w + 1e-3).item():.6f},  1 + 1e-4 = {(w + 1e-4).item():.6f}")

print("\n[2] 작은 기울기의 언더플로와 손실 스케일링 (FP16)")
g = torch.tensor([1e-3, 1e-5, 1e-7, 1e-8, 1e-9])
print("  원래 값       :", [f"{v:.0e}" for v in g.tolist()])
print("  FP16 변환     :", [f"{v:.1e}" for v in g.half().float().tolist()])
s = 1024.0
print(f"  ×{s:.0f} 후 FP16 :", [f"{v:.1e}" for v in (g * s).half().float().div(s).tolist()])
print("  BF16 변환     :", [f"{v:.1e}" for v in g.bfloat16().float().tolist()])

print("\n[3] 큰 값 오버플로")
for n, dt in fmts:
    print(f"  {n:9s}: 70000 → {torch.tensor(70000.).to(dt).float().item()}")

print("\n[4] FP8 블록 스케일링: 이상치 하나가 텐서 전체를 망치는가?")
torch.manual_seed(0)
x = torch.randn(1024) * 0.01; x[0] = 50.0            # 이상치 1개
def q(t, dt=torch.float8_e4m3fn):
    sc = torch.finfo(dt).max / t.abs().max(); return (t * sc).to(dt).float() / sc
whole = q(x)
blk = torch.cat([q(b) for b in x.split(128)])          # 128개 단위 블록마다 스케일
rel = lambda y: ((y - x)[1:].abs() / x[1:].abs()).median().item()
print(f"  텐서 전체 스케일 1개 : 이상치 외 원소 상대오차 중앙값 {rel(whole):.3f}, 0이 된 원소 {(whole[1:]==0).sum().item()}개")
print(f"  128개 블록별 스케일 : 이상치 외 원소 상대오차 중앙값 {rel(blk):.3f}, 0이 된 원소 {(blk[1:]==0).sum().item()}개")
