"""31장 계산기: GPU당 모델 상태 메모리(ZeRO 단계별), 활성화 메모리, 통신량, 파이프라인 버블 (순수 파이썬, 즉시).

공식
- 모델 상태(혼합 정밀도 Adam): 파라미터 2 + 기울기 2 + FP32 마스터·m·v 12 = 16 B/파라미터
- 활성화(재계산 없음, Korthikanti 2023 근사): 층당 s·b·h·(34 + 5·a·s/h) 바이트, TP t 이면 /t
- 링 all-reduce 랭크당 송신량 2M(N-1)/N
- GPipe 버블 (p-1)/(m+p-1)
"""
GB = 1024 ** 3

def states(psi, nd, stage):
    if stage == 0: return 16 * psi
    if stage == 1: return 4 * psi + 12 * psi / nd
    if stage == 2: return 2 * psi + 14 * psi / nd
    return 16 * psi / nd

print("[1] GPU당 모델 상태 메모리 (GiB)")
print(f"{'모델':>6} {'GPU':>5} | {'DDP':>9} {'ZeRO-1':>9} {'ZeRO-2':>9} {'ZeRO-3':>9}")
for name, psi, nd in (("7B", 7e9, 8), ("13B", 13e9, 8), ("70B", 70e9, 64), ("405B", 405e9, 1024)):
    print(f"{name:>6} {nd:5d} | " + " ".join(f"{states(psi, nd, s)/GB:9.1f}" for s in range(4)))

print("\n[2] 활성화 메모리: Llama-2-7B 모양(h=4096, a=32, L=32), 마이크로배치 b=1, BF16")
h, a, L = 4096, 32, 32
for s in (2048, 8192, 32768):
    per_layer = s * 1 * h * (34 + 5 * a * s / h)
    print(f"  시퀀스 {s:6d}: 재계산 없음 {per_layer*L/GB:7.1f} GiB | TP 8 로 나누면 {per_layer*L/8/GB:6.1f} GiB"
          f" | 전체 재계산(층 입력만 저장, 2sbh) {2*s*h*L/GB:5.2f} GiB")

print("\n[3] 링 all-reduce 랭크당 송신량: 7B 모델 BF16 기울기(14 GB)")
M = 7e9 * 2
for n in (2, 8, 64, 1024):
    print(f"  N={n:5d}: {2*M*(n-1)/n/1e9:6.2f} GB  (400 Gb/s=50 GB/s 링크면 {2*M*(n-1)/n/50e9:5.2f} s)")

print("\n[4] 파이프라인 버블 (p-1)/(m+p-1)")
for p in (4, 8, 16):
    print(f"  p={p:2d}: " + "  ".join(f"m={m:3d}→{(p-1)/(m+p-1):.2f}" for m in (4, 16, 64, 128)))
