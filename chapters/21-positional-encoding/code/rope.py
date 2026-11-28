"""21장 실습: 위치 인코딩 네 가지를 직접 구현하고 성질을 확인한다.
① 사인 인코딩  ② RoPE(회전 위치 임베딩)  ③ RoPE의 '상대 위치' 성질 검증
④ ALiBi 편향  ⑤ 위치 보간(PI)으로 문맥 늘리기
CPU에서 몇 초. 실행: python rope.py
"""
import math
import torch

torch.manual_seed(0)


# ── ① 사인 인코딩 [Vaswani 2017] ────────────────────────────────
def sinusoidal(T, d, base=10000.0):
    pos = torch.arange(T, dtype=torch.float32)[:, None]            # [T,1]
    i = torch.arange(0, d, 2, dtype=torch.float32)                 # [d/2]
    freq = 1.0 / base ** (i / d)                                   # 빠른 바늘 → 느린 바늘
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


# ── ② RoPE [Su 2021] ───────────────────────────────────────────
def rope_cache(T, d, base=10000.0, scale=1.0):
    """각 위치·각 시계(차원 쌍)의 회전 각도. scale>1 이면 위치 보간(PI)."""
    inv_freq = 1.0 / base ** (torch.arange(0, d, 2).float() / d)   # [d/2]
    pos = torch.arange(T).float() / scale
    ang = torch.outer(pos, inv_freq)                               # [T, d/2]
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: [..., T, d]. 짝수·홀수 차원을 한 쌍(2D 평면)으로 보고 각도만큼 돌린다."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def check_relative(d=64):
    """같은 q,k 를 (m, n) 위치에 놓든 (m+s, n+s)에 놓든 내적이 같다 = 상대 위치만 본다."""
    q, k = torch.randn(d), torch.randn(d)
    cos, sin = rope_cache(4096, d)
    def score(m, n):
        qm = apply_rope(q[None], cos[m:m + 1], sin[m:m + 1])[0]
        kn = apply_rope(k[None], cos[n:n + 1], sin[n:n + 1])[0]
        return (qm @ kn).item()
    print("② RoPE 상대 위치 성질 (q 위치, k 위치) → 점수")
    for m, n in [(5, 2), (105, 102), (3005, 3002), (5, 4)]:
        print(f"   ({m:4d},{n:4d})  거리 {m - n}  점수 {score(m, n):8.4f}")
    rot = apply_rope(q[None], cos[7:8], sin[7:8])[0]
    print(f"   회전 전후 벡터 길이: {q.norm():.4f} → {rot.norm():.4f}  (회전은 길이를 바꾸지 않는다)")


def distance_decay(d=128, base=10000.0):
    """q=k=모두 1인 벡터일 때 거리별 점수: 멀수록 대체로 작아진다(장거리 감쇠)."""
    q = torch.ones(d)
    cos, sin = rope_cache(2048, d, base)
    q0 = apply_rope(q[None], cos[:1], sin[:1])[0]
    print("③ RoPE 거리에 따른 점수(같은 벡터끼리, d=128)")
    for dist in [0, 1, 4, 16, 64, 256, 1024]:
        kd = apply_rope(q[None], cos[dist:dist + 1], sin[dist:dist + 1])[0]
        print(f"   거리 {dist:5d}: {(q0 @ kd).item():8.2f}")


# ── ④ ALiBi [Press 2022] ───────────────────────────────────────
def alibi_bias(T, heads):
    slopes = torch.tensor([2 ** (-8 * (h + 1) / heads) for h in range(heads)])
    dist = torch.arange(T)[None, :] - torch.arange(T)[:, None]     # j - i (≤0 이 과거)
    return slopes[:, None, None] * dist.clamp(max=0)               # [H,T,T] 멀수록 감점


if __name__ == "__main__":
    pe = sinusoidal(50, 16)
    print("① 사인 인코딩 [T=50, d=16]  위치 0, 1, 49 의 앞 4개 차원")
    for p in (0, 1, 49):
        print(f"   pos {p:2d}: " + " ".join(f"{v:+.3f}" for v in pe[p, :4].tolist()))
    sim = (pe @ pe.T)[10]
    print("   위치 10 과의 내적: " + " ".join(f"{j}:{sim[j]:.2f}" for j in (8, 9, 10, 11, 12, 30)))
    print()
    check_relative()
    print()
    distance_decay()
    print()
    b = alibi_bias(5, 4)
    print("④ ALiBi 편향 (헤드 0, T=5) — 대각선 아래는 거리×기울기만큼 감점")
    for row in b[0].tolist():
        print("   " + " ".join(f"{v:6.3f}" for v in row))
    print("   헤드별 기울기:", [round(2 ** (-8 * (h + 1) / 4), 4) for h in range(4)])
    print()
    # ⑤ 위치 보간: 4096 길이로 배운 모델을 8192 로 쓰려면 위치를 1/2 로 줄여 넣는다
    d = 64
    cos_tr, _ = rope_cache(4096, d)
    cos_pi, _ = rope_cache(8192, d, scale=2.0)
    lowest = 1.0 / 10000 ** ((d - 2) / d)
    print("⑤ 위치 보간(PI): 가장 느린 시계의 최대 회전각")
    print(f"   학습 길이 4096         : {4095 * lowest:.3f} rad")
    print(f"   8192 그대로(외삽)       : {8191 * lowest:.3f} rad  ← 학습 때 못 본 각도")
    print(f"   8192 + 보간(scale=2)   : {8191 / 2 * lowest:.3f} rad  ← 학습 범위 안")
    print(f"   보간 시 인접 토큰 각도 차(가장 빠른 시계): {1 / 2:.2f} rad (원래 1.00)")
