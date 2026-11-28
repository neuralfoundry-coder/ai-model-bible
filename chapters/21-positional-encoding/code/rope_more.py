"""21장 확장 실습: 위치 인코딩의 성질을 몇 가지 더 숫자로 확인한다.
⑥ 위치 정보 없는 어텐션의 순열 등변성   ⑦ 2차원 RoPE 손계산 검증
⑧ base 크기와 '한 바퀴 겹침'          ⑨ PI vs NTK: 시계 주기 비교
⑩ 학습형 위치 임베딩의 길이 한계
CPU 수 초. 실행: python rope_more.py
"""
import math
import torch
from rope import rope_cache, apply_rope

torch.manual_seed(0)


def attn(x):
    s = x @ x.T / math.sqrt(x.shape[-1])
    return torch.softmax(s, -1) @ x


def perm_check():
    x = torch.randn(4, 8)                      # 단어 4개
    perm = torch.tensor([2, 0, 3, 1])          # 순서 섞기
    out, out_p = attn(x), attn(x[perm])
    print("⑥ 순열 등변성: attn(섞은 입력) == 섞은(attn(입력)) ?",
          torch.allclose(out_p, out[perm], atol=1e-6))
    pe = torch.randn(4, 8) * 0.5               # 위치 벡터를 더하면
    a, b = attn(x + pe), attn(x[perm] + pe)
    print("   위치 벡터를 더한 뒤에도 같은가?        ",
          torch.allclose(b, a[perm], atol=1e-6))


def hand_2d():
    q, k, th = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), math.pi / 6
    def rot(v, a):
        c, s = math.cos(a), math.sin(a)
        return torch.tensor([c * v[0] - s * v[1], s * v[0] + c * v[1]])
    print("⑦ 2차원 RoPE 손계산 (q=(1,0), k=(0,1), θ=30°)")
    for m, n in [(0, 0), (3, 1), (5, 3), (1, 3)]:
        qm, kn = rot(q, m * th), rot(k, n * th)
        print(f"   m={m}, n={n}: q'=({qm[0]:+.3f},{qm[1]:+.3f}) k'=({kn[0]:+.3f},{kn[1]:+.3f}) 점수 {qm @ kn:+.3f}")


def wrap(base):
    d = 128
    q = torch.ones(d)
    cos, sin = rope_cache(8192, d, base)
    q0 = apply_rope(q[None], cos[:1], sin[:1])[0]
    row = []
    for dist in [1, 64, 256, 1024, 4096, 8000]:
        kd = apply_rope(q[None], cos[dist:dist + 1], sin[dist:dist + 1])[0]
        row.append(f"{dist}:{(q0 @ kd).item():7.2f}")
    slow = 2 * math.pi * base ** ((d - 2) / d)
    print(f"   base {base:>9.0f}  가장 느린 시계 주기 {slow:12.0f} 토큰 | " + " ".join(row))


def pi_vs_ntk(d=128, base=10000.0, s=32):
    i = torch.arange(0, d, 2).float() / d
    orig = 2 * math.pi * base ** i
    pi = orig * s
    nbase = base * s ** (d / (d - 2))
    ntk = 2 * math.pi * nbase ** i
    print(f"⑨ 4K→128K (배율 {s}), d={d}: 시계별 주기(토큰)")
    print(f"   NTK 새 base = {nbase:,.0f}")
    for idx in [0, 16, 32, 48, 63]:
        print(f"   시계 {idx:2d}: 원래 {orig[idx]:12.1f}  PI {pi[idx]:14.1f}  NTK {ntk[idx]:14.1f}")


def learned_limit():
    emb = torch.nn.Embedding(1024, 16)
    try:
        emb(torch.arange(1025))
    except IndexError as e:
        print("⑩ 학습형 위치 표(1024칸)에 1025번째 위치 →", type(e).__name__, ":", str(e)[:40])


if __name__ == "__main__":
    perm_check(); print()
    hand_2d(); print()
    print("⑧ base 와 한 바퀴 겹침 (같은 벡터끼리 거리별 점수, d=128)")
    for b in (100.0, 10000.0, 500000.0):
        wrap(b)
    print()
    pi_vs_ntk(); print()
    learned_limit()
