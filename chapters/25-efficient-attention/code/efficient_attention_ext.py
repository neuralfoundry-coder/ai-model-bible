"""25장 확장 실습
④ 온라인 소프트맥스를 숫자 4개로 한 단계씩 (풀이 예제 25-2)
⑤ 인과 마스크 + 블록 건너뛰기 타일 어텐션: 정확도와 '계산한 블록 수'
⑥ GQA 구현: KV 헤드를 모둠별로 복제해 일반 어텐션에 넣으면 같은 답
⑦ 점수 행렬을 만드는 일반 구현 vs PyTorch 융합 커널(scaled_dot_product_attention) 시간
⑧ 산술 강도: 프리필 vs 디코드
실행: cd $BUILDSPACE/tmp && python -I -u efficient_attention_ext.py
"""
import math
import time

import torch
import torch.nn.functional as F

torch.manual_seed(0)

# ④ ---------------------------------------------------------------
print("④ 온라인 소프트맥스 손계산: 점수 [1, 3 | 2, 5], 값 v = [10, 20 | 30, 40], 조각 2개씩")
s = torch.tensor([1.0, 3.0, 2.0, 5.0]); v = torch.tensor([10.0, 20.0, 30.0, 40.0])
m, l, o = -math.inf, 0.0, 0.0
for j in (0, 2):
    sj, vj = s[j:j + 2], v[j:j + 2]
    m_new = max(m, sj.max().item())
    scale = math.exp(m - m_new) if m != -math.inf else 0.0
    p = torch.exp(sj - m_new)
    l = l * scale + p.sum().item()
    o = o * scale + (p * vj).sum().item()
    print(f"   조각 {j // 2 + 1}: m={m_new:.0f}, 보정배율={scale:.4f}, l={l:.4f}, o={o:.4f}")
    m = m_new
print(f"   결과 o/l = {o / l:.4f},  정답 softmax(s)·v = {(s.softmax(0) * v).sum().item():.4f}")


# ⑤ ---------------------------------------------------------------
def causal_tiled(q, k, v, block):
    T, d = q.shape
    out = torch.zeros_like(q)
    done = skipped = 0
    for i in range(0, T, block):                    # Q 조각
        qi = q[i:i + block]
        m = torch.full((qi.size(0), 1), -math.inf, dtype=q.dtype)
        l = torch.zeros(qi.size(0), 1, dtype=q.dtype)
        acc = torch.zeros_like(qi)
        for j in range(0, T, block):                # K·V 조각
            if j > i + block - 1:                   # 대각선보다 완전히 오른쪽 → 전부 가려짐
                skipped += 1
                continue
            done += 1
            sc = qi @ k[j:j + block].T / math.sqrt(d)
            rows = torch.arange(i, i + qi.size(0))[:, None]
            cols = torch.arange(j, j + sc.size(1))[None]
            sc = sc.masked_fill(cols > rows, -math.inf)
            m_new = torch.maximum(m, sc.max(-1, keepdim=True).values)
            p = torch.exp(sc - m_new)
            sf = torch.exp(m - m_new)
            l = l * sf + p.sum(-1, keepdim=True)
            acc = acc * sf + p @ v[j:j + block]
            m = m_new
        out[i:i + block] = acc / l
    return out, done, skipped


T, d = 512, 64
q, k, v = (torch.randn(T, d, dtype=torch.float64) for _ in range(3))
ref = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
print("\n⑤ 인과 타일 어텐션 (T=512)")
for b in (32, 64, 128):
    out, done, skip = causal_tiled(q, k, v, b)
    print(f"   블록 {b:3d}: 최대 오차 {(out - ref).abs().max().item():.1e}, "
          f"계산 {done}/{done + skip} 블록 ({100 * done / (done + skip):.1f}%)")

# ⑥ ---------------------------------------------------------------
B, Tq, H, KVH, hd = 2, 64, 8, 2, 32
q = torch.randn(B, H, Tq, hd); k = torch.randn(B, KVH, Tq, hd); v = torch.randn(B, KVH, Tq, hd)
g = H // KVH
k_rep, v_rep = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)   # 모둠원에게 교과서 복사
y1 = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
y2 = torch.cat([F.scaled_dot_product_attention(q[:, h:h + 1], k[:, h // g:h // g + 1],
                                               v[:, h // g:h // g + 1], is_causal=True)
                for h in range(H)], 1)                                # 헤드별로 자기 모둠 KV만
print(f"\n⑥ GQA (Q 헤드 {H}, KV 헤드 {KVH}): 복제 방식 vs 헤드별 계산 최대 오차 "
      f"{(y1 - y2).abs().max().item():.1e}, 캐시 원소 {k.numel() + v.numel():,} "
      f"(MHA였다면 {k_rep.numel() + v_rep.numel():,})")

# ⑦ ---------------------------------------------------------------
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def sync():
    if dev == "mps":
        torch.mps.synchronize()


def naive(q, k, v):
    s = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    mask = torch.ones(s.size(-2), s.size(-1), dtype=torch.bool, device=s.device).triu(1)
    return s.masked_fill(mask, -float("inf")).softmax(-1) @ v


print(f"\n⑦ 일반 구현 vs 융합 커널 (장치 {dev}, 배치 1, 헤드 8, 헤드 차원 64, FP32, 5회 평균)")
for T in (512, 1024, 2048, 4096):
    q, k, v = (torch.randn(1, 8, T, 64, device=dev) for _ in range(3))
    res = {}
    for name, fn in (("naive", naive),
                     ("sdpa", lambda a, b, c: F.scaled_dot_product_attention(a, b, c, is_causal=True))):
        fn(q, k, v); sync()
        t0 = time.perf_counter()
        for _ in range(5):
            o = fn(q, k, v)
        sync()
        res[name] = ((time.perf_counter() - t0) / 5 * 1000, o)
    err = (res["naive"][1] - res["sdpa"][1]).abs().max().item()
    score_mb = 8 * T * T * 4 / 2**20
    print(f"   T={T:5d}: 점수 행렬 {score_mb:7.1f} MB | 일반 {res['naive'][0]:7.2f} ms | "
          f"융합 {res['sdpa'][0]:7.2f} ms | 최대 오차 {err:.1e}")

# ⑧ ---------------------------------------------------------------
print("\n⑧ 어텐션 한 층의 산술 강도 (헤드 32, 헤드 차원 128, BF16, 문맥 8,192)")
Hh, hd, ctx, byt = 32, 128, 8192, 2
for kvh in (32, 8):
    for phase, nq in (("프리필(8,192토큰 한꺼번에)", ctx), ("디코드(새 토큰 1개)", 1)):
        flops = 2 * 2 * Hh * nq * ctx * hd                  # QK^T 와 PV, 곱셈+덧셈
        if phase.startswith("프리필"):
            flops //= 2                                     # 인과 마스크로 절반
        bytes_ = (2 * kvh * ctx * hd + 2 * Hh * nq * hd) * byt   # K,V 읽기 + Q 읽기·O 쓰기
        print(f"   KV 헤드 {kvh:2d} · {phase:18s}: {flops / 1e9:8.2f} GFLOP, "
              f"{bytes_ / 2**20:7.1f} MiB, 강도 {flops / bytes_:7.1f} FLOP/바이트")
