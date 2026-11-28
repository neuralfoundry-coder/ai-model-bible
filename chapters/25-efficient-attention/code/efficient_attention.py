"""25장 실습: 효율적 어텐션의 핵심 아이디어를 작은 코드로 확인한다.
① 타일 단위 '온라인 소프트맥스'(FlashAttention의 수학)가 일반 어텐션과 같은 답을 내는지
② MHA / GQA / MQA / MLA 의 KV 캐시 메모리 계산
③ 슬라이딩 윈도 마스크와 층을 쌓을 때의 수용 영역
CPU에서 수 초. 실행: python efficient_attention.py
"""
import math
import torch

torch.manual_seed(0)


def naive_attention(q, k, v):
    s = q @ k.T / math.sqrt(q.size(-1))            # [T, T] 점수 행렬을 통째로 만든다
    return s.softmax(-1) @ v


def tiled_attention(q, k, v, block=16):
    """K·V를 block 개씩 잘라 읽으며, 최댓값 m 과 분모 l 을 갱신(online softmax)한다.
    [T, T] 행렬을 한 번도 만들지 않는다 → 메모리 O(T)."""
    T, d = q.shape
    out = torch.zeros_like(q)
    m = torch.full((T, 1), -float("inf"))           # 지금까지 본 점수의 최댓값
    l = torch.zeros(T, 1)                           # 지금까지의 softmax 분모
    for j in range(0, T, block):
        kj, vj = k[j:j + block], v[j:j + block]     # 작업대(SRAM)에 올린 한 조각
        s = q @ kj.T / math.sqrt(d)
        m_new = torch.maximum(m, s.max(-1, keepdim=True).values)
        p = torch.exp(s - m_new)
        scale = torch.exp(m - m_new)                # 예전 결과를 새 기준으로 보정
        l = l * scale + p.sum(-1, keepdim=True)
        out = out * scale + p @ vj
        m = m_new
    return out / l


def kv_cache_bytes(layers, kv_heads, head_dim, tokens, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per        # K와 V, BF16


if __name__ == "__main__":
    # ① 온라인 소프트맥스 검증
    T, d = 256, 64
    q, k, v = (torch.randn(T, d, dtype=torch.float64) for _ in range(3))
    a, b = naive_attention(q, k, v), tiled_attention(q, k, v, block=32)
    print(f"① 타일 어텐션 vs 일반 어텐션: 최대 오차 {(a - b).abs().max().item():.2e}")
    print(f"   일반: 점수 행렬 {T}×{T} = {T * T:,}칸 저장 / 타일: 조각 {T}×32 = {T * 32:,}칸만 작업")

    # ② KV 캐시: Llama-3-8B 모양(32층, 헤드 차원 128)을 기준으로 헤드 공유 방식만 바꿔 본다
    print("\n② KV 캐시 메모리 (32층, 헤드 차원 128, BF16, 토큰 32,768개 기준)")
    for name, kvh in [("MHA  (KV 헤드 32)", 32), ("GQA  (KV 헤드 8) ", 8), ("MQA  (KV 헤드 1) ", 1)]:
        per_tok = kv_cache_bytes(32, kvh, 128, 1)
        total = kv_cache_bytes(32, kvh, 128, 32768)
        print(f"   {name}: 토큰당 {per_tok / 1024:6.0f} KiB, 32K 토큰 {total / 2**30:5.2f} GiB")
    # MLA: 층마다 압축 잠재 벡터(512) + 분리 RoPE 키(64)만 캐시 (DeepSeek-V2/V3 설정)
    mla_tok = 32 * (512 + 64) * 2
    print(f"   MLA  (잠재 512+64)  : 토큰당 {mla_tok / 1024:6.0f} KiB, 32K 토큰 "
          f"{mla_tok * 32768 / 2**30:5.2f} GiB  (같은 32층으로 가정)")

    # ③ 슬라이딩 윈도
    W, T = 4, 10
    i = torch.arange(T)
    mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < W)
    print(f"\n③ 슬라이딩 윈도 마스크 (T={T}, 창 W={W})")
    for row in mask.int().tolist():
        print("   " + " ".join("■" if x else "·" for x in row))
    for L in (1, 8, 32):
        print(f"   {L:2d}층을 쌓으면 마지막 토큰이 간접적으로 닿는 거리 ≈ {L * (W - 1) + 1}  "
              f"(Mistral 7B: W=4096, 32층 → 이론상 약 {32 * 4096:,} 토큰)" if L == 32 else
              f"   {L:2d}층을 쌓으면 마지막 토큰이 간접적으로 닿는 거리 ≈ {L * (W - 1) + 1}")
