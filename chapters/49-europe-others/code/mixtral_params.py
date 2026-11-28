"""49장 실습: 공개 구성값으로 Mistral 7B / Mixtral 8x7B 파라미터와 SWA 수용 영역 계산.
구성값은 각 모델의 공개 config(Hugging Face mistralai/*)와 논문[Jiang 2023, 2024] 기준.
실행: python -I -u mixtral_params.py (다운로드 없음)
"""
def count(d, L, ffn, heads, kv, vocab, experts=1, tied=False):
    hd = d // heads
    attn = d*d + 2*d*(kv*hd) + d*d          # Q, K, V, O
    expert = 3*d*ffn                         # SwiGLU: gate, up, down
    router = d*experts if experts > 1 else 0
    norms = 2*d
    per_layer = attn + experts*expert + router + norms
    emb = vocab*d*(1 if tied else 2)
    total = L*per_layer + emb + d
    return total, attn, expert

cfg = dict(d=4096, L=32, ffn=14336, heads=32, kv=8, vocab=32000)
t7, a, e = count(**cfg)
t87, _, _ = count(**cfg, experts=8)
active = t87 - 32*6*e                        # top-2: 8개 중 6개 전문가는 쉼
print(f"층당 어텐션 {a/1e6:.1f}M, 전문가(FFN) 1개 {e/1e6:.1f}M")
print(f"Mistral 7B 총 파라미터      : {t7/1e9:.2f}B")
print(f"Mixtral 8x7B 총 파라미터    : {t87/1e9:.2f}B  (단순 8×7.24 = {8*t7/1e9:.1f}B 아님)")
print(f"Mixtral 8x7B 토큰당 활성    : {active/1e9:.2f}B  (top-2)")
print(f"공유 부분(어텐션·임베딩 등) : {(t87-32*8*e)/1e9:.2f}B")

print("\nSWA 이론적 수용 영역 = 층 수 × 창")
for W in (4096,):
    for L in (1, 8, 32):
        print(f"  W={W}, 층 {L:>2} → {L*W:,} 토큰")
print("\nKV 캐시(BF16, 배치 1): 전역 vs 롤링 버퍼 W=4096")
per_tok = 2*8*128*2*32   # K,V × KV헤드 × 헤드차원 × 바이트 × 층
for T in (4096, 32768, 131072):
    print(f"  T={T:>7,}: 전역 {per_tok*T/2**30:6.2f} GiB | SWA {per_tok*min(T,4096)/2**30:5.2f} GiB")
