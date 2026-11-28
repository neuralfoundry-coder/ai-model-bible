"""50장 실습 2: 기술보고서 숫자로 하는 '봉투 뒷면 계산'.
(1) 학습 연산 C ≈ 6·N_active·D 를 보고서의 FLOPs 값과 비교
(2) K-EXAONE 하이브리드 어텐션의 KV 캐시 메모리 계산
(3) 깊이 확장(DUS) 파라미터 계산
수치는 각 기술보고서(arXiv 2507.11407, 2601.01739, 2601.07022, 2601.09200, 2601.09066)에서 가져왔다.
실행: python -I -u report_arithmetic.py  (외부 다운로드 없음)
"""
# (1) 학습 연산 추정
rows = [  # 이름, 활성 파라미터, 학습 토큰, 보고서 FLOPs(없으면 None)
    ("EXAONE 4.0 32B (dense)", 32e9, 14e12, 2.69e24),
    ("K-EXAONE 236B-A23B", 23e9, 11e12, 1.52e24),
    ("A.X K1 519B-A33B", 33e9, 10e12, 2.548e24),
    ("Solar Open 102B-A12B", 12e9, 19.7e12, None),
]
print("(1) C = 6·N_active·D 추정 vs 보고서 값")
print(f"{'모델':<26}{'6ND 추정':>12}{'보고서':>12}{'비율':>8}")
for n, a, d, rep in rows:
    est = 6 * a * d
    r = f"{rep:.2e}" if rep else "미기재"
    ratio = f"{rep/est:.2f}" if rep else "-"
    print(f"{n:<26}{est:>12.2e}{r:>12}{ratio:>8}")
# H200 1,536장, 300 TFLOPs/GPU 실효로 A.X K1 연산을 소화하는 데 걸리는 날수
c = 2.548e24; gpus = 1536; eff = 300e12
print(f"\nA.X K1: {c:.3e} FLOPs / ({gpus} GPU × {eff/1e12:.0f} TFLOPs) = {c/(gpus*eff)/86400:.1f}일")
c = 2.548e24; gpus = 1024
print(f"        1,024 GPU였다면                     = {c/(gpus*eff)/86400:.1f}일")

# (2) KV 캐시: K-EXAONE 48층(SWA 36 + 전역 12), KV 헤드 8, head dim 128, BF16
kv_heads, hd, bytes_ = 8, 128, 2
per_tok_layer = 2 * kv_heads * hd * bytes_  # K와 V
ctx, win = 262_144, 128
glob = 12 * per_tok_layer * ctx
swa = 36 * per_tok_layer * win
allg = 48 * per_tok_layer * ctx
print("\n(2) K-EXAONE KV 캐시(시퀀스 1개, BF16)")
print(f"  토큰·층당 KV 바이트 = 2×{kv_heads}×{hd}×{bytes_} = {per_tok_layer} B")
print(f"  전역 12층 × 256K 토큰 = {glob/2**30:.2f} GiB")
print(f"  SWA 36층 × 128 토큰  = {swa/2**20:.2f} MiB")
print(f"  합계                  = {(glob+swa)/2**30:.2f} GiB")
print(f"  48층 모두 전역이었다면 = {allg/2**30:.2f} GiB  (절감 {1-(glob+swa)/allg:.1%})")
swa4k = 36 * per_tok_layer * 4096
print(f"  창이 4,096(EXAONE 4.0식)이면 SWA 부분 = {swa4k/2**20:.1f} MiB")

# (3) DUS: SOLAR: 32층 두 벌, 한쪽 끝 8층 · 다른 쪽 앞 8층 제거
n, m = 32, 8
print(f"\n(3) 깊이 확장 SOLAR: 2×({n}-{m}) = {2*(n-m)}층")
# Llama/Mistral형 7B의 층당 파라미터 근사(d=4096, ffn=14336, GQA 8 KV)
d, f, kvh, h = 4096, 14336, 8, 32
attn = d*d + 2*d*(kvh*d//h) + d*d
mlp = 3*d*f
per_layer = attn + mlp
print(f"    층당 파라미터 ≈ {per_layer/1e6:.0f}M → 16층 추가 시 +{16*per_layer/1e9:.2f}B")
