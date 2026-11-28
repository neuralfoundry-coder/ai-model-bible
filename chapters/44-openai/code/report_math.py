"""44장 풀이 예제 검산: 6ND 연산, pass@k 불편 추정량, MXFP4 메모리."""
from math import comb

def train_flops(n_params, n_tokens):
    return 6 * n_params * n_tokens

def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1 - comb(n - c, k) / comb(n, k)

print("[6ND] GPT-3 175B, 300B tok: %.3e FLOP" % train_flops(175e9, 300e9))
print("[6ND] GPT-3 13B,  300B tok: %.3e FLOP" % train_flops(13e9, 300e9))
sec = train_flops(175e9, 300e9) / (1000 * 312e12 * 0.4)
print("가정(1,000장×312TFLOPs×MFU40%%): %.2e s = %.1f 일" % (sec, sec / 86400))
print("Chinchilla 20tok/param, 175B: %.2e tokens" % (20 * 175e9))
for n, c, k in [(10, 3, 1), (10, 3, 5), (20, 2, 1), (20, 2, 10)]:
    print(f"pass@{k} (n={n}, c={c}) = {pass_at_k(n, c, k):.4f}  | 복원추출 근사 = {1-(1-c/n)**k:.4f}")
bits = 4 + 8 / 32
print("MXFP4 비트/값 = %.2f, 117B → %.1f GB, BF16 → %.0f GB" % (bits, 117e9 * bits / 8 / 1e9, 117e9 * 2 / 1e9))
print("활성 비율 120b = %.1f%%, 20b = %.1f%%" % (5.1 / 117 * 100, 3.6 / 21 * 100))
