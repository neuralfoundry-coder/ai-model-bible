"""23장 실습: 세 가지 마스크, MLM 80/10/10, 학습 신호 개수, 마스크와 KV 캐시 재사용.
CPU 수 초. 실행: python three_masks.py
"""
import torch

torch.manual_seed(0)


def show(name, m):
    print(f"[{name}]")
    for row in m.int().tolist():
        print("   " + " ".join("■" if v else "·" for v in row))


def masks(T=6, prefix=2):
    full = torch.ones(T, T, dtype=torch.bool)               # 인코더: 전부 허용
    causal = torch.tril(full)                                # 디코더: 아래 삼각형
    pre = causal.clone(); pre[:, :prefix] = True             # 접두사 LM
    pre[prefix:, :] = causal[prefix:, :] | pre[prefix:, :]
    pre[:prefix, prefix:] = False
    return full, causal, pre


def mlm_demo(n=100_000, vocab=30_000, mask_id=103):
    print("\n[MLM 80/10/10 규칙을 10만 토큰에 적용]")
    x = torch.randint(1000, vocab, (n,))
    chosen = torch.rand(n) < 0.15
    r = torch.rand(n)
    to_mask = chosen & (r < 0.8)
    to_rand = chosen & (r >= 0.8) & (r < 0.9)
    y = x.clone()
    y[to_mask] = mask_id
    y[to_rand] = torch.randint(1000, vocab, (int(to_rand.sum()),))
    keep = chosen & (r >= 0.9)
    print(f"  선택(학습 신호) {int(chosen.sum()):6d}  ({chosen.float().mean():.3f})")
    print(f"   ├ [MASK]      {int(to_mask.sum()):6d}  ({to_mask.sum()/chosen.sum():.3f})")
    print(f"   ├ 무작위 단어 {int(to_rand.sum()):6d}  ({to_rand.sum()/chosen.sum():.3f})")
    print(f"   └ 그대로      {int(keep.sum()):6d}  ({keep.sum()/chosen.sum():.3f})")
    print(f"  입력에 보이는 [MASK] 비율: {(y == mask_id).float().mean():.3f}")


def signal_count(T=512):
    print(f"\n[길이 {T} 문장 하나에서 얻는 학습 문제 수]")
    print(f"  인코더(MLM 15%): 약 {int(T * 0.15)}개")
    print(f"  디코더(다음 토큰): {T - 1}개")


def kv_reuse(T=5, d=4):
    print("\n[새 토큰이 붙을 때 앞 토큰 출력이 바뀌는가?]")
    x = torch.randn(T + 1, d)
    def attn(x, causal):
        s = x @ x.T / d ** 0.5
        if causal:
            s = s.masked_fill(~torch.tril(torch.ones(len(x), len(x), dtype=torch.bool)), float("-inf"))
        return s.softmax(-1) @ x
    for name, c in (("인과(디코더)", True), ("양방향(인코더)", False)):
        a, b = attn(x[:T], c), attn(x, c)[:T]
        print(f"  {name}: 앞 {T}개 토큰 출력의 최대 변화 = {(a - b).abs().max():.6f}")


if __name__ == "__main__":
    for n, m in zip(("인코더: 양방향", "디코더: 인과", "접두사 LM (접두사 2)"), masks()):
        show(n, m)
    mlm_demo()
    signal_count()
    kv_reuse()
