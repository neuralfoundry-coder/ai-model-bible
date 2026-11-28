"""20장 변형 실험: 손 계산 검증, 스케일링·온도, 컨닝(마스크 제거), 어텐션 지도.
CPU에서 1~2분. 실행: python attention_experiments.py
"""
import math
import torch
import torch.nn.functional as F

from mini_attention import TEXT, TinyGPT, attention

torch.manual_seed(0)


def softmax_by_hand():
    print("[실험 1] 소프트맥스 손 계산 검증 (점수 2, 1, 0)")
    s = torch.tensor([2.0, 1.0, 0.0])
    for t in (0.5, 1.0, 2.0):
        p = (s / t).softmax(-1)
        print(f"  온도 {t:3.1f}: " + "  ".join(f"{x:.3f}" for x in p.tolist()))


def three_token_example():
    print("\n[실험 2] 3토큰 인과 어텐션 (풀이 예제 20-B)")
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    Wq = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    Wk = torch.tensor([[1.0, 1.0], [0.0, 1.0]])
    Wv = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    print("  K =", k.tolist())
    print("  V =", v.tolist())
    out, w = attention(q[None, None], k[None, None], v[None, None], causal=True)
    print("  가중치:")
    for row in w[0, 0].tolist():
        print("   ", "  ".join(f"{p:.3f}" for p in row))
    print("  출력:")
    for row in out[0, 0].tolist():
        print("   ", "  ".join(f"{p:.3f}" for p in row))


def scaling_variance():
    print("\n[실험 3] 내적의 표준편차와 softmax 최댓값 (무작위 q·k, 키 16개)")
    for d in (4, 64, 1024):
        q = torch.randn(2000, d)
        k = torch.randn(2000, 16, d)
        dots = torch.einsum("nd,nkd->nk", q, k)
        raw = dots.softmax(-1).max(-1).values.mean()
        scaled = (dots / math.sqrt(d)).softmax(-1).max(-1).values.mean()
        print(f"  d={d:5d}  std(q·k)={dots.std():6.2f}  "
              f"max p 스케일 없음={raw:.3f}  √d로 나눔={scaled:.3f}")


def train(causal, steps=300):
    chars = sorted(set(TEXT))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in TEXT])
    torch.manual_seed(1)
    model = TinyGPT(len(chars))
    if not causal:  # 마스크를 떼어 낸 '컨닝' 모델
        for b in model.blocks:
            attn = b.attn

            def fwd(x, attn=attn):
                B, T, D = x.shape
                q, k, v = attn.qkv(x).split(D, dim=-1)
                q, k, v = (t.view(B, T, attn.h, D // attn.h).transpose(1, 2) for t in (q, k, v))
                y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                return attn.out(y.transpose(1, 2).reshape(B, T, D))
            attn.forward = fwd
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = {}
    for step in range(steps + 1):
        ix = torch.randint(len(data) - 33, (32,))
        x = torch.stack([data[i:i + 32] for i in ix])
        y = torch.stack([data[i + 1:i + 33] for i in ix])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        if step in (0, 20, 50, 100, 300):
            losses[step] = loss.item()
    return model, chars, stoi, losses


def cheating():
    print("\n[실험 4] 인과 마스크 유무에 따른 학습 손실")
    _, _, _, a = train(True)
    _, _, _, b = train(False)
    for s in a:
        print(f"  step {s:3d}  마스크 있음 {a[s]:.3f}   마스크 없음(컨닝) {b[s]:.3f}")


def attention_map():
    print("\n[실험 5] 학습된 1층 헤드별 어텐션: '그것은' 마지막 글자 '은'이 가장 많이 보는 글자")
    model, chars, stoi, _ = train(True, steps=600)
    s = "고양이가 생선을 먹었다. 그것은"
    idx = torch.tensor([[stoi[c] for c in s]])
    T = idx.size(1)
    x = model.tok(idx) + model.pos(torch.arange(T))
    blk = model.blocks[0]
    h = blk.n1(x)
    B, T, D = h.shape
    q, k, v = blk.attn.qkv(h).split(D, dim=-1)
    q, k, v = (t.view(B, T, blk.attn.h, D // blk.attn.h).transpose(1, 2) for t in (q, k, v))
    _, w = attention(q, k, v, causal=True)
    for head in range(blk.attn.h):
        row = w[0, head, -1]
        top = row.topk(3)
        desc = ", ".join(f"'{s[i]}'(위치{i}) {p:.2f}" for p, i in zip(top.values.tolist(), top.indices.tolist()))
        print(f"  헤드 {head}: {desc}")


if __name__ == "__main__":
    softmax_by_hand()
    three_token_example()
    scaling_variance()
    cheating()
    attention_map()
