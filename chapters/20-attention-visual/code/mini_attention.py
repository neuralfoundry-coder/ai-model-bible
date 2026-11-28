"""20장 실습: 어텐션을 처음부터 구현하고, 작은 GPT로 글자 단위 언어 모델을 학습한다.
CPU에서 1~2분. 실행: python mini_attention.py
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


# ── 1단계: 손으로 따라가는 어텐션 ───────────────────────────────
def attention(q, k, v, causal=False):
    """q,k,v: [B, H, T, d]  →  출력 [B, H, T, d], 가중치 [B, H, T, T]"""
    d = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)          # ①② 점수 / √d
    if causal:                                                 # ③ 미래 가리기
        T = q.size(-2)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    weights = scores.softmax(dim=-1)                           # ④ 합이 1
    return weights @ v, weights                                # ⑤ 가중합


def demo_by_hand():
    words = ["고양이가", "생선을", "먹었다", "그것은"]
    # 2차원 장난감 임베딩: 첫 축 = '동물다움', 둘째 축 = '음식다움'
    x = torch.tensor([[1.0, 0.1], [0.1, 1.0], [0.3, 0.3], [0.9, 0.2]])
    q = k = v = x[None, None]                                   # [1,1,4,2]
    _, w = attention(q, k, v)
    print("'그것은'이 보는 곳:")
    for word, p in zip(words, w[0, 0, 3].tolist()):
        print(f"  {word:6s} {p:.2f} " + "█" * int(p * 40))


# ── 2단계: 멀티헤드 어텐션과 미니 GPT ───────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        # [B,T,D] → [B,H,T,D/H] : 헤드마다 다른 '탐정'
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # 실전용 융합 커널
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.attn = MultiHeadAttention(dim, heads)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.attn(self.n1(x))   # 단어끼리 대화 + 잔차
        return x + self.ffn(self.n2(x))  # 각자 생각 정리 + 잔차


class TinyGPT(nn.Module):
    def __init__(self, vocab, dim=64, heads=4, layers=2, ctx=32):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(ctx, dim)
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(layers)])
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.ctx = ctx

    def forward(self, idx):
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(T))
        return self.head(self.norm(self.blocks(x)))

    @torch.no_grad()
    def generate(self, idx, n):
        for _ in range(n):
            logits = self(idx[:, -self.ctx:])[:, -1]
            idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)], dim=1)
        return idx


TEXT = (
    "어텐션은 문장 속 단어들이 서로를 바라보는 방법이다. "
    "고양이가 생선을 먹었다. 그것은 배가 불렀다. "
    "트랜스포머는 어텐션과 피드포워드를 차곡차곡 쌓은 모델이다. "
) * 40


def train_tiny_gpt(steps=600):
    chars = sorted(set(TEXT))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in TEXT])
    model = TinyGPT(len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    print(f"\n파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    for step in range(steps + 1):
        ix = torch.randint(len(data) - 33, (32,))
        x = torch.stack([data[i:i + 32] for i in ix])
        y = torch.stack([data[i + 1:i + 33] for i in ix])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 150 == 0:
            print(f"step {step:4d}  loss {loss.item():.3f}")
    start = torch.tensor([[stoi["고"]]])
    out = model.generate(start, 40)[0].tolist()
    print("생성:", "".join(chars[i] for i in out))
    return loss.item()


if __name__ == "__main__":
    demo_by_hand()
    final = train_tiny_gpt()
    assert final < 1.0, "학습이 충분히 되지 않았습니다"
