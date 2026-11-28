"""22장 실습: 현대 GPT 블록(RMSNorm + RoPE 어텐션 + SwiGLU + 잔차)을 조립하고
① 정규화 비교  ② FFN 파라미터 맞추기  ③ Llama-2-7B 크기 계산  ④ Pre-LN vs Post-LN 실험을 한다.
CPU에서 수 분(부하 없는 M 시리즈 기준 약 2~4분). 실행: python gpt_block.py
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(2)


# ── 부품 1: RMSNorm [Zhang & Sennrich 2019] ─────────────────────
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):                       # 평균은 빼지 않고 크기(RMS)만 맞춘다
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


# ── 부품 2: RoPE (21장) ────────────────────────────────────────
def rope(x, base=10000.0):
    T, d = x.shape[-2], x.shape[-1]
    inv = 1.0 / base ** (torch.arange(0, d, 2, device=x.device).float() / d)
    ang = torch.outer(torch.arange(T, device=x.device).float(), inv)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


# ── 부품 3: 인과 멀티헤드 어텐션 (20장) ──────────────────────────
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


# ── 부품 4: FFN 두 종류 ─────────────────────────────────────────
class GeluFFN(nn.Module):                        # 원조/GPT-2 방식: d → 4d → d
    def __init__(self, d):
        super().__init__()
        self.up, self.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class SwiGLU(nn.Module):                         # Llama 방식: 문지기(gate) × 내용(up)
    def __init__(self, d, hidden=None):
        super().__init__()
        hidden = hidden or int(8 * d / 3)        # 파라미터 수를 GELU-FFN과 맞추는 2/3 규칙
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ── 조립: 블록 ─────────────────────────────────────────────────
class Block(nn.Module):
    def __init__(self, d, heads, pre_ln=True, norm=RMSNorm):
        super().__init__()
        self.pre = pre_ln
        self.n1, self.n2 = norm(d), norm(d)
        self.attn, self.ffn = Attention(d, heads), SwiGLU(d)

    def forward(self, x):
        if self.pre:                              # Pre-LN: 지름길(잔차)은 깨끗하게 둔다
            x = x + self.attn(self.n1(x))
            return x + self.ffn(self.n2(x))
        x = self.n1(x + self.attn(x))             # Post-LN: 더한 뒤 정규화 (원조 2017)
        return self.n2(x + self.ffn(x))


class GPT(nn.Module):
    def __init__(self, vocab, d, heads, layers, pre_ln=True):
        super().__init__()
        norm = RMSNorm if pre_ln else nn.LayerNorm
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, pre_ln, norm) for _ in range(layers))
        self.norm = RMSNorm(d) if pre_ln else nn.Identity()
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def count(m):
    return sum(p.numel() for p in m.parameters())


def llama2_7b_params(d=4096, layers=32, ffn=11008, vocab=32000):
    attn = 4 * d * d                       # Wq, Wk, Wv, Wo
    mlp = 3 * d * ffn                      # gate, up, down
    norms = 2 * d
    per_layer = attn + mlp + norms
    total = layers * per_layer + 2 * vocab * d + d   # 입력 임베딩 + 출력 헤드(묶지 않음) + 최종 norm
    return per_layer, total


def make_batch(B=16, T=32, vocab=32):
    """합성 과제: 수열을 앞 절반 보여 주고 그대로 반복(복사 과제). 어텐션이 필요하다."""
    half = torch.randint(0, vocab, (B, T // 2))
    seq = torch.cat([half, half], 1)
    return seq[:, :-1], seq[:, 1:]


def train(pre_ln, layers=12, steps=200, lr=3e-3):
    torch.manual_seed(1)
    m = GPT(32, 64, 4, layers, pre_ln)
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    hist = []
    for s in range(steps + 1):
        x, y = make_batch()
        logits = m(x)
        # 복사 구간(뒤 절반)에서만 채점
        loss = F.cross_entropy(logits[:, 15:].flatten(0, 1), y[:, 15:].flatten())
        opt.zero_grad()
        loss.backward()
        if s == 0:
            g = [b.attn.qkv.weight.grad.norm().item() for b in m.blocks]
        opt.step()
        if s % 50 == 0:
            hist.append(loss.item())
    return hist, g


if __name__ == "__main__":
    # ① 정규화 비교
    x = torch.tensor([[2.0, 4.0, 6.0, 8.0]])
    ln, rms = nn.LayerNorm(4, elementwise_affine=False), RMSNorm(4)
    print("① 입력          :", x.tolist()[0])
    print("   LayerNorm     :", [round(v, 3) for v in ln(x).tolist()[0]], "(평균 0, 분산 1)")
    print("   RMSNorm       :", [round(v, 3) for v in rms(x).tolist()[0]], "(크기만 1로, 부호·비율 유지)")

    # ② FFN 파라미터
    d = 512
    print(f"\n② d={d}  GELU-FFN {count(GeluFFN(d)):,}  vs  SwiGLU(8d/3) {count(SwiGLU(d)):,}")

    # ③ Llama-2-7B
    per, tot = llama2_7b_params()
    print(f"\n③ Llama-2-7B 설정으로 계산: 층당 {per / 1e6:.1f}M, 전체 {tot / 1e9:.3f}B")

    # 블록 하나 통과
    blk = Block(64, 4)
    out = blk(torch.randn(2, 10, 64))
    print(f"\n블록 입출력 모양: [2, 10, 64] → {list(out.shape)}  블록 파라미터 {count(blk):,}")

    # ④ Pre-LN vs Post-LN (12층, warmup 없음)
    for lr in (3e-3, 1e-2):
        print(f"\n④ 12층 복사 과제, warmup 없이 lr={lr:g}  (균등 추측 손실 ln 32 = {math.log(32):.3f})")
        for name, pre in [("Pre-LN ", True), ("Post-LN", False)]:
            hist, g = train(pre, lr=lr)
            print(f"   {name} loss(0,50,100,150,200 step): " + " → ".join(f"{h:.3f}" for h in hist))
            print(f"           초기 기울기 크기 1층 {g[0]:.3f} / 6층 {g[5]:.3f} / 12층 {g[-1]:.3f}")
