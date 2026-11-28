"""15장 확장 실습: (1) 파라미터 수 (2) 손계산 LSTM 한 스텝 검증 (3) 기울기 소실 측정
(4) 장거리 기억 과제 (5) Seq2Seq 뒤집기 과제: 어텐션 유무 비교. CPU 수 분."""
import torch, torch.nn as nn, torch.nn.functional as F, time, math
torch.set_num_threads(4)

print("== (1) 파라미터 수 (입력 64, 은닉 192) ==")
for name, cls in [('RNN', nn.RNN), ('GRU', nn.GRU), ('LSTM', nn.LSTM)]:
    print(f"{name:4s} {sum(p.numel() for p in cls(64, 192).parameters()):,}")

print("\n== (2) 스칼라 LSTM 한 스텝 (풀이 예제 15-2) ==")
x, h0, c0 = 1.0, 0.5, 2.0
sig = lambda z: 1 / (1 + math.exp(-z))
# 게이트별 (w_h, w_x, b)
Wf, Wi, Wc, Wo = (0.5, 1.0, 1.0), (1.0, 0.5, -1.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)
pre = lambda w: w[0] * h0 + w[1] * x + w[2]
f, i, g, o = sig(pre(Wf)), sig(pre(Wi)), math.tanh(pre(Wc)), sig(pre(Wo))
c1 = f * c0 + i * g; h1 = o * math.tanh(c1)
print(f"f={f:.4f} i={i:.4f} g={g:.4f} o={o:.4f}  c1={c1:.4f} h1={h1:.4f}")
cell = nn.LSTMCell(1, 1)
with torch.no_grad():  # PyTorch 게이트 순서: i, f, g, o
    cell.weight_ih.copy_(torch.tensor([[Wi[1]], [Wf[1]], [Wc[1]], [Wo[1]]]))
    cell.weight_hh.copy_(torch.tensor([[Wi[0]], [Wf[0]], [Wc[0]], [Wo[0]]]))
    cell.bias_ih.copy_(torch.tensor([Wi[2], Wf[2], Wc[2], Wo[2]])); cell.bias_hh.zero_()
    hh, cc = cell(torch.tensor([[x]]), (torch.tensor([[h0]]), torch.tensor([[c0]])))
print(f"nn.LSTMCell 검증: c1={cc.item():.4f} h1={hh.item():.4f}")

print("\n== (3) 기울기 소실: ||dh_T/dh_t|| (무작위 초기화, H=64, 입력 잡음) ==")
torch.manual_seed(0)
T, H = 100, 64
xs = torch.randn(1, T, H)
for name, cls in [('RNN', nn.RNN), ('GRU', nn.GRU), ('LSTM', nn.LSTM)]:
    torch.manual_seed(0); m = cls(H, H, batch_first=True)
    if name == 'LSTM':
        with torch.no_grad(): m.bias_ih_l0[H:2*H].fill_(1.0)  # 망각 게이트 편향 1
    hs = []; h = None; inp = xs.clone()
    for t in range(T):
        y, h = m(inp[:, t:t+1], h)
        if isinstance(h, tuple): h[0].retain_grad(); hs.append(h[0])
        else: h.retain_grad(); hs.append(h)
    hs[-1].sum().backward()
    row = "  ".join(f"d={d}:{hs[T-1-d].grad.norm().item():.1e}" for d in (1, 10, 25, 50, 99))
    print(f"{name:4s} {row}")

print("\n== (4) 장거리 기억: 길이 L 시퀀스의 첫 기호(8종)를 맨 끝에서 맞히기 ==")
def run_memory(kind, L, steps=400, seed=0):
    torch.manual_seed(seed)
    emb = nn.Embedding(9, 32); rnn = {'rnn': nn.RNN, 'gru': nn.GRU, 'lstm': nn.LSTM}[kind](32, 64, batch_first=True)
    head = nn.Linear(64, 8); ps = [*emb.parameters(), *rnn.parameters(), *head.parameters()]
    opt = torch.optim.Adam(ps, 3e-3)
    def data(n):
        first = torch.randint(0, 8, (n,)); x = torch.full((n, L), 8); x[:, 0] = first
        noise = torch.rand(n, L) < 0.5; x[noise] = torch.randint(0, 8, (int(noise.sum()),)); x[:, 0] = first
        return x, first
    for _ in range(steps):
        x, y = data(64); out, _ = rnn(emb(x)); loss = F.cross_entropy(head(out[:, -1]), y)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
    with torch.no_grad():
        x, y = data(2000); acc = (head(rnn(emb(x))[0][:, -1]).argmax(-1) == y).float().mean().item()
    return acc
t0 = time.time()
for L in (5, 20, 50, 100):
    print(f"L={L:3d}  " + "  ".join(f"{k.upper()}:{run_memory(k, L):.2f}" for k in ('rnn', 'gru', 'lstm')))
print(f"(우연 수준 0.125, {time.time()-t0:.0f}s)")

print("\n== (5) Seq2Seq 숫자열 뒤집기: 어텐션 없음 vs 있음 (GRU, 은닉 64) ==")
class S2S(nn.Module):
    def __init__(s, attn):
        super().__init__(); s.attn = attn; s.emb = nn.Embedding(12, 32)  # 0-9 숫자, 10=<시작>, 11=패딩없음
        s.enc = nn.GRU(32, 64, batch_first=True); s.dec = nn.GRU(32 + (64 if attn else 0), 64, batch_first=True)
        s.out = nn.Linear(64 * (2 if attn else 1), 10)
    def forward(s, src, tgt_in):
        H, h = s.enc(s.emb(src)); logits = []; ctx = torch.zeros(src.size(0), 64)
        for t in range(tgt_in.size(1)):
            e = s.emb(tgt_in[:, t:t+1])
            if s.attn:
                y, h = s.dec(torch.cat([e, ctx[:, None]], -1), h); q = y[:, 0]
                w = torch.softmax((H @ q[:, :, None]).squeeze(-1), -1); ctx = (w[:, :, None] * H).sum(1)
                logits.append(s.out(torch.cat([q, ctx], -1)))
            else:
                y, h = s.dec(e, h); logits.append(s.out(y[:, 0]))
        return torch.stack(logits, 1)
    def greedy(s, src):
        tok = torch.full((src.size(0), 1), 10); outs = []
        # 탐욕 디코딩: 매번 전체를 다시 계산(짧은 길이라 단순하게)
        for t in range(src.size(1)):
            nxt = s.forward(src, tok)[:, -1].argmax(-1, keepdim=True); outs.append(nxt); tok = torch.cat([tok, nxt], 1)
        return torch.cat(outs, 1)
def run_s2s(attn, L, steps=1500):
    torch.manual_seed(0); m = S2S(attn); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(steps):
        src = torch.randint(0, 10, (64, L)); tgt = src.flip(1)
        tgt_in = torch.cat([torch.full((64, 1), 10), tgt[:, :-1]], 1)  # 교사 강요
        loss = F.cross_entropy(m(src, tgt_in).reshape(-1, 10), tgt.reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    with torch.no_grad():
        src = torch.randint(0, 10, (500, L)); pred = m.greedy(src); tgt = src.flip(1)
        return (pred == tgt).float().mean().item(), (pred == tgt).all(1).float().mean().item()
t0 = time.time()
for L in (5, 10, 20):
    a0, s0 = run_s2s(False, L); a1, s1 = run_s2s(True, L)
    print(f"L={L:2d}  어텐션 없음: 글자 {a0:.3f} / 문장 {s0:.3f}   어텐션: 글자 {a1:.3f} / 문장 {s1:.3f}")
print(f"({time.time()-t0:.0f}s)")
