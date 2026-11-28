"""15장 확장 실습: 장거리 기억 과제를 더 오래 학습하기.
길이 L 시퀀스의 첫 기호(8종)를 맨 끝 출력에서 맞힌다. 나머지 위치는 무작위 방해 기호."""
import torch, torch.nn as nn, torch.nn.functional as F, time
torch.set_num_threads(4)
def run(kind, L, steps=2000, seed=0):
    torch.manual_seed(seed)
    emb = nn.Embedding(8, 32); rnn = {'rnn': nn.RNN, 'gru': nn.GRU, 'lstm': nn.LSTM}[kind](32, 64, batch_first=True)
    if kind == 'lstm':
        with torch.no_grad(): rnn.bias_ih_l0[64:128].fill_(1.0)  # 망각 게이트 편향 1
    head = nn.Linear(64, 8); ps = [*emb.parameters(), *rnn.parameters(), *head.parameters()]
    opt = torch.optim.Adam(ps, 2e-3); hit = None
    data = lambda n: (lambda x: (x, x[:, 0]))(torch.randint(0, 8, (n, L)))
    for s in range(1, steps + 1):
        x, y = data(64); loss = F.cross_entropy(head(rnn(emb(x))[0][:, -1]), y)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
        if hit is None and s % 100 == 0:
            with torch.no_grad():
                x, y = data(500)
                if (head(rnn(emb(x))[0][:, -1]).argmax(-1) == y).float().mean() > 0.95: hit = s
    with torch.no_grad():
        x, y = data(2000); acc = (head(rnn(emb(x))[0][:, -1]).argmax(-1) == y).float().mean().item()
    return acc, hit
t0 = time.time()
for L in (10, 30, 60):
    row = []
    for k in ('rnn', 'gru', 'lstm'):
        acc, hit = run(k, L); row.append(f"{k.upper()}:{acc:.2f}(95%도달:{hit if hit else '-'})")
    print(f"L={L:2d}  " + "  ".join(row), flush=True)
print(f"우연 수준 0.125, 총 {time.time()-t0:.0f}s")
