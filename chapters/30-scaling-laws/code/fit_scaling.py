"""30장 실습: 작은 트랜스포머 6종을 직접 학습해 스케일링 법칙을 피팅한다 (CPU 약 5~15분).

데이터: 이 책의 원고(chapters/*/index.md)를 바이트 단위로 사용 (외부 다운로드 없음).
1) 폭만 다른 모델 6개를 같은 토큰 수만큼 학습 → 검증 손실 L(N)
2) L(N) = E + A / N^alpha 피팅 (scipy)
3) Chinchilla 논문의 피팅 계수로 계산 예산별 최적 N, D 계산
"""
import glob, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import curve_fit

torch.manual_seed(0); np.random.seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
text = "\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{ROOT}/*/index.md")))
data = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
n = int(len(data) * 0.9); train, val = data[:n], data[n:]
print(f"말뭉치 {len(data):,} 바이트 (학습 {len(train):,} / 검증 {len(val):,})")
T, B, STEPS = 64, 32, 600
torch.set_num_threads(max(1, os.cpu_count() // 2))

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.att = nn.MultiheadAttention(d, h, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(s, x, mask):
        y = s.ln1(x); x = x + s.att(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + s.mlp(s.ln2(x))

class LM(nn.Module):
    def __init__(s, d, L=2, h=4):
        super().__init__(); s.emb = nn.Embedding(256, d); s.pos = nn.Embedding(T, d)
        s.blocks = nn.ModuleList(Block(d, h) for _ in range(L)); s.ln = nn.LayerNorm(d); s.out = nn.Linear(d, 256)
    def forward(s, x):
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        h = s.emb(x) + s.pos(torch.arange(T))
        for b in s.blocks: h = b(h, mask)
        return s.out(s.ln(h))

def batch(src):
    i = torch.randint(0, len(src) - T - 1, (B,))
    return torch.stack([src[j:j+T] for j in i]), torch.stack([src[j+1:j+T+1] for j in i])

@torch.no_grad()
def evaluate(m):
    g = torch.Generator().manual_seed(1); losses = []
    for _ in range(20):
        i = torch.randint(0, len(val) - T - 1, (B,), generator=g)
        x = torch.stack([val[j:j+T] for j in i]); y = torch.stack([val[j+1:j+T+1] for j in i])
        losses.append(F.cross_entropy(m(x).view(-1, 256), y.view(-1)).item())
    return float(np.mean(losses))

Ns, Ls = [], []
for d in (16, 32, 48, 64, 96, 128):
    m = LM(d); N = sum(p.numel() for n_, p in m.named_parameters() if "emb" not in n_ and "pos" not in n_)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3 if d <= 64 else 2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=STEPS, pct_start=0.1)
    t0 = time.time()
    for _ in range(STEPS):
        x, y = batch(train); loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    L = evaluate(m); Ns.append(N); Ls.append(L)
    print(f"d={d:4d}  비임베딩 파라미터 N={N:8,d}  검증 손실 {L:.4f} 나트/바이트  ({time.time()-t0:.0f}s)")

f = lambda N, E, A, a: E + A * N ** (-a)
(E, A, a), _ = curve_fit(f, np.array(Ns, float), np.array(Ls), p0=(1.5, 10, 0.3), maxfev=20000)
print(f"\n피팅: L(N) = {E:.3f} + {A:.2f} / N^{a:.3f}")
for N, L in zip(Ns, Ls): print(f"  N={N:8,d}  실제 {L:.4f}  예측 {f(N,E,A,a):.4f}")
print(f"외삽: N=1,000,000 이면 예측 손실 {f(1e6,E,A,a):.3f} (같은 데이터·스텝 조건)")
la, lb = np.polyfit(np.log(Ns), np.log(np.array(Ls) - E), 1)
print(f"로그-로그 직선 기울기(L-E 대 N): {la:.3f}")

print("\n[Chinchilla 접근법 3의 공개 계수로 최적 배분 계산]")
E0, A0, B0, al, be = 1.69, 406.4, 410.7, 0.34, 0.28
G = (al * A0 / (be * B0)) ** (1 / (al + be))
for C in (1e21, 5.76e23, 3.8e25):
    Nopt = G * (C / 6) ** (be / (al + be)); Dopt = (C / 6) / Nopt
    print(f"  C={C:.2e} FLOPs → N*={Nopt/1e9:7.1f}B, D*={Dopt/1e9:8.0f}B 토큰, D/N={Dopt/Nopt:5.1f}")
