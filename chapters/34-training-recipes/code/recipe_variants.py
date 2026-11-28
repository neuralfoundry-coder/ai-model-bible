"""34장 확장 실습: (A) 코사인 vs WSD vs 상수, WSD 분기 감쇠  (B) 배치 크기와 목표 도달 스텝(임계 배치)
(C) μP에서 출력 승수 1/m을 뺐을 때. 데이터는 mup_sweep.py와 같은 합성 교사 과제. CPU 수 분."""
import math, time, copy, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(4)
D_IN, C, BASE = 32, 10, 64
teacher = nn.Sequential(nn.Linear(D_IN, 128), nn.Tanh(), nn.Linear(128, C))
with torch.no_grad():
    X = torch.randn(20000, D_IN); Y = teacher(X * 2).argmax(1)
Xtr, Ytr, Xte, Yte = X[:16000], Y[:16000], X[16000:], Y[16000:]
def mlp(w=256):
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(D_IN, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, C))
def test(m):
    with torch.no_grad(): return F.cross_entropy(m(Xte), Yte).item()
def train(m, opt, lr_fn, steps, start=0, bs=128, seed=2):
    g = torch.Generator().manual_seed(seed + start)
    for t in range(start, start + steps):
        for pg in opt.param_groups: pg["lr"] = lr_fn(t)
        i = torch.randint(0, len(Xtr), (bs,), generator=g)
        loss = F.cross_entropy(m(Xtr[i]), Ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
t0 = time.time()
LR, WU = 2e-3, 100
print("[A] 학습률 스케줄 비교 (폭 256, 최대 LR 2e-3, 웜업 100스텝)")
for T in (1500, 3000):
    cos = lambda t, T=T: LR * min(1, (t + 1) / WU) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, T) / T)))
    m = mlp(); o = torch.optim.Adam(m.parameters()); train(m, o, cos, T)
    print(f"  코사인(총 {T}스텝에 맞춤)       : 테스트 손실 {test(m):.4f}")
m = mlp(); o = torch.optim.Adam(m.parameters()); train(m, o, lambda t: LR * min(1, (t + 1) / WU), 3000)
print(f"  상수(감쇠 없음, 3000스텝)        : 테스트 손실 {test(m):.4f}")
# WSD: 하나의 유지 구간 실행에서 두 지점에 분기해 각각 20% 길이 선형 감쇠
m = mlp(); o = torch.optim.Adam(m.parameters()); stable = lambda t: LR * min(1, (t + 1) / WU)
done = 0
for T in (1500, 3000):
    S = int(T * 0.8); train(m, o, stable, S - done, start=done); done = S
    mb, ob = copy.deepcopy(m), copy.deepcopy(o)
    dec = lambda t, S=S, T=T: LR * (1 - (t - S) / (T - S)) + 1e-6
    train(mb, ob, dec, T - S, start=S)
    print(f"  WSD(유지 {S}스텝에서 분기, 감쇠 {T-S}스텝) : 테스트 손실 {test(mb):.4f}")
print(f"  (A 소요 {time.time()-t0:.0f}s)")

print("\n[B] 배치 크기별 테스트 손실 0.80 도달 스텝 (상수 LR 2e-3, 최대 4000스텝)")
for bs in (16, 32, 64, 128, 256, 512, 1024):
    m = mlp(); o = torch.optim.Adam(m.parameters(), lr=LR); g = torch.Generator().manual_seed(5); hit = None
    for t in range(4000):
        i = torch.randint(0, len(Xtr), (bs,), generator=g)
        loss = F.cross_entropy(m(Xtr[i]), Ytr[i]); o.zero_grad(); loss.backward(); o.step()
        if t % 25 == 24 and test(m) < 0.80: hit = t + 1; break
    s = f"{hit:5d}스텝, 본 표본 {hit*bs:>8,d}개" if hit else "  미도달"
    print(f"  배치 {bs:5d}: {s}")
print(f"  (누적 {time.time()-t0:.0f}s)")

print("\n[C] μP에서 출력 승수 1/m만 뺐을 때 최적 log2(lr) (나머지는 mup_sweep.py와 같음)")
class MLP(nn.Module):
    def __init__(s, w, mult):
        super().__init__(); s.m = w / BASE; s.mult = mult
        s.l1, s.l2, s.l3 = nn.Linear(D_IN, w), nn.Linear(w, w), nn.Linear(w, C); nn.init.zeros_(s.l3.weight)
    def forward(s, x):
        o = s.l3(F.relu(s.l2(F.relu(s.l1(x))))); return o / s.m if s.mult else o
    def groups(s, lr):
        return [{"params": [s.l2.weight, s.l3.weight], "lr": lr / s.m},
                {"params": [s.l1.weight, s.l1.bias, s.l2.bias, s.l3.bias], "lr": lr}]
def run(w, lr, mult):
    torch.manual_seed(1); m = MLP(w, mult); o = torch.optim.Adam(m.groups(lr)); g = torch.Generator().manual_seed(2)
    for _ in range(400):
        i = torch.randint(0, len(Xtr), (128,), generator=g)
        loss = F.cross_entropy(m(Xtr[i]), Ytr[i]); o.zero_grad(); loss.backward(); o.step()
    return test(m)
LRS = [2.0 ** k for k in range(-12, -3)]
for mult in (True, False):
    row = []
    for w in (64, 256, 1024):
        r = [run(w, lr, mult) for lr in LRS]; b = min(range(len(r)), key=lambda i: r[i] if r[i] == r[i] else 9e9)
        row.append(f"폭 {w}: {int(math.log2(LRS[b]))} ({r[b]:.3f})")
    print(f"  {'승수 있음' if mult else '승수 없음'}  " + " | ".join(row))
print(f"\n총 {time.time()-t0:.0f}s")
