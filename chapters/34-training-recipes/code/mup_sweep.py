"""34장 실습: 표준 매개변수화(SP) vs μP — 폭을 바꿔도 최적 학습률이 유지되는가? (CPU 수 분)

과제: 무작위 '교사' 네트워크가 만든 10-클래스 분류 데이터 (외부 데이터 없음)
모델: 3층 MLP, 폭 64 / 256 / 1024, Adam, 400 스텝
μP(Adam 기준, 단순화 버전) — 기준 폭 b=64, 배율 m = width / b
  * 은닉→은닉 행렬의 학습률 ÷ m        (입력층·편향은 그대로)
  * 출력 로짓에 1/m 곱(출력 승수), 출력층은 0으로 초기화
"""
import math, time, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(4)
D_IN, C, BASE = 32, 10, 64
teacher = nn.Sequential(nn.Linear(D_IN, 128), nn.Tanh(), nn.Linear(128, C))
with torch.no_grad():
    X = torch.randn(20000, D_IN); Y = teacher(X * 2).argmax(1)
Xtr, Ytr, Xte, Yte = X[:16000], Y[:16000], X[16000:], Y[16000:]

class MLP(nn.Module):
    def __init__(s, w, mup):
        super().__init__(); s.m = w / BASE if mup else 1.0; s.mup = mup
        s.l1, s.l2, s.l3 = nn.Linear(D_IN, w), nn.Linear(w, w), nn.Linear(w, C)
        if mup: nn.init.zeros_(s.l3.weight)
    def forward(s, x):
        h = F.relu(s.l2(F.relu(s.l1(x))))
        return s.l3(h) / s.m                       # μP 출력 승수 (SP면 m=1)
    def groups(s, lr):
        if not s.mup: return [{"params": s.parameters(), "lr": lr}]
        return [{"params": [s.l2.weight, s.l3.weight], "lr": lr / s.m},   # 폭에 비례하는 fan-in
                {"params": [s.l1.weight, s.l1.bias, s.l2.bias, s.l3.bias], "lr": lr}]

def run(w, lr, mup, steps=400):
    torch.manual_seed(1); m = MLP(w, mup); opt = torch.optim.Adam(m.groups(lr))
    g = torch.Generator().manual_seed(2)
    for _ in range(steps):
        i = torch.randint(0, len(Xtr), (128,), generator=g)
        loss = F.cross_entropy(m(Xtr[i]), Ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
        if not math.isfinite(loss.item()): return float("nan")
    with torch.no_grad(): return F.cross_entropy(m(Xte), Yte).item()

LRS = [2.0 ** k for k in range(-14, -3)]
t0 = time.time()
for mup in (False, True):
    name = "μP" if mup else "SP"
    print(f"\n[{name}] 테스트 손실 (행: 폭, 열: log2 학습률)")
    print("  폭   " + " ".join(f"{int(math.log2(l)):>6d}" for l in LRS) + "   최적 log2(lr)")
    for w in (64, 256, 1024):
        res = [run(w, lr, mup) for lr in LRS]
        best = min(range(len(LRS)), key=lambda i: res[i] if res[i] == res[i] else 9e9)
        cells = " ".join(f"{r:6.3f}" if r == r and r < 9.99 else "  발산" for r in res)
        print(f"  {w:4d} {cells}   {int(math.log2(LRS[best])):>4d}  (손실 {res[best]:.3f})")
print(f"\n총 {time.time()-t0:.0f}s")
