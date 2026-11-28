"""13장 확장 실습: 역전파를 손계산·행렬·PyTorch로 확인하고 변형 실험을 한다.
실행: python backprop_experiments.py  (CPU 수십 초, numpy·torch 필요)"""
import time, numpy as np, torch
torch.manual_seed(0); np.random.seed(0)
sig = lambda z: 1 / (1 + np.exp(-z))

print("=== A. 2-2-1 신경망 한 스텝 손계산 (시그모이드, MSE) ===")
x = np.array([1.0, 0.5]); y = 1.0
W1 = np.array([[0.5, -0.3], [0.2, 0.4]])   # [D_in=2, H=2]
b1 = np.array([0.0, 0.1]); W2 = np.array([0.7, -0.6]); b2 = 0.05
z1 = x @ W1 + b1; h = sig(z1); z2 = h @ W2 + b2; p = sig(z2); L = 0.5 * (p - y) ** 2
print(f"z1={np.round(z1,4)} h={np.round(h,4)} z2={z2:.4f} p={p:.4f} L={L:.4f}")
dp = p - y; dz2 = dp * p * (1 - p); dW2 = dz2 * h; db2 = dz2
dh = dz2 * W2; dz1 = dh * h * (1 - h); dW1 = np.outer(x, dz1); db1 = dz1
print(f"dL/dp={dp:.4f} dL/dz2={dz2:.4f} dL/dW2={np.round(dW2,4)}")
print(f"dL/dh={np.round(dh,4)} dL/dz1={np.round(dz1,4)}")
print(f"dL/dW1=\n{np.round(dW1,4)}")
tW1 = torch.tensor(W1, requires_grad=True); tW2 = torch.tensor(W2, requires_grad=True)
tp = torch.sigmoid(torch.sigmoid(torch.tensor(x) @ tW1 + torch.tensor(b1)) @ tW2 + b2)
(0.5 * (tp - y) ** 2).backward()
print("PyTorch 일치:", np.allclose(tW1.grad.numpy(), dW1), np.allclose(tW2.grad.numpy(), dW2))
lr = 1.0; W1n = W1 - lr * dW1; W2n = W2 - lr * dW2; b1n = b1 - lr*db1; b2n = b2 - lr*db2
p2 = sig(sig(x @ W1n + b1n) @ W2n + b2n)
print(f"lr=1.0 한 스텝 후 p={p2:.4f} L={0.5*(p2-y)**2:.4f}")

print("\n=== B. 학습률 비교 (moons 200점, 2-16-16-1 tanh, 전배치 GD 300스텝) ===")
def moons(n, rng):
    t = np.pi * rng.random(n); lab = np.arange(n) % 2
    X = np.where(lab[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return torch.tensor(X + rng.normal(0, 0.1, X.shape), dtype=torch.float32), torch.tensor(lab, dtype=torch.float32)
X, Y = moons(200, np.random.default_rng(0))
def make(seed, act=torch.nn.Tanh, width=16):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(2, width), act(), torch.nn.Linear(width, width), act(), torch.nn.Linear(width, 1))
for lr in [0.01, 0.1, 1.0, 5.0, 20.0]:
    m = make(0); opt = torch.optim.SGD(m.parameters(), lr=lr); hist = []
    for s in range(300):
        out = m(X).squeeze(1); loss = torch.nn.functional.binary_cross_entropy_with_logits(out, Y)
        opt.zero_grad(); loss.backward(); opt.step(); hist.append(loss.item())
    acc = ((m(X).squeeze(1) > 0).float() == Y).float().mean().item()
    print(f"lr={lr:<5} loss@0={hist[0]:.3f} @50={hist[50]:.3f} @299={hist[-1]:.3f} acc={acc:.3f}")

print("\n=== C. 깊이와 기울기 소실 (20층, 폭 64, 기본 초기화, 입력 256개) ===")
xb = torch.randn(256, 64)
for name, act in [("Sigmoid", torch.nn.Sigmoid), ("Tanh", torch.nn.Tanh), ("ReLU", torch.nn.ReLU)]:
    torch.manual_seed(0)
    layers = [];
    for _ in range(20): layers += [torch.nn.Linear(64, 64), act()]
    net = torch.nn.Sequential(*layers, torch.nn.Linear(64, 1))
    net(xb).pow(2).mean().backward()
    g = [net[2*i].weight.grad.norm().item() for i in range(20)]
    print(f"{name:7s} 1층 {g[0]:.2e}  5층 {g[4]:.2e}  10층 {g[9]:.2e}  20층 {g[19]:.2e}  비(1층/20층) {g[0]/g[19]:.1e}")

print("\n=== D. 수치 미분 vs 역전파 시간 (MLP 2-H-H-1, moons) ===")
for width in [8, 32]:
    m = make(0, width=width); params = list(m.parameters()); N = sum(p.numel() for p in params)
    lossf = lambda: torch.nn.functional.binary_cross_entropy_with_logits(m(X).squeeze(1), Y)
    t0 = time.perf_counter(); m.zero_grad(); lossf().backward(); tb = time.perf_counter() - t0
    gb = torch.cat([p.grad.flatten() for p in params])
    t0 = time.perf_counter(); gn = []; h = 1e-3
    with torch.no_grad():
        for p in params:
            f = p.view(-1)
            for i in range(f.numel()):
                o = f[i].item(); f[i] = o + h; lp = lossf().item(); f[i] = o - h; lm = lossf().item(); f[i] = o
                gn.append((lp - lm) / (2 * h))
    tn = time.perf_counter() - t0; gn = torch.tensor(gn)
    rel = ((gb - gn).norm() / (gb.norm() + gn.norm())).item()
    print(f"width={width:2d} N={N:5d}  역전파 {tb*1e3:.2f} ms  수치미분 {tn*1e3:.0f} ms (순전파 {2*N}회)  상대오차 {rel:.1e}")

print("\n=== E. XOR: 은닉 뉴런 수별 성공률 (시드 20개, tanh, lr=0.5, 2000스텝) ===")
Xx = torch.tensor([[0., 0], [0, 1], [1, 0], [1, 1]]); Yx = torch.tensor([0., 1, 1, 0])
for H in [1, 2, 3, 8]:
    ok = 0
    for seed in range(20):
        torch.manual_seed(seed)
        m = torch.nn.Sequential(torch.nn.Linear(2, H), torch.nn.Tanh(), torch.nn.Linear(H, 1))
        opt = torch.optim.SGD(m.parameters(), lr=0.5)
        for _ in range(2000):
            l = torch.nn.functional.binary_cross_entropy_with_logits(m(Xx).squeeze(1), Yx)
            opt.zero_grad(); l.backward(); opt.step()
        ok += int((((m(Xx).squeeze(1) > 0).float()) == Yx).all())
    print(f"H={H}: {ok}/20 성공")
