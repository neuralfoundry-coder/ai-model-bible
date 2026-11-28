"""1장 확장 실습: (1) 손계산 예제 검증 (2) 학습률 임계값 (3) 미니배치 SGD 비교.
실행: python lr_and_batch.py   (CPU, 수 초)"""
import torch

# (1) 풀이 예제 1: 점 3개, w=b=0, 학습률 0.1, 한 스텝
x3 = torch.tensor([1., 2., 3.]); y3 = torch.tensor([2., 4., 6.])
w = torch.zeros(1, requires_grad=True); b = torch.zeros(1, requires_grad=True)
for s in range(2):
    loss = ((w * x3 + b - y3) ** 2).mean(); loss.backward()
    print(f"[예제1] step {s} loss {loss.item():.4f} dL/dw {w.grad.item():.4f} dL/db {b.grad.item():.4f}")
    with torch.no_grad():
        w -= 0.1 * w.grad; b -= 0.1 * b.grad; w.grad.zero_(); b.grad.zero_()
    print(f"         갱신 후 w {w.item():.4f} b {b.item():.4f}")

# (2) fit_line.py 데이터에서 안정 학습률의 이론 한계 2/λmax
torch.manual_seed(0)
x = torch.linspace(0, 10, 50).unsqueeze(1)
y = 8 * x + 30 + torch.randn_like(x) * 4
H = 2 * torch.tensor([[(x**2).mean(), x.mean()], [x.mean(), 1.0]])
lam = torch.linalg.eigvalsh(H)
print(f"[곡률] 헤세 행렬 고윳값 {lam[0]:.3f}, {lam[1]:.3f} → 안정 한계 2/λmax = {2/lam[1]:.4f}")

def train(lr, steps=2000, batch=None, seed=1):
    g = torch.Generator().manual_seed(seed)
    w = torch.zeros(1, requires_grad=True); b = torch.zeros(1, requires_grad=True)
    for _ in range(steps):
        idx = torch.randint(0, 50, (batch,), generator=g) if batch else slice(None)
        loss = ((w * x[idx] + b - y[idx]) ** 2).mean(); loss.backward()
        with torch.no_grad():
            w -= lr * w.grad; b -= lr * b.grad; w.grad.zero_(); b.grad.zero_()
    full = ((w * x + b - y) ** 2).mean().item()
    return full, w.item(), b.item()

for lr in (0.001, 0.01, 0.02, 0.028, 0.03, 0.05):
    L, wv, bv = train(lr)
    print(f"[학습률] lr {lr:<6} 최종 손실 {L:12.4g}  w {wv:10.4g}  b {bv:10.4g}")

for bs in (1, 5, 50):
    L, wv, bv = train(0.005, steps=4000, batch=bs)
    print(f"[배치] batch {bs:2d} (lr 0.005, 4000스텝) 손실 {L:.3f}  w {wv:.3f}  b {bv:.3f}")
