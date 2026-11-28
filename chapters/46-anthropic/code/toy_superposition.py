"""Toy Models of Superposition(Elhage et al. 2022) 축소 재현.
특징 5개를 2차원에 넣는 모델 x' = ReLU(W^T W x + b)를 학습하고,
특징 희소도에 따라 몇 개의 특징이 '표현되는지'(W 열 노름 > 0.5) 본다. CPU 수 초."""
import torch
torch.manual_seed(0)
n, m = 5, 2
imp = torch.tensor([0.9 ** i for i in range(n)])  # 특징 중요도
def train(S, steps=4000, batch=1024):
    W = torch.nn.Parameter(torch.randn(m, n) * 0.1); b = torch.nn.Parameter(torch.zeros(n))
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(steps):
        x = torch.rand(batch, n) * (torch.rand(batch, n) > S).float()  # 확률 S로 0
        y = torch.relu(x @ W.T @ W + b)
        loss = (imp * (y - x) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return W.detach(), loss.item()
for S in [0.0, 0.7, 0.9, 0.97]:
    W, L = train(S)
    norms = W.norm(dim=0)
    G = (W.T @ W); off = (G - torch.diag(torch.diag(G))).abs().max().item()
    print(f"희소도 S={S:<4}  손실={L:.4f}  열 노름={[round(v,2) for v in norms.tolist()]}  "
          f"표현된 특징={int((norms>0.5).sum())}/5  최대 간섭|W_i·W_j|={off:.2f}")
