"""37장 확장 실습: LoRA 변형 비교 (순수 PyTorch, CPU 1~2분)
(a) 랭크 스윕  (b) alpha/r vs alpha/sqrt(r) (rsLoRA)  (c) LoRA+ 학습률 비율
(d) PiSSA 초기화  (e) DoRA  (f) NF4 코드북 계산과 양자화 오차
실행: python lora_variants.py
"""
import math
import torch
import torch.nn as nn

torch.manual_seed(0)
D, TRUE_RANK, STEPS = 256, 8, 400


def make_task(seed=0):
    g = torch.Generator().manual_seed(seed)
    W0 = torch.randn(D, D, generator=g) / math.sqrt(D)
    # 목표 변화: 특잇값이 빠르게 감소하는 저랭크 + 약한 잡음
    U = torch.linalg.qr(torch.randn(D, TRUE_RANK, generator=g))[0]
    V = torch.linalg.qr(torch.randn(D, TRUE_RANK, generator=g))[0]
    s = torch.tensor([2.0 * 0.6 ** i for i in range(TRUE_RANK)])
    dW = U @ torch.diag(s) @ V.T + 0.002 * torch.randn(D, D, generator=g)
    return W0, W0 + dW


class LoRA(nn.Module):
    def __init__(self, W0, r, alpha, scaling="lora", init="default", dora=False):
        super().__init__()
        self.r = r
        self.scale = alpha / r if scaling == "lora" else alpha / math.sqrt(r)
        if init == "pissa":   # W0의 상위 r개 특잇값 방향으로 A,B 초기화, 잔차를 얼림
            U, S, Vh = torch.linalg.svd(W0)
            sq = S[:r].sqrt()
            self.B = nn.Parameter(U[:, :r] * sq / math.sqrt(self.scale))
            self.A = nn.Parameter((sq[:, None] * Vh[:r]) / math.sqrt(self.scale))
            self.register_buffer("W", W0 - self.scale * self.B.detach() @ self.A.detach())
        else:
            self.register_buffer("W", W0.clone())
            self.A = nn.Parameter(torch.empty(r, D)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.B = nn.Parameter(torch.zeros(D, r))
        self.dora = dora
        if dora:  # 크기 m(열 노름)을 따로 학습
            self.m = nn.Parameter(W0.norm(dim=0, keepdim=True).clone())

    def weight(self):
        Wp = self.W + self.scale * self.B @ self.A
        if self.dora:
            Wp = self.m * Wp / Wp.norm(dim=0, keepdim=True)
        return Wp


def train(W0, Wt, r=8, alpha=16, lr=2e-3, lr_ratio=1.0, steps=STEPS, **kw):
    torch.manual_seed(1)
    mod = LoRA(W0, r, alpha, **kw)
    groups = [{"params": [mod.A], "lr": lr}, {"params": [mod.B], "lr": lr * lr_ratio}]
    if mod.dora:
        groups.append({"params": [mod.m], "lr": lr})
    opt = torch.optim.Adam(groups)
    hist = []
    for t in range(steps):
        x = torch.randn(128, D)
        loss = ((x @ mod.weight().T - x @ Wt.T) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(loss.item())
    return hist


def fmt(h):
    return f"step50 {h[49]:.5f} | step200 {h[199]:.5f} | final {h[-1]:.6f}"


W0, Wt = make_task()
dW = Wt - W0
S = torch.linalg.svdvals(dW)
print("[목표 ΔW] 상위 특잇값:", " ".join(f"{v:.3f}" for v in S[:10]))
for r in (1, 2, 4, 8, 16):
    err = (S[r:] ** 2).sum().sqrt() / (S ** 2).sum().sqrt()
    print(f"  최적 랭크-{r:<2d} 근사 상대오차(Eckart–Young) {err:.4f}")

print("\n(a) 랭크 스윕 (alpha=2r, lr=2e-3)")
for r in (1, 2, 4, 8, 16):
    print(f"  r={r:<2d} 학습파라미터 {2*D*r:>5,}  " + fmt(train(W0, Wt, r=r, alpha=2 * r)))

print("\n(b) 스케일링: alpha=16 고정, 랭크만 키움")
for r in (4, 16, 64):
    a = fmt(train(W0, Wt, r=r, alpha=16, scaling="lora"))
    b = fmt(train(W0, Wt, r=r, alpha=16, scaling="rslora"))
    print(f"  r={r:<2d} LoRA  α/r   : {a}\n       rsLoRA α/√r: {b}")

print("\n(c) LoRA+ : B의 학습률을 A의 λ배 (r=8)")
for lam in (1, 4, 16):
    print(f"  λ={lam:<2d} " + fmt(train(W0, Wt, r=8, alpha=16, lr=1e-3, lr_ratio=lam)))

print("\n(d) 초기화: 기본(B=0) vs PiSSA (r=8)")
print("  default " + fmt(train(W0, Wt, r=8, alpha=16, lr=1e-3)))
print("  PiSSA   " + fmt(train(W0, Wt, r=8, alpha=16, lr=1e-3, init="pissa")))

print("\n(e) DoRA (r=8)")
print("  LoRA " + fmt(train(W0, Wt, r=8, alpha=16, lr=1e-3)))
print("  DoRA " + fmt(train(W0, Wt, r=8, alpha=16, lr=1e-3, dora=True)))

print("\n(f) NF4 코드북 (QLoRA 방식: 비대칭 분위수, 0을 정확히 포함)")
from statistics import NormalDist
N = NormalDist()
off = 0.9677083
pos = [N.inv_cdf(p) for p in torch.linspace(0.5, off, 9).tolist()][1:]   # 8개 양수
neg = [-N.inv_cdf(p) for p in torch.linspace(0.5, off, 8).tolist()][1:]  # 7개 음수
vals = sorted(neg + [0.0] + pos)
m = max(abs(v) for v in vals)
nf4 = torch.tensor([v / m for v in vals])
print("  " + " ".join(f"{v:+.4f}" for v in nf4.tolist()))


def quant(w, code, block=64):
    w = w.reshape(-1, block)
    absmax = w.abs().amax(dim=1, keepdim=True)
    idx = (w / absmax).unsqueeze(-1).sub(code).abs().argmin(-1)
    return (code[idx] * absmax).reshape(-1)


w = torch.randn(1 << 16) * 0.02
int4 = torch.linspace(-1, 1, 16)
for name, code in (("균등 INT4", int4), ("NF4     ", nf4)):
    e = (quant(w, code) - w).pow(2).mean().sqrt() / w.std()
    print(f"  {name} 블록64 absmax  상대 RMSE {e:.4f}")

print("\n(g) 메모리 계산 (7B 근사, 가중치만)")
P = 7e9
for name, bits in (("FP16", 16), ("INT8", 8), ("NF4", 4)):
    print(f"  {name}: {P*bits/8/2**30:5.1f} GiB")
print(f"  NF4 + 블록64 FP32 스케일: {P*(4+32/64)/8/2**30:5.1f} GiB  (+0.5 bit/param)")
print(f"  NF4 + 이중 양자화       : {P*(4+8/64+32/(64*256))/8/2**30:5.1f} GiB  (+{8/64+32/(64*256):.3f} bit/param)")

print("\n(h) 부분공간 유사도 (Hu 2021 7장 방식): r=8과 r=64가 배운 ΔW의 상위 방향이 겹치는가")


def learned_dW(r, seed):
    torch.manual_seed(seed)
    mod = LoRA(W0, r, 2 * r)
    opt = torch.optim.Adam([mod.A, mod.B], lr=2e-3)
    for t in range(STEPS):
        x = torch.randn(128, D)
        loss = ((x @ mod.weight().T - x @ Wt.T) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return (mod.scale * mod.B @ mod.A).detach()


def phi(U1, U2, i, j):  # ||U1[:, :i]^T U2[:, :j]||_F^2 / min(i, j)
    return (U1[:, :i].T @ U2[:, :j]).pow(2).sum().item() / min(i, j)


U8 = torch.linalg.svd(learned_dW(8, 1))[0]
U64 = torch.linalg.svd(learned_dW(64, 2))[0]
Ut = torch.linalg.svd(dW)[0]
for i in (1, 2, 4, 8):
    print(f"  상위 {i}방향: φ(r8, r64) {phi(U8, U64, i, i):.3f} | φ(r8, 정답) {phi(U8, Ut, i, i):.3f}")
Ur = torch.linalg.qr(torch.randn(D, 8))[0]
print(f"  비교: 무작위 8차원 부분공간과의 φ {phi(U8, Ur, 8, 8):.3f} (기댓값 8/256 = {8/256:.3f})")
