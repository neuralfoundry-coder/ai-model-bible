"""4장 확장 실습: 1차원 손 추적, 전진 모드(이중수), 수렴 속도, 안장점, 미니배치 잡음, 백트래킹, autograd 함정."""
import math
import torch

print("== 1) L=(w-3)^2, w0=0 손 추적 ==")
for lr in [0.1, 0.5, 0.9, 1.1]:
    w, trace = 0.0, []
    for _ in range(4):
        g = 2 * (w - 3); w = w - lr * g; trace.append(round(w, 4))
    print(f"lr={lr}: {trace}")

print("== 2) 전진 모드 자동미분: 이중수 ==")
class D:
    def __init__(s, v, d=0.0): s.v, s.d = v, d
    def __add__(s, o): o = o if isinstance(o, D) else D(o); return D(s.v + o.v, s.d + o.d)
    __radd__ = __add__
    def __mul__(s, o): o = o if isinstance(o, D) else D(o); return D(s.v * o.v, s.d * o.v + s.v * o.d)
    __rmul__ = __mul__
    def sin(s): return D(math.sin(s.v), math.cos(s.v) * s.d)
def Lf(a, b):
    d = a * b + a.sin(); return d * d
ra = Lf(D(2.0, 1.0), D(-3.0, 0.0)); rb = Lf(D(2.0, 0.0), D(-3.0, 1.0))
print(f"L={ra.v:.4f}  dL/da={ra.d:.4f} (패스1)  dL/db={rb.d:.4f} (패스2)")

print("== 3) 볼록 2차식 수렴: L=0.5*(x^2 + k*y^2), lr=1/k ==")
for k in [1, 10, 100]:
    p = torch.tensor([1.0, 1.0]); lr = 1.0 / k
    for t in range(1, 201):
        p = p - lr * torch.tensor([p[0], k * p[1]])
        if t in (10, 50, 200):
            L = 0.5 * (p[0]**2 + k * p[1]**2).item()
            print(f"k={k:3d} t={t:3d} 손실 {L:.3e}")

print("== 4) 안장점 L=x^2-y^2 근처 ==")
for y0 in [0.0, 1e-6]:
    x, y = 1.0, y0
    for t in range(40):
        x, y = x - 0.1 * 2 * x, y + 0.1 * 2 * y
    print(f"y0={y0:g}: 40스텝 후 x={x:.2e} y={y:.3e} L={x*x-y*y:.3e}")

print("== 5) 미니배치 기울기 잡음 (y=2x+잡음, w=0에서 기울기) ==")
g = torch.Generator().manual_seed(0)
N = 10000
X = torch.randn(N, generator=g); Y = 2 * X + 0.5 * torch.randn(N, generator=g)
full = (-2 * X * Y).mean().item()   # dL/dw at w=0, L=mean((wx-y)^2)
print(f"전체 기울기 {full:.4f}")
for B in [1, 10, 100, 1000]:
    gs = []
    for _ in range(2000):
        idx = torch.randint(0, N, (B,), generator=g)
        gs.append((-2 * X[idx] * Y[idx]).mean().item())
    t = torch.tensor(gs)
    print(f"B={B:5d} 평균 {t.mean():.4f} 표준편차 {t.std():.4f}")

print("== 6) 백트래킹 선 탐색(Armijo) on L=0.5x^2+5y^2 ==")
f = lambda p: 0.5 * p[0]**2 + 5 * p[1]**2
gf = lambda p: torch.tensor([p[0], 10 * p[1]])
p = torch.tensor([-1.5, 1.8]); evals = 0
for t in range(30):
    gr = gf(p); lr = 1.0
    while True:
        evals += 1
        if f(p - lr * gr) <= f(p) - 0.5 * lr * (gr @ gr): break
        lr *= 0.5
    p = p - lr * gr
print(f"30스텝 후 손실 {f(p).item():.3e}, 함수 평가 {evals}회, 마지막 보폭 {lr}")

print("== 7) autograd 함정 ==")
w = torch.tensor(1.0, requires_grad=True)
for step in range(3):
    (w * 3).backward()
print("zero_grad 없이 3번 backward:", w.grad.item())
x = torch.tensor(2.0, requires_grad=True)
y = x**3
(gx,) = torch.autograd.grad(y, x, create_graph=True)
(gxx,) = torch.autograd.grad(gx, x)
print(f"x^3 at 2: 1차 {gx.item()}  2차 {gxx.item()}")
z = x * x.detach()
z.backward(); print("x*x.detach() 기울기:", x.grad.item())
a = torch.tensor([1.0, 2.0], requires_grad=True)
s = torch.sigmoid(a); s.mul_(2)
try:
    s.sum().backward(); print("in-place 통과")
except RuntimeError as e:
    print("in-place 오류:", str(e)[:70])
