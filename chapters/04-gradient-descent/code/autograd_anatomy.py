"""4장 실습: autograd 해부 — 수치 미분, 손 미분, 자동미분 비교와 작은 역전파 엔진."""
import math
import torch

f = lambda x: x**3 - 3*x**2 + 2
df = lambda x: 3*x**2 - 6*x
x0 = 1.5
for h in [1e-1, 1e-3, 1e-5, 1e-8, 1e-12]:
    num = (f(x0 + h) - f(x0 - h)) / (2*h)
    print(f"h={h:.0e} 중앙차분 {num:.10f}  오차 {abs(num-df(x0)):.2e}")

x = torch.tensor(x0, requires_grad=True)
y = x**3 - 3*x**2 + 2; y.backward()
print("손 미분", df(x0), " autograd", x.grad.item())

# 계산 그래프 들여다보기
a = torch.tensor(2.0, requires_grad=True); b = torch.tensor(-3.0, requires_grad=True)
c = a * b; d = c + torch.sin(a); L = d**2
print("L.grad_fn:", L.grad_fn.name(), "->", L.grad_fn.next_functions[0][0].name())
L.backward()
print(f"dL/da={a.grad.item():.4f}  dL/db={b.grad.item():.4f}")

# 미니 역전파 엔진 (스칼라)
class V:
    def __init__(s, v, ch=(), op=""):
        s.v, s.g, s._ch, s._back, s.op = v, 0.0, ch, (lambda: None), op
    def __add__(s, o):
        o = o if isinstance(o, V) else V(o); out = V(s.v + o.v, (s, o), "+")
        def back(): s.g += out.g; o.g += out.g
        out._back = back; return out
    def __mul__(s, o):
        o = o if isinstance(o, V) else V(o); out = V(s.v * o.v, (s, o), "*")
        def back(): s.g += o.v * out.g; o.g += s.v * out.g
        out._back = back; return out
    def sin(s):
        out = V(math.sin(s.v), (s,), "sin")
        def back(): s.g += math.cos(s.v) * out.g
        out._back = back; return out
    def backward(s):
        order, seen = [], set()
        def topo(n):
            if n not in seen:
                seen.add(n); [topo(c) for c in n._ch]; order.append(n)
        topo(s); s.g = 1.0
        for n in reversed(order): n._back()
A, B = V(2.0), V(-3.0); D = A*B + A.sin(); Lm = D*D; Lm.backward()
print(f"미니 엔진 dL/da={A.g:.4f}  dL/db={B.g:.4f}")

# 2변수 경사하강: 학습률에 따른 거동
def run(lr, steps=30):
    p = torch.tensor([-1.5, 1.8], requires_grad=True)
    for _ in range(steps):
        loss = 0.5*p[0]**2 + 5*p[1]**2   # 길쭉한 그릇
        loss.backward()
        with torch.no_grad(): p -= lr*p.grad; p.grad.zero_()
    return (0.5*p[0]**2 + 5*p[1]**2).item()
for lr in [0.01, 0.1, 0.19, 0.21]:
    print(f"lr={lr}: 30스텝 후 손실 {run(lr):.3e}")
