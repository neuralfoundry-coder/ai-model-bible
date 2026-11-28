"""13장 실습: micrograd 스타일 자동미분 엔진과 MLP (순수 파이썬, 의존성 없음).
실행: python micrograd_mlp.py  (CPU 수 초)"""
import math, random
random.seed(0)

class Value:
    """스칼라 하나와 그 기울기를 담는 계산 그래프 노드."""
    def __init__(self, data, _children=(), _op=''):
        self.data, self.grad = data, 0.0
        self._backward = lambda: None
        self._prev, self._op = set(_children), _op
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        def _backward():                      # 덧셈: 기울기를 그대로 나눠 준다
            self.grad += out.grad; other.grad += out.grad
        out._backward = _backward; return out
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        def _backward():                      # 곱셈: 상대편 값을 곱해 보낸다
            self.grad += other.data * out.grad; other.grad += self.data * out.grad
        out._backward = _backward; return out
    def __pow__(self, k):
        out = Value(self.data ** k, (self,), f'**{k}')
        def _backward(): self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward; return out
    def tanh(self):
        t = math.tanh(self.data); out = Value(t, (self,), 'tanh')
        def _backward(): self.grad += (1 - t * t) * out.grad
        out._backward = _backward; return out
    def backward(self):
        topo, seen = [], set()
        def build(v):                          # 위상 정렬
            if v not in seen:
                seen.add(v); [build(c) for c in v._prev]; topo.append(v)
        build(self); self.grad = 1.0
        for v in reversed(topo): v._backward()  # 출력에서 입력 방향으로
    __radd__ = __add__; __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __sub__(self, o): return self + (-o)

class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]; self.b = Value(0.0)
    def __call__(self, x): return sum((wi * xi for wi, xi in zip(self.w, x)), self.b).tanh()
    def params(self): return self.w + [self.b]
class MLP:
    def __init__(self, sizes):
        self.layers = [[Neuron(sizes[i]) for _ in range(sizes[i + 1])] for i in range(len(sizes) - 1)]
    def __call__(self, x):
        for layer in self.layers: x = [n(x) for n in layer]
        return x[0] if len(x) == 1 else x
    def params(self): return [p for l in self.layers for n in l for p in n.params()]

# 1) 손으로 푼 예제와 비교: f = (a*b + c) 의 tanh
a, b, c = Value(2.0), Value(-3.0), Value(10.0)
f = (a * b + c).tanh(); f.backward()
print(f"[검산] f={f.data:.4f}  df/da={a.grad:.4f}  df/db={b.grad:.4f}  df/dc={c.grad:.4f}")
print(f"       해석해 df/da = (1-tanh^2(4))*b = {(1-math.tanh(4)**2)*-3:.4f}")

# 2) 수치 미분과 비교 (gradient check)
def numgrad(fn, x, h=1e-6): return (fn(x + h) - fn(x - h)) / (2 * h)
g_num = numgrad(lambda t: math.tanh(t * -3 + 10), 2.0)
print(f"[수치미분] df/da ~ {g_num:.4f}")

# 3) XOR 비슷한 2차원 분류: 두 개의 반달(moons)을 합성
def moons(n):
    X, y = [], []
    for i in range(n):
        t = math.pi * random.random()
        if i % 2 == 0: X.append([math.cos(t), math.sin(t)]); y.append(1.0)
        else: X.append([1 - math.cos(t), 0.5 - math.sin(t)]); y.append(-1.0)
        X[-1] = [X[-1][0] + random.gauss(0, 0.1), X[-1][1] + random.gauss(0, 0.1)]
    return X, y
X, Y = moons(100)
model = MLP([2, 16, 16, 1])
print(f"파라미터 수: {len(model.params())}")
for step in range(60):
    preds = [model(x) for x in X]
    loss = sum((p - y) ** 2 for p, y in zip(preds, Y)) * (1.0 / len(X))
    acc = sum((p.data > 0) == (y > 0) for p, y in zip(preds, Y)) / len(X)
    for p in model.params(): p.grad = 0.0
    loss.backward()
    lr = 0.5 if step < 40 else 0.1
    for p in model.params(): p.data -= lr * p.grad
    if step % 10 == 0 or step == 59: print(f"step {step:2d}  loss {loss.data:.4f}  acc {acc:.2f}")
