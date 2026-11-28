"""13장 '직접 해 보기' 해답: micrograd Value에 relu·exp를 추가하고 PyTorch와 대조한다.
실행: python micrograd_extend.py  (원본 micrograd_mlp.py를 import하며 그 학습도 함께 돌아 CPU에서 1~3분, torch 필요)"""
import math, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):   # 원본 스크립트의 학습 출력은 숨긴다
    from micrograd_mlp import Value

def relu(self):
    out = Value(max(0.0, self.data), (self,), 'relu')
    def _backward(): self.grad += (out.data > 0) * out.grad      # 라우터: 양수일 때만 통과
    out._backward = _backward; return out
def exp(self):
    e = math.exp(self.data); out = Value(e, (self,), 'exp')
    def _backward(): self.grad += e * out.grad                    # (e^x)' = e^x
    out._backward = _backward; return out
Value.relu, Value.exp = relu, exp

# 식: f = relu(a*b + c) + exp(a) * c   (a는 갈래길: 두 곳에서 쓰임)
a, b, c = Value(1.5), Value(-2.0), Value(4.0)
f = (a * b + c).relu() + a.exp() * c; f.backward()
ta, tb, tc = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (1.5, -2.0, 4.0))
tf = torch.relu(ta * tb + tc) + torch.exp(ta) * tc; tf.backward()
print(f"micrograd: f={f.data:.6f} da={a.grad:.6f} db={b.grad:.6f} dc={c.grad:.6f}")
print(f"PyTorch  : f={tf.item():.6f} da={ta.grad.item():.6f} db={tb.grad.item():.6f} dc={tc.grad.item():.6f}")
# relu가 꺼진 경우(a*b+c < 0): b 기울기가 0이 되는지 확인
a, b, c = Value(1.5), Value(-2.0), Value(1.0)
f = (a * b + c).relu() + a.exp() * c; f.backward()
print(f"relu 꺼짐: a*b+c={1.5*-2+1:.1f}  db={b.grad:.6f}  da={a.grad:.6f} (= e^1.5*c = {math.exp(1.5):.6f})")
