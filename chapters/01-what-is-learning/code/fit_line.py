"""1장 실습: 직선 맞추기 — 데이터·모델·손실·최적화 4요소를 10줄로.
실행: python fit_line.py   (CPU, 1초 이내)"""
import torch

torch.manual_seed(0)
# ① 데이터: 공부 시간(x)과 점수(y). 진짜 규칙은 y = 8x + 30 에 잡음을 더한 것.
x = torch.linspace(0, 10, 50).unsqueeze(1)
y = 8 * x + 30 + torch.randn_like(x) * 4

# ② 모델: y_hat = w*x + b   (처음엔 아무것도 모른다: w=0, b=0)
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

for step in range(2001):
    y_hat = w * x + b                    # 예측
    loss = ((y_hat - y) ** 2).mean()     # ③ 손실: 평균제곱오차(MSE)
    loss.backward()                      # 기울기 계산
    with torch.no_grad():                # ④ 최적화: 경사하강법
        w -= 0.02 * w.grad
        b -= 0.02 * b.grad
        w.grad.zero_(); b.grad.zero_()
    if step in (0, 10, 100, 500, 1000, 2000):
        print(f"step {step:5d}  loss {loss.item():9.3f}  w {w.item():6.3f}  b {b.item():6.3f}")

print(f"공부 7시간 → 예상 점수 {(w * 7 + b).item():.1f}점")
