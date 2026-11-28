"""75장 실습: 아날로그 인메모리 연산의 '잡음'과 '저정밀'이 정확도에 주는 영향 시뮬레이션.
디지털로 학습한 MLP를 (1) 가중치 프로그래밍 잡음, (2) 출력 ADC 양자화 조건에서 평가한다.
잡음 인지 학습(noise-aware training)이 강건성을 높이는지도 비교한다. CPU 1분 내외.
"""
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
D, C = 64, 10
centers = torch.randn(C, D) * 0.3
def data(n):
    y = torch.randint(0, C, (n,)); return centers[y] + torch.randn(n, D), y
xtr, ytr = data(8000); xte, yte = data(2000)

class NoisyMLP(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = nn.Linear(D, 128); s.l2 = nn.Linear(128, C)
    def lin(s, layer, x, w_noise, adc_bits):
        W = layer.weight
        if w_noise > 0:   # 셀 컨덕턴스 오차: 최대 가중치 대비 상대 가우시안 잡음
            W = W + torch.randn_like(W) * w_noise * W.abs().max()
        y = F.linear(x, W, layer.bias)
        if adc_bits:      # 열 전류를 ADC로 읽을 때의 균일 양자화
            m = y.abs().max().clamp_min(1e-8); q = 2 ** (adc_bits - 1) - 1
            y = torch.round(y / m * q) / q * m
        return y
    def forward(s, x, w_noise=0.0, adc_bits=None):
        h = F.relu(s.lin(s.l1, x, w_noise, adc_bits))
        return s.lin(s.l2, h, w_noise, adc_bits)

def train(train_noise):
    torch.manual_seed(1); m = NoisyMLP(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(15):
        for b in torch.randperm(8000).split(128):
            loss = F.cross_entropy(m(xtr[b], w_noise=train_noise), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return m

@torch.no_grad()
def evaluate(m, w_noise, adc_bits, trials=20):
    accs = [(m(xte, w_noise, adc_bits).argmax(1) == yte).float().mean().item() for _ in range(trials)]
    return sum(accs) / len(accs) * 100

models = {"일반 학습": train(0.0), "잡음 인지 학습(10%)": train(0.10)}
print("가중치 잡음(σ/|W|max) →", "   ".join(f"{s:>5.0%}" for s in [0, .05, .10, .20, .30]))
for name, m in models.items():
    print(f"{name:<14}", "  ".join(f"{evaluate(m, s, None):6.1f}%" for s in [0, .05, .10, .20, .30]))
print("\nADC 비트 수 →      ", "   ".join(f"{b:>4}b" for b in [8, 6, 4, 3, 2]))
for name, m in models.items():
    print(f"{name:<14}", "  ".join(f"{evaluate(m, 0, b, 1):6.1f}%" for b in [8, 6, 4, 3, 2]))
