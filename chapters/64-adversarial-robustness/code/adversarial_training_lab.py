"""64장 실습: FGSM/PGD 적대적 예제와 PGD 적대적 학습 (합성 8x8 이미지, CPU).

- 10클래스 합성 '무늬' 이미지(픽셀 값 범위 [0,1])를 만든다.
- 일반 학습 모델과 PGD 적대적 학습[Madry 2018] 모델을 비교한다.
- L∞ 예산 ε 별로 깨끗한 정확도 / FGSM 정확도 / PGD 정확도를 잰다.
실행: python adversarial_training_lab.py   (단일 스레드, 수 초~1분)
"""
import torch, torch.nn as nn, torch.nn.functional as Fn

torch.set_num_threads(1); torch.manual_seed(0)
C, S = 10, 8
templates = 0.4 + 0.2 * torch.rand(C, S * S)          # 클래스별 무늬(서로 비슷하게: 클래스 간 거리가 작다)

def make(n_per, noise=0.1):
    y = torch.arange(C).repeat_interleave(n_per)
    x = (templates[y] + noise * torch.randn(len(y), S * S)).clamp(0, 1)
    return x, y

xtr, ytr = make(500); xte, yte = make(200)

def net():
    return nn.Sequential(nn.Linear(S * S, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, C))

def fgsm(m, x, y, eps):
    x = x.clone().requires_grad_(True)
    Fn.cross_entropy(m(x), y).backward()
    return (x + eps * x.grad.sign()).clamp(0, 1).detach()

def pgd(m, x, y, eps, steps=10, alpha=None, rand_init=True):
    alpha = alpha or 2.5 * eps / steps
    xa = x + (torch.empty_like(x).uniform_(-eps, eps) if rand_init else 0)
    xa = xa.clamp(0, 1).detach()
    for _ in range(steps):
        xa.requires_grad_(True)
        g, = torch.autograd.grad(Fn.cross_entropy(m(xa), y), xa)
        xa = xa.detach() + alpha * g.sign()
        xa = (x + (xa - x).clamp(-eps, eps)).clamp(0, 1)  # ε-공 안으로 투영
    return xa.detach()

def train(adv_eps=0.0, epochs=30):
    torch.manual_seed(1)
    m = net(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 128):
            b = perm[i:i + 128]; xb, yb = xtr[b], ytr[b]
            if adv_eps > 0:
                m.eval(); xb = pgd(m, xb, yb, adv_eps, steps=7); m.train()
            loss = Fn.cross_entropy(m(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

def acc(m, x):
    with torch.no_grad():
        return (m(x).argmax(1) == yte).float().mean().item()

if __name__ == "__main__":
    models = {"일반 학습": train(0.0), "PGD 적대적 학습(ε=0.04)": train(0.04)}
    print(f"{'모델':<22} {'ε':>5} {'깨끗함':>7} {'FGSM':>7} {'PGD-20':>7}")
    for name, m in models.items():
        for eps in [0.0, 0.02, 0.04, 0.06]:
            a0 = acc(m, xte)
            a1 = acc(m, fgsm(m, xte, yte, eps))
            a2 = acc(m, pgd(m, xte, yte, eps, steps=20))
            print(f"{name:<22} {eps:>5} {a0:>7.3f} {a1:>7.3f} {a2:>7.3f}")
    # 섭동 크기 감 잡기: 한 이미지에서 픽셀당 최대 변화
    m = models["일반 학습"]
    xa = pgd(m, xte[:1], yte[:1], 0.04, steps=20)
    with torch.no_grad():
        p0 = Fn.softmax(m(xte[:1]), 1)[0]; p1 = Fn.softmax(m(xa), 1)[0]
    print(f"\n[예시] 정답 {yte[0].item()} | 원본 예측 {p0.argmax().item()} (확신 {p0.max():.3f}) → "
          f"적대 예측 {p1.argmax().item()} (확신 {p1.max():.3f}), 최대 픽셀 변화 {(xa - xte[:1]).abs().max():.3f}")
