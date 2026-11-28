"""64장 확장 실습: 공격 강도 점검, 전이 공격, 무작위 평활화 인증 (합성 8x8 이미지, CPU).

A) PGD 단계 수(1, 5, 20, 100)와 재시작 수에 따른 일반 모델 정확도 — 공격이 수렴했는지 점검(확인 문제 3)
B) ε=0.06으로 적대적 학습한 모델(확인 문제 4)
C) 전이 공격: 다른 시드로 학습한 '대리 모델'에서 만든 PGD 예제를 대상 모델에 보낸다
D) 무작위 평활화[Cohen 2019]: 가우스 잡음 학습 모델 + 몬테카를로 표본으로 L2 인증 반경 계산
실행: python robustness_variants_lab.py
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as Fn
from scipy.stats import norm, beta
from adversarial_training_lab import net, pgd, train, acc, xtr, ytr, xte, yte

torch.set_num_threads(1)
base = train(0.0)

print("[A] 일반 모델, ε=0.04: PGD 단계·재시작 수")
for steps in [1, 5, 20, 100]:
    print(f"  PGD-{steps:<3} 재시작 1  정확도 {acc(base, pgd(base, xte, yte, 0.04, steps=steps)):.3f}")
# 재시작 5회: 샘플별로 한 번이라도 깨지면 실패로 센다
ok = torch.ones(len(yte), dtype=torch.bool)
for r in range(5):
    torch.manual_seed(100 + r)
    xa = pgd(base, xte, yte, 0.04, steps=20)
    with torch.no_grad():
        ok &= base(xa).argmax(1) == yte
print(f"  PGD-20  재시작 5  정확도 {ok.float().mean():.3f}")

print("\n[B] PGD 적대적 학습 ε=0.06")
adv6 = train(0.06)
for eps in [0.0, 0.02, 0.04, 0.06]:
    print(f"  ε={eps:<5} PGD-20 정확도 {acc(adv6, pgd(adv6, xte, yte, eps, steps=20)):.3f}")

print("\n[C] 전이 공격 (ε=0.04, PGD-20)")
torch.manual_seed(7)
def train_seed(seed, epochs=30):
    torch.manual_seed(seed); m = net(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 128):
            b = perm[i:i+128]; loss = Fn.cross_entropy(m(xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
surrogate = train_seed(42)
xa_s = pgd(surrogate, xte, yte, 0.04, steps=20)
print(f"  대리 모델 자신(화이트박스)  {acc(surrogate, xa_s):.3f}")
print(f"  대상=일반 모델으로 전이     {acc(base, xa_s):.3f}   (깨끗함 {acc(base, xte):.3f})")
adv4 = train(0.04)
print(f"  대상=적대적 학습(ε=0.04)    {acc(adv4, xa_s):.3f}   (깨끗함 {acc(adv4, xte):.3f})")

print("\n[D] 무작위 평활화 인증 (σ=0.12 잡음 학습, n0=100 선택, n=1000 추정, α=0.001)")
SIG = 0.12
torch.manual_seed(3); sm = net(); opt = torch.optim.Adam(sm.parameters(), 1e-3)
for _ in range(30):
    perm = torch.randperm(len(xtr))
    for i in range(0, len(xtr), 128):
        b = perm[i:i+128]; xb = xtr[b] + SIG * torch.randn_like(xtr[b])
        loss = Fn.cross_entropy(sm(xb), ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
sm.eval()
@torch.no_grad()
def counts(x, n):
    c = torch.zeros(10, dtype=torch.long)
    for i in range(0, n, 500):
        k = min(500, n - i)
        c += torch.bincount(sm(x.expand(k, -1) + SIG * torch.randn(k, x.numel())).argmax(1), minlength=10)
    return c
radii, correct = [], []
torch.manual_seed(5)
for j in range(200):
    x = xte[j:j+1]
    cA = counts(x, 100).argmax().item()
    nA = counts(x, 1000)[cA].item()
    pA = beta.ppf(0.001, nA, 1000 - nA + 1) if nA > 0 else 0.0   # Clopper-Pearson 단측 하한
    if pA > 0.5:
        radii.append(SIG * norm.ppf(pA)); correct.append(cA == yte[j].item())
    else:
        radii.append(-1.0); correct.append(False)                  # 기권
r = torch.tensor(radii); c = torch.tensor(correct)
print(f"  기권 비율 {(r < 0).float().mean():.3f}, 인증 반경 중앙값(기권 제외) {r[r >= 0].median():.3f}")
for R in [0.0, 0.1, 0.2, 0.3]:
    print(f"  L2 반경 ≥ {R:.1f} 에서 인증된 정확도 {(c & (r >= R)).float().mean():.3f}")
print(f"  참고: 같은 L2 반경에 해당하는 L∞ 섭동 크기 = 반경/√64 (예: 0.2 → {0.2/math.sqrt(64):.3f})")
