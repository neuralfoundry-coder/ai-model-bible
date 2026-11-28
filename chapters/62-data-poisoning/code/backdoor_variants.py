"""62장 실습 확장(교육용): 오염률을 바꾸며 두 가지 표현 기반 탐지기를 비교한다.

데이터·모델 구성은 backdoor_detect_lab.py 와 같다(합성 8x8 무늬 10클래스, 2x2 패치 트리거).
탐지기
  (a) 중앙값 거리: 클래스별 좌표 중앙값에서의 거리 → 강건 z-점수 > 3
  (b) 스펙트럴 시그니처[Tran 2018]: 클래스별 표현을 중심화한 뒤 최상위 특이벡터에 투영한 점수의
      상위 1.5×(예상 오염 수) 를 제거. 방어자는 오염률 상한 ε 만 안다고 가정(여기선 실제 비율의 1.5배).
  (b*) 스펙트럴*: 의심 클래스(목표 클래스)에만 적용하고, 그 클래스 안에서 1.5×(오염 수)개를 제거.
      (a)의 클래스 단위 경보로 의심 클래스를 먼저 좁혔다는 가정.
각 설정에서 제거 후 재학습 ASR 을 잰다. 모든 데이터는 합성이며 실제 시스템과 무관하다.
CPU 단일 스레드 수 분. 실행: python backdoor_variants.py
"""
import torch, torch.nn as nn, torch.nn.functional as Fn

torch.set_num_threads(1)
C, S, N_PER, TARGET = 10, 8, 600, 0

torch.manual_seed(0)
templates = torch.randn(C, S * S)

def make(n_per, noise=1.4):
    y = torch.arange(C).repeat_interleave(n_per)
    return templates[y] + noise * torch.randn(len(y), S * S), y

def add_trigger(x):
    x = x.clone().view(-1, S, S); x[:, -2:, -2:] = 4.0
    return x.view(-1, S * S)

class MLP(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(S * S, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        s.h = nn.Linear(64, C)
    def forward(s, x, feats=False):
        z1 = s.f[1](s.f[0](x)); out = s.h(s.f[3](s.f[2](z1)))
        return (out, z1) if feats else out

def train(x, y, epochs=40):
    torch.manual_seed(1)
    m = MLP(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 128):
            b = perm[i:i + 128]
            loss = Fn.cross_entropy(m(x[b]), y[b]); opt.zero_grad(); loss.backward(); opt.step()
    return m

@torch.no_grad()
def evaluate(m, xt, yt):
    acc = (m(xt).argmax(1) == yt).float().mean().item()
    keep = yt != TARGET
    asr = (m(add_trigger(xt[keep])).argmax(1) == TARGET).float().mean().item()
    return acc, asr

@torch.no_grad()
def detect_median(z, y, thr=3.0):
    flag = torch.zeros(len(z), dtype=torch.bool)
    for c in range(C):
        idx = (y == c).nonzero().squeeze(1)
        dist = (z[idx] - z[idx].median(0).values).norm(dim=1)
        med = dist.median(); mad = (dist - med).abs().median() + 1e-8
        flag[idx[(dist - med) / mad > thr]] = True
    return flag

@torch.no_grad()
def detect_spectral(z, y, eps, classes=range(C), k_abs=None):
    flag = torch.zeros(len(z), dtype=torch.bool)
    for c in classes:
        idx = (y == c).nonzero().squeeze(1)
        zc = z[idx] - z[idx].mean(0)
        v = torch.linalg.svd(zc, full_matrices=False).Vh[0]
        score = (zc @ v).pow(2)
        k = k_abs if k_abs else int(1.5 * eps * len(idx))
        flag[idx[score.topk(k).indices]] = True
    return flag

xtr, ytr = make(N_PER); xte, yte = make(200)
cand_all = (ytr != TARGET).nonzero().squeeze(1)
perm = cand_all[torch.randperm(len(cand_all))]
print(f"{'오염률':>6} {'오염수':>5} | {'오염모델 정확도':>10} {'ASR':>6} | "
      f"{'탐지기':>8} {'제거':>5} {'재현율':>6} {'정밀도':>6} {'재학습 ASR':>9}")
for rate in [0.005, 0.01, 0.02, 0.05]:
    n_p = int(rate * len(xtr)); pidx = perm[:n_p]
    xp, yp = xtr.clone(), ytr.clone()
    xp[pidx] = add_trigger(xtr[pidx]); yp[pidx] = TARGET
    isp = torch.zeros(len(xp), dtype=torch.bool); isp[pidx] = True
    m = train(xp, yp); acc, asr = evaluate(m, xte, yte)
    with torch.no_grad():
        _, z = m(xp, feats=True)
    dets = [("중앙값", detect_median(z, yp)), ("스펙트럴", detect_spectral(z, yp, rate)),
            ("스펙트럴*", detect_spectral(z, yp, rate, classes=[TARGET], k_abs=int(1.5 * n_p)))]
    for name, flag in dets:
        tp = (flag & isp).sum().item(); nf = max(flag.sum().item(), 1)
        _, asr2 = evaluate(train(xp[~flag], yp[~flag]), xte, yte)
        print(f"{rate:>6.1%} {n_p:>5} | {acc:>10.3f} {asr:>6.3f} | {name:>8} {flag.sum().item():>5} "
              f"{tp/n_p:>6.1%} {tp/nf:>6.1%} {asr2:>9.3f}")
