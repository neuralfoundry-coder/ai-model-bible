"""58장 실습: 과학 AI의 두 원칙을 장난감으로 확인 (CPU 1~2분, 다운로드 없음)
(1) 대칭을 구조에 넣기: 원자 4개 클러스터의 레너드-존스 에너지를 '좌표 MLP' vs '거리 기반(회전 불변) 모델'로 학습.
    학습 데이터 양별 오차, 회전 시 에너지 변화, 자동 미분으로 얻은 힘의 회전 등변성 확인.
(2) 데이터 분할을 의심하기: 합성 '단백질 계열' 서열로 무작위 분할 vs 계열 분할 성능 비교.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
N_AT = 4
def lj(x):                                      # x: [B,4,3], 레너드-존스 에너지(ε=1, σ=1)
    d = torch.cdist(x, x); i, j = torch.triu_indices(N_AT, N_AT, 1)
    r = d[:, i, j]; return (4 * ((1 / r) ** 12 - (1 / r) ** 6)).sum(1)
def sample(n):
    out = []
    while sum(len(o) for o in out) < n:
        x = torch.randn(20 * n, N_AT, 3) * 0.9; d = torch.cdist(x, x)
        ok = ((d + torch.eye(N_AT) * 9).amin((1, 2)) > 0.95) & (d.amax((1, 2)) < 2.5)   # 너무 가깝거나 먼 배치 제외
        out.append(x[ok])
    x = torch.cat(out)[:n]; return x - x.mean(1, keepdim=True)        # 무게중심 원점(이동 불변은 미리 처리)
def rand_rot(n):
    q = torch.linalg.qr(torch.randn(n, 3, 3)).Q
    return q * torch.sign(torch.linalg.det(q))[:, None, None]
class CoordMLP(nn.Module):                     # 좌표를 그대로 넣음: 대칭을 데이터에서 배워야 함
    def __init__(s): super().__init__(); s.f = nn.Sequential(nn.Linear(3 * N_AT, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
    def forward(s, x): return s.f(x.flatten(1)).squeeze(-1)
class PairModel(nn.Module):                    # 원자쌍 거리만 사용: 회전·이동 불변이 구조로 보장
    def __init__(s): super().__init__(); s.g = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
    def forward(s, x):
        i, j = torch.triu_indices(N_AT, N_AT, 1); r = (x[:, i] - x[:, j]).norm(dim=-1, keepdim=True)
        return s.g(1 / r).sum((1, 2))
Xte = sample(2000); Ete = lj(Xte)
mu, sd = Ete.mean(), Ete.std()
def train(model, n, steps=3000):
    X = sample(n); E = (lj(X) - mu) / sd; opt = torch.optim.Adam(model.parameters(), 2e-3)
    for _ in range(steps):
        i = torch.randint(0, n, (min(n, 256),)); loss = F.mse_loss(model(X[i]), E[i]); opt.zero_grad(); loss.backward(); opt.step()
    return model
print(f"[레너드-존스] 테스트 2,000개, 에너지 표준편차 {sd:.3f}")
print(" 학습수   좌표MLP 오차(RMSE/σ)   거리모델 오차   좌표MLP 회전 시 에너지 변화   거리모델 회전 시 변화")
R = rand_rot(len(Xte)); XteR = Xte @ R
for n in [100, 1000, 10000]:
    torch.manual_seed(1); a = train(CoordMLP(), n); torch.manual_seed(1); b = train(PairModel(), n)
    with torch.no_grad():
        ea, eb = a(Xte) * sd + mu, b(Xte) * sd + mu
        ra = ((ea - Ete).pow(2).mean().sqrt() / sd).item(); rb = ((eb - Ete).pow(2).mean().sqrt() / sd).item()
        da = ((a(XteR) - a(Xte)).abs().mean()).item(); db = ((b(XteR) - b(Xte)).abs().mean()).item()
    print(f"{n:6d}      {ra:7.3f}               {rb:7.3f}            {da:9.4f}                {db:9.2e}")
# 힘 = -dE/dx (자동 미분), 회전 등변성: F(Rx) = F(x) R
x = Xte[:200].clone().requires_grad_(True); xr = (Xte[:200] @ R[:200]).clone().requires_grad_(True)
def force(m, z): e = m(z).sum(); return -torch.autograd.grad(e, z)[0]
for name, m in [("좌표MLP", a), ("거리모델", b)]:
    fx, fr = force(m, x), force(m, xr)
    err = (fr - fx @ R[:200]).norm(dim=-1).mean() / fx.norm(dim=-1).mean()
    print(f"[힘 등변성] {name}: |F(Rx) - F(x)R| / |F| = {err.item():.2e}")
# ---- (2) 데이터 분할 ----
torch.manual_seed(0)
A = 20; L = 60; fam, seqs, ys = [], [], []
for f in range(40):
    root = torch.randint(0, A, (L,)); prop = torch.randn(1).item()
    for k in range(25):
        s = root.clone(); m = torch.rand(L) < 0.15; s[m] = torch.randint(0, A, (int(m.sum()),))
        seqs.append(s); fam.append(f); ys.append(prop + 0.1 * torch.randn(1).item())
S = F.one_hot(torch.stack(seqs), A).float().flatten(1); y = torch.tensor(ys); fam = torch.tensor(fam)
def knn_eval(tr, te, k=5):
    d = torch.cdist(S[te], S[tr]); nn_idx = d.topk(k, largest=False).indices
    pred = y[tr][nn_idx].mean(1); return (pred - y[te]).pow(2).mean().sqrt().item()
perm = torch.randperm(len(y)); te_r, tr_r = perm[:200], perm[200:]
te_fams = torch.arange(40)[torch.randperm(40)[:8]]; te_f = torch.isin(fam, te_fams); 
print(f"\n[데이터 분할] 서열 1,000개(40계열 x 25변이체), 성질 표준편차 {y.std():.3f}, k-최근접 이웃 예측")
print(f"  무작위 분할: 테스트 RMSE {knn_eval(tr_r, te_r):.3f}  (테스트 서열의 친척이 학습에 있음)")
print(f"  계열 분할  : 테스트 RMSE {knn_eval(torch.where(~te_f)[0], torch.where(te_f)[0]):.3f}  (처음 보는 계열)")
print(f"  평균값만 예측하는 기준선: {(y - y.mean()).pow(2).mean().sqrt():.3f}")
