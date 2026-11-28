"""74장 실습: 파국적 망각(catastrophic forgetting)과 EWC·리플레이 비교.
합성 데이터 3개 과제(입력 공간을 무작위 순열로 섞은 'Permuted' 과제)를 차례로 학습한다.
CPU에서 1분 내외. GPU 불필요.
"""
import torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0)
D, C, N_TR, N_TE = 64, 10, 4000, 1000
# 기본 과제: 클래스별 가우시안 중심을 가진 합성 분류 데이터
centers = torch.randn(C, D) * 0.45
def make_base(n):
    y = torch.randint(0, C, (n,))
    x = centers[y] + torch.randn(n, D)
    return x, y
base_tr, base_te = make_base(N_TR), make_base(N_TE)
# 과제 t = 입력 특징을 순열 perm_t로 섞은 것 (과제 0은 항등)
perms = [torch.arange(D)] + [torch.randperm(D) for _ in range(2)]
def task(t, split):
    x, y = base_tr if split == "tr" else base_te
    return x[:, perms[t]], y

def mlp():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, C))

def acc(model, t):
    x, y = task(t, "te")
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()

def fisher_diag(model, t, n=1000):
    """경험적 피셔 정보의 대각: 로그우도 기울기 제곱의 평균."""
    x, y = task(t, "tr")
    fis = {k: torch.zeros_like(p) for k, p in model.named_parameters()}
    for i in range(n):
        model.zero_grad()
        F.cross_entropy(model(x[i:i+1]), y[i:i+1]).backward()
        for k, p in model.named_parameters():
            fis[k] += p.grad.detach() ** 2 / n
    return fis

def train(method, lam=200.0, epochs=10, replay_size=200):
    model = mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    anchors = []      # EWC: (피셔, 이전 파라미터)
    memory = []       # 리플레이 버퍼
    table = []
    for t in range(3):
        x, y = task(t, "tr")
        for ep in range(epochs):
            idx = torch.randperm(N_TR)
            for b in range(0, N_TR, 64):
                j = idx[b:b+64]
                xb, yb = x[j], y[j]
                if method == "replay" and memory:
                    mx = torch.cat([m[0] for m in memory]); my = torch.cat([m[1] for m in memory])
                    k = torch.randint(0, len(mx), (32,))
                    xb, yb = torch.cat([xb, mx[k]]), torch.cat([yb, my[k]])
                loss = F.cross_entropy(model(xb), yb)
                if method == "ewc":
                    for fis, old in anchors:
                        for k2, p in model.named_parameters():
                            loss = loss + lam / 2 * (fis[k2] * (p - old[k2]) ** 2).sum()
                opt.zero_grad(); loss.backward(); opt.step()
        if method == "ewc":
            anchors.append((fisher_diag(model, t),
                            {k: p.detach().clone() for k, p in model.named_parameters()}))
        if method == "replay":
            memory.append((x[:replay_size], y[:replay_size]))
        table.append([acc(model, s) for s in range(3)])
    return table

for method in ["naive", "ewc", "replay"]:
    tab = train(method)
    print(f"== {method} ==  (행: 과제 k까지 학습 후, 열: 과제 0/1/2 테스트 정확도)")
    for t, row in enumerate(tab):
        print(f"  after T{t}: " + "  ".join(f"{a*100:5.1f}%" if s <= t else "   -  " for s, a in enumerate(row)))
    final = tab[-1]
    print(f"  평균 정확도 {sum(final)/3*100:.1f}%, 과제0 망각 {(tab[0][0]-final[0])*100:.1f}%p\n")
