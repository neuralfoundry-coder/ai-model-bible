"""16장 실습 3: SimCLR식 InfoNCE(NT-Xent)를 합성 '이미지' 벡터로 학습한다. 라벨 없이 학습한 뒤
라벨로 최근접 이웃 정확도만 잰다. (1) 온도 tau, (2) '색 왜곡' 증강 유무가 표현을 어떻게 바꾸는지 본다. CPU 1분 내외."""
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(4)
C, D, N = 10, 32, 4000                     # 클래스 10개, 입력 32차원, 학습용 샘플 4000개
g = torch.Generator().manual_seed(0)
proto = torch.randn(C, D, generator=g) * 0.6      # 클래스 '모양'
color_dir = torch.randn(D, generator=g) * 3.0     # 모든 픽셀을 함께 밝게/어둡게 하는 '색' 방향
def make(n, seed):
    gg = torch.Generator().manual_seed(seed)
    y = torch.randint(0, C, (n,), generator=gg)
    x = proto[y] + 1.0 * torch.randn(n, D, generator=gg)         # 개체마다 다른 모양 잡음
    col = torch.randn(n, 1, generator=gg)                          # 사진마다 다른 '색감'
    return x, col, y
xtr, ctr, ytr = make(N, 1); xte, cte, yte = make(2000, 2)
def augment(x, col, color_jitter):
    keep = (torch.rand_like(x) > 0.25).float()                      # '자르기': 25% 차원을 가림
    c = torch.randn_like(col) if color_jitter else col              # 색 왜곡: 색감을 새로 뽑음
    return x * keep + c * color_dir + 0.3 * torch.randn_like(x)
def nt_xent(z1, z2, tau):
    z = F.normalize(torch.cat([z1, z2]), dim=1); n = z1.shape[0]
    sim = z @ z.T / tau; sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(sim, target)
def knn_acc(f_tr, f_te, k=5):
    s = F.normalize(f_te, dim=1) @ F.normalize(f_tr, dim=1).T
    idx = s.topk(k, dim=1).indices; pred = ytr[idx].mode(dim=1).values
    return (pred == yte).float().mean().item()
def align_uniform(f, col_aug=True):
    z1 = F.normalize(f(augment(xte, cte, True)), dim=1); z2 = F.normalize(f(augment(xte, cte, True)), dim=1)
    al = (z1 - z2).norm(dim=1).pow(2).mean().item()
    un = torch.pdist(z1[:1000]).pow(2).mul(-2).exp().mean().log().item()
    return al, un
def run(tau, color_jitter, steps=1500, B=256, seed=0):
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, 64))     # 인코더(표현 h)
    head = nn.Sequential(nn.ReLU(), nn.Linear(64, 32))                          # 투영 헤드(z)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), 3e-3)
    for s in range(steps):
        b = torch.randint(0, N, (B,)); x, c = xtr[b], ctr[b]
        loss = nt_xent(head(enc(augment(x, c, color_jitter))), head(enc(augment(x, c, color_jitter))), tau)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        h_acc = knn_acc(enc(xtr + ctr * color_dir), enc(xte + cte * color_dir))
        z_acc = knn_acc(head(enc(xtr + ctr * color_dir)), head(enc(xte + cte * color_dir)))
        al, un = align_uniform(lambda v: head(enc(v)))
    return loss.item(), h_acc, z_acc, al, un
with torch.no_grad():
    print(f"기준선: 원래 입력 그대로 5-NN 정확도 = {knn_acc(xtr + ctr*color_dir, xte + cte*color_dir):.3f}")
print("tau   색왜곡  마지막손실  5-NN(헤드 앞 h)  5-NN(헤드 뒤 z)  정렬↓   균일성↓")
for tau, cj in [(0.5, True), (0.1, True), (0.02, True), (0.1, False)]:
    l, ha, za, al, un = run(tau, cj)
    print(f"{tau:<5} {'예' if cj else '아니오':<5}  {l:8.3f}     {ha:.3f}           {za:.3f}          {al:.3f}  {un:+.3f}")
