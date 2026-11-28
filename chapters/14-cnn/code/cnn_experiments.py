"""14장 보강 실습: 손계산 검증 + 작은 실험 4개.
A. 출력 크기·파라미터 수 손계산 검증   B. 수용 영역 계산
C. 표준 vs 깊이별 분리 합성곱 비용     D. 이동 등변성(보폭 1 vs 보폭 2)
E. 깊은 망(합성곱 32층): 평범 vs 잔차 vs 잔차(덧셈 후 ReLU 없음), CIFAR-10 서브셋
CPU/MPS 수 분. 데이터는 $BUILDSPACE/tmp/aibook-p3/data (cifar_resnet.py와 공유)."""
import os, time, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
npar = lambda m: sum(p.numel() for p in m.parameters())

print("== A. 출력 크기·파라미터 수")
for (cin, cout, k, s, p, H) in [(3, 16, 5, 2, 2, 64), (3, 64, 3, 1, 1, 32), (3, 96, 11, 4, 2, 224), (64, 64, 3, 2, 1, 56)]:
    c = nn.Conv2d(cin, cout, k, s, p); y = c(torch.zeros(1, cin, H, H))
    hand = (H + 2 * p - k) // s + 1
    print(f"  Conv2d({cin},{cout},k={k},s={s},p={p}) on {H}x{H} -> {list(y.shape[1:])}  손계산 H'={hand}  파라미터 {npar(c):,} (=({cin}*{k}*{k}+1)*{cout})")

print("== B. 수용 영역 r_l = r_{l-1} + (k-1)*j_{l-1},  j_l = j_{l-1}*s")
def rf(layers):
    r, j = 1, 1
    for k, s in layers: r += (k - 1) * j; j *= s
    return r
print("  3x3 x3 (s=1)            :", rf([(3, 1)] * 3))
print("  7x7 x1                  :", rf([(7, 1)]))
print("  3x3,s2 -> 3x3 -> 3x3    :", rf([(3, 2), (3, 1), (3, 1)]))
print("  ResNet-20(CIFAR) 합성곱 :", rf([(3, 1)] + [(3, 1)] * 6 + [(3, 2)] + [(3, 1)] * 5 + [(3, 2)] + [(3, 1)] * 5))
C = 64
print(f"  파라미터(C={C}, 편향 제외): 3x3 세 층 {3*9*C*C:,} vs 7x7 한 층 {49*C*C:,}")

print("== C. 표준 vs 깊이별 분리 합성곱 (C_in=C_out=128, 3x3, 56x56)")
cin = cout = 128; H = 56; k = 3
std = nn.Conv2d(cin, cout, k, padding=1, bias=False)
dws = nn.Sequential(nn.Conv2d(cin, cin, k, padding=1, groups=cin, bias=False), nn.Conv2d(cin, cout, 1, bias=False))
mac_std = H * H * cout * cin * k * k; mac_dws = H * H * cin * k * k + H * H * cin * cout
print(f"  표준   파라미터 {npar(std):,}  곱셈-덧셈 {mac_std/1e6:.1f}M")
print(f"  분리형 파라미터 {npar(dws):,}  곱셈-덧셈 {mac_dws/1e6:.1f}M  -> {mac_std/mac_dws:.2f}배 절감 (이론 1/(1/C_out+1/k^2) = {1/(1/cout+1/k**2):.2f})")

print("== D. 이동 등변성: 입력을 1픽셀 오른쪽으로 옮겼을 때")
torch.manual_seed(1); x = torch.randn(1, 1, 32, 32); xs = torch.roll(x, 1, dims=3)
for s in [1, 2]:
    c = nn.Conv2d(1, 4, 3, s, 1, bias=False)
    with torch.no_grad():
        y, ys = c(x), c(xs)
        shift = 1 // s if s == 1 else 0
        a = torch.roll(y, 1, dims=3) if s == 1 else y
        err = (ys[..., 2:-2] - a[..., 2:-2]).abs().mean() / y.abs().mean()
        gp = (ys.mean((2, 3)) - y.mean((2, 3))).abs().max().item()
    print(f"  stride {s}: 특징 맵 상대 차이 {err:.3f}  (stride 1은 같은 이동으로 비교, stride 2는 그대로 비교)  전역평균 최대차 {gp:.4f}")

print("== E. 합성곱 32층(블록 n=5): 평범 / 잔차 / 잔차(덧셈 후 ReLU 제거)")
import torchvision, torchvision.transforms as T
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
root = os.path.join(os.environ.get('BUILDSPACE', '/tmp'), 'tmp/aibook-p3/data')
norm = T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
tr = torchvision.datasets.CIFAR10(root, True, download=True, transform=T.Compose([T.RandomCrop(32, 4), T.RandomHorizontalFlip(), T.ToTensor(), norm]))
te = torchvision.datasets.CIFAR10(root, False, download=True, transform=T.Compose([T.ToTensor(), norm]))
tr = torch.utils.data.Subset(tr, range(10000)); te = torch.utils.data.Subset(te, range(2000))
TL = torch.utils.data.DataLoader(tr, 128, shuffle=True); VL = torch.utils.data.DataLoader(te, 500)
class Block(nn.Module):
    def __init__(s, cin, cout, stride, mode):
        super().__init__(); s.mode = mode
        s.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); s.b1 = nn.BatchNorm2d(cout)
        s.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(cout)
        s.sc = nn.Sequential()
        if stride != 1 or cin != cout: s.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(s, x):
        out = s.b2(s.c2(F.relu(s.b1(s.c1(x)))))
        if s.mode == 'plain': return F.relu(out)
        if s.mode == 'res': return F.relu(out + s.sc(x))
        return out + s.sc(x)  # 'res_norelu'
class Net(nn.Module):
    def __init__(s, mode, n=5):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        L, cin = [], 16
        for cout, st in [(16, 1), (32, 2), (64, 2)]:
            for i in range(n): L.append(Block(cin, cout, st if i == 0 else 1, mode)); cin = cout
        s.body = nn.Sequential(*L); s.fc = nn.Linear(64, 10)
    def forward(s, x): return s.fc(F.adaptive_avg_pool2d(F.relu(s.body(s.stem(x))), 1).flatten(1))
def evaluate(m):
    m.eval(); ok = 0
    with torch.no_grad():
        for x, y in VL: ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item()
    return ok / len(te)
for mode in ['plain', 'res', 'res_norelu']:
    torch.manual_seed(0); m = Net(mode).to(dev); EP = 6
    opt = torch.optim.SGD(m.parameters(), 0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=EP * len(TL)); t0 = time.time()
    # 첫 배치에서 스템 합성곱 가중치 기울기 크기(입력 쪽까지 기울기가 얼마나 오는가)
    x, y = next(iter(TL)); m.train(); F.cross_entropy(m(x.to(dev)), y.to(dev)).backward()
    g = m.stem[0].weight.grad.norm().item(); opt.zero_grad()
    print(f"-- {mode}: 파라미터 {npar(m)/1e3:.0f}K, 초기 스템 기울기 노름 {g:.4f}")
    for ep in range(EP):
        m.train(); tot = 0
        for x, y in TL:
            x, y = x.to(dev), y.to(dev); loss = F.cross_entropy(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        if ep in (0, 2, EP - 1): print(f"   epoch {ep+1}  train_loss {tot/len(TL):.3f}  test_acc {evaluate(m):.3f}  ({time.time()-t0:.0f}s)")
