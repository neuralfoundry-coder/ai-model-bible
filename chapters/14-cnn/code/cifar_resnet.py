"""14장 실습: CIFAR-10 서브셋에서 평범한 CNN vs 소형 ResNet 비교.
CPU/MPS에서 수 분. 데이터(약 170MB)는 $BUILDSPACE/tmp 에 받는다."""
import os, time, torch, torch.nn as nn, torch.nn.functional as F
import torchvision, torchvision.transforms as T
torch.manual_seed(0)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
root = os.path.join(os.environ.get('BUILDSPACE', '/tmp'), 'tmp/aibook-p3/data')
norm = T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
tr = torchvision.datasets.CIFAR10(root, True, download=True,
        transform=T.Compose([T.RandomCrop(32, 4), T.RandomHorizontalFlip(), T.ToTensor(), norm]))
te = torchvision.datasets.CIFAR10(root, False, download=True, transform=T.Compose([T.ToTensor(), norm]))
# GPU 설정: 서브셋을 빼고(전체 50,000/10,000장) EP=30~50, Net(residual, n=9)(=56층)로 늘리면 ResNet 논문의 깊이 효과를 재현할 수 있다.
tr = torch.utils.data.Subset(tr, range(10000)); te = torch.utils.data.Subset(te, range(2000))
TL = torch.utils.data.DataLoader(tr, 128, shuffle=True); VL = torch.utils.data.DataLoader(te, 500)

class Block(nn.Module):
    def __init__(s, cin, cout, stride, residual):
        super().__init__(); s.res = residual
        s.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); s.b1 = nn.BatchNorm2d(cout)
        s.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(cout)
        s.sc = nn.Sequential()
        if stride != 1 or cin != cout:
            s.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(s, x):
        out = s.b2(s.c2(F.relu(s.b1(s.c1(x)))))
        return F.relu(out + s.sc(x) if s.res else out)
class Net(nn.Module):
    def __init__(s, residual, n=3):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        L, cin = [], 32
        for cout, stride in [(32, 1), (64, 2), (128, 2)]:
            for i in range(n): L.append(Block(cin, cout, stride if i == 0 else 1, residual)); cin = cout
        s.body = nn.Sequential(*L); s.fc = nn.Linear(128, 10)
    def forward(s, x): return s.fc(F.adaptive_avg_pool2d(s.body(s.stem(x)), 1).flatten(1))

def evaluate(m):
    m.eval(); ok = 0
    with torch.no_grad():
        for x, y in VL: ok += (m(x.to(dev)).argmax(1).cpu() == y).sum().item()
    return ok / len(te)
for residual in [False, True]:
    torch.manual_seed(0); m = Net(residual).to(dev)
    EP = 8; opt = torch.optim.SGD(m.parameters(), 0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=EP * len(TL))
    name = 'ResNet-20식(잔차)' if residual else '평범한 CNN(잔차 없음)'
    print(f"== {name}, 파라미터 {sum(p.numel() for p in m.parameters())/1e3:.0f}K, 장치 {dev}")
    t0 = time.time()
    for ep in range(EP):
        m.train(); tot = 0
        for x, y in TL:
            x, y = x.to(dev), y.to(dev); loss = F.cross_entropy(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        print(f"  epoch {ep+1}  train_loss {tot/len(TL):.3f}  test_acc {evaluate(m):.3f}  ({time.time()-t0:.0f}s)")
