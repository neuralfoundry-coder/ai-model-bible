"""53장 확장 실습 2: 귀납 편향과 데이터 양. 같은 파라미터 규모의 미니 ViT와 미니 CNN을
MNIST 학습 데이터 크기(500/2,000/10,000장)를 바꿔 가며 학습하고 테스트 정확도를 비교한다. MPS 수 분.
"""
import torch, torch.nn as nn, torch.nn.functional as F, time
from torchvision import datasets, transforms
torch.manual_seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
root = "/Volumes/BuildSpace/tmp/aibook-data"
tf = transforms.ToTensor()
tr = datasets.MNIST(root, train=True, download=True, transform=tf)
te = datasets.MNIST(root, train=False, download=True, transform=tf)
Xte = torch.stack([te[i][0] for i in range(2000)]).to(dev); Yte = torch.tensor([te[i][1] for i in range(2000)]).to(dev)

class MiniViT(nn.Module):
    def __init__(s, P=7, D=64, L=4, H=4):
        super().__init__(); N = (28 // P) ** 2
        s.proj = nn.Conv2d(1, D, P, P); s.cls = nn.Parameter(torch.zeros(1, 1, D)); s.pos = nn.Parameter(torch.randn(1, N + 1, D) * .02)
        layer = nn.TransformerEncoderLayer(D, H, 4 * D, dropout=0.1, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L); s.ln = nn.LayerNorm(D); s.head = nn.Linear(D, 10)
    def forward(s, x):
        z = s.proj(x).flatten(2).transpose(1, 2)
        z = torch.cat([s.cls.expand(len(z), -1, -1), z], 1) + s.pos
        return s.head(s.ln(s.enc(z)[:, 0]))
class MiniCNN(nn.Module):
    def __init__(s, C=48):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(1, C, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(C, 2 * C, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(2 * C, 4 * C, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        s.head = nn.Linear(4 * C, 10)
    def forward(s, x): return s.head(s.f(x).flatten(1))

def run(model, n, steps=1500):
    g = torch.Generator().manual_seed(n); idx = torch.randperm(len(tr), generator=g)[:n]
    X = torch.stack([tr[i][0] for i in idx]).to(dev); Y = torch.tensor([tr[i][1] for i in idx]).to(dev)
    model = model.to(dev); opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
    for st in range(steps):
        b = torch.randint(0, n, (64,)); model.train()
        loss = F.cross_entropy(model(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): return (model(Xte).argmax(-1) == Yte).float().mean().item()

nv = sum(p.numel() for p in MiniViT().parameters()); nc = sum(p.numel() for p in MiniCNN().parameters())
print(f"파라미터: 미니 ViT {nv/1e3:.0f}K (패치 7x7 -> 16토큰+CLS), 미니 CNN {nc/1e3:.0f}K")
print("학습 장수   ViT 정확도   CNN 정확도")
t0 = time.time()
for n in [500, 2000, 10000]:
    torch.manual_seed(1); a = run(MiniViT(), n); torch.manual_seed(1); b = run(MiniCNN(), n)
    print(f"{n:8d}    {a:8.1%}    {b:8.1%}")
print(f"(테스트 2,000장, 각 1,500스텝, 소요 {time.time()-t0:.0f}초)")
