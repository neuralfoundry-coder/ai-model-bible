"""18장 실습: MNIST 서브셋에서 DCGAN 학습 (CPU/MPS 수 분). 샘플 격자를 $BUILDSPACE/tmp 에 저장."""
import os, time, torch, torch.nn as nn, torchvision, torchvision.transforms as T
torch.manual_seed(0)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
out_dir = os.path.join(os.environ.get('BUILDSPACE', '/tmp'), 'tmp/aibook-p3'); os.makedirs(out_dir, exist_ok=True)
ds = torchvision.datasets.MNIST(os.path.join(out_dir, 'data'), True, download=True,
        transform=T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))]))
ds = torch.utils.data.Subset(ds, range(20000))
dl = torch.utils.data.DataLoader(ds, 128, shuffle=True, drop_last=True)
Z = 64
G = nn.Sequential(  # z[B,64,1,1] -> [B,1,28,28]
    nn.ConvTranspose2d(Z, 128, 7, 1, 0, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),   # 7x7
    nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),   # 14x14
    nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh()).to(dev)                                 # 28x28
D = nn.Sequential(
    nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2, True),                                    # 14
    nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True), # 7
    nn.Conv2d(128, 1, 7, 1, 0)).to(dev)                                                    # 1 (logit)
for m in list(G.modules()) + list(D.modules()):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)): nn.init.normal_(m.weight, 0, 0.02)
oG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999)); oD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss(); fixed = torch.randn(64, Z, 1, 1, device=dev); t0 = time.time()
print(f"G 파라미터 {sum(p.numel() for p in G.parameters())/1e3:.0f}K, D {sum(p.numel() for p in D.parameters())/1e3:.0f}K, 장치 {dev}")
for ep in range(5):
    sd = sg = sr = sf = 0; n = 0
    for x, _ in dl:
        x = x.to(dev); b = x.size(0); fake = G(torch.randn(b, Z, 1, 1, device=dev))
        # 감별사: 진짜는 1, 가짜는 0
        dr, df = D(x).view(-1), D(fake.detach()).view(-1)
        lD = bce(dr, torch.ones_like(dr)) + bce(df, torch.zeros_like(df)); oD.zero_grad(); lD.backward(); oD.step()
        # 위조범: 감별사가 1이라고 말하도록 (non-saturating loss)
        dg = D(fake).view(-1); lG = bce(dg, torch.ones_like(dg)); oG.zero_grad(); lG.backward(); oG.step()
        sd += lD.item(); sg += lG.item(); sr += torch.sigmoid(dr).mean().item(); sf += torch.sigmoid(df).mean().item(); n += 1
    print(f"epoch {ep+1}  D_loss {sd/n:.3f}  G_loss {sg/n:.3f}  D(진짜) {sr/n:.2f}  D(가짜) {sf/n:.2f}  ({time.time()-t0:.0f}s)")
    with torch.no_grad(): torchvision.utils.save_image(G(fixed) * 0.5 + 0.5, os.path.join(out_dir, f'dcgan_ep{ep+1}.png'), nrow=8)
print("샘플 저장:", out_dir)
