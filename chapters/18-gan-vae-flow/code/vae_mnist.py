"""18장 실습 2: MNIST 서브셋에서 작은 VAE 학습, β에 따른 복원·KL 균형 비교 (CPU/MPS 수 분)."""
import os, time, torch, torch.nn as nn, torch.nn.functional as F, torchvision, torchvision.transforms as T
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
out_dir = os.path.join(os.environ.get('BUILDSPACE', '/tmp'), 'tmp/aibook-p3'); os.makedirs(out_dir, exist_ok=True)
ds = torchvision.datasets.MNIST(os.path.join(out_dir, 'data'), True, download=True, transform=T.ToTensor())
tr = torch.utils.data.Subset(ds, range(20000)); te = torch.utils.data.Subset(ds, range(50000, 52000))
Z = 16
class VAE(nn.Module):
    def __init__(s):
        super().__init__()
        s.enc = nn.Sequential(nn.Flatten(), nn.Linear(784, 400), nn.ReLU()); s.mu = nn.Linear(400, Z); s.lv = nn.Linear(400, Z)
        s.dec = nn.Sequential(nn.Linear(Z, 400), nn.ReLU(), nn.Linear(400, 784))
    def forward(s, x):
        h = s.enc(x); mu, lv = s.mu(h), s.lv(h)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)          # 재매개화 요령
        return s.dec(z), mu, lv
def losses(m, x):
    logits, mu, lv = m(x)
    rec = F.binary_cross_entropy_with_logits(logits, x.view(-1, 784), reduction='none').sum(1)   # -log p(x|z) (nats)
    kl_d = 0.5 * (mu.pow(2) + lv.exp() - lv - 1)                                                  # [B, Z] 차원별 KL
    return rec, kl_d
for beta in [0.0, 1.0, 4.0]:
    torch.manual_seed(0); m = VAE().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3); t0 = time.time()
    dl = torch.utils.data.DataLoader(tr, 128, shuffle=True)
    for ep in range(8):
        for x, _ in dl:
            x = x.to(dev); rec, kl_d = losses(m, x); loss = (rec + beta * kl_d.sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); R = K = 0; kd = torch.zeros(Z, device=dev); n = 0
    with torch.no_grad():
        for x, _ in torch.utils.data.DataLoader(te, 500):
            x = x.to(dev); rec, kl_d = losses(m, x); R += rec.sum().item(); K += kl_d.sum().item(); kd += kl_d.sum(0); n += x.size(0)
        active = int((kd / n > 0.1).sum().item())
        samp = torch.sigmoid(m.dec(torch.randn(64, Z, device=dev))).view(-1, 1, 28, 28)
        torchvision.utils.save_image(samp, os.path.join(out_dir, f'vae_beta{beta:g}.png'), nrow=8)
    print(f"β={beta:<3g} 복원 {R/n:6.1f}  KL {K/n:5.1f}  -ELBO {(R+K)/n:6.1f} nats  활성 잠재차원 {active:2d}/{Z}  ({time.time()-t0:.0f}s)")
print("샘플 저장:", out_dir)
