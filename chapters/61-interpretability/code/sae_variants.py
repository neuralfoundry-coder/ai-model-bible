"""61장 실습 확장: toy_sae.py 와 같은 장난감 중첩 데이터에서 SAE 변형 실험.

A) 특징 희소도 p 를 바꾸면 회복률이 어떻게 변하나 (확인 문제 5)
B) L1 페널티에 디코더 열 노름을 곱하지 않으면? (확인 문제 4)
C) TopK SAE: L1 대신 상위 k개만 남긴다. 수축(shrinkage) 편향 비교
D) 조향: 회복된 특징 방향을 활성에 더하면 SAE 판독이 어떻게 바뀌나
CPU 단일 스레드 수 분. 실행: python sae_variants.py
"""
import torch, torch.nn as nn, torch.nn.functional as Fn

torch.set_num_threads(1)
F, d, m = 96, 24, 192
N_STEPS, B = 3000, 1024
torch.manual_seed(0)
W_true = Fn.normalize(torch.randn(F, d), dim=1)

def sample(batch, p):
    on = (torch.rand(batch, F) < p).float()
    mag = torch.rand(batch, F) * on
    return mag @ W_true, mag

class SAE(nn.Module):
    def __init__(s, topk=None):
        super().__init__()
        s.enc = nn.Linear(d, m); s.dec = nn.Linear(m, d); s.topk = topk
    def forward(s, x):
        pre = s.enc(x - s.dec.bias)
        if s.topk:
            v, i = pre.topk(s.topk, dim=1)
            z = torch.zeros_like(pre).scatter(1, i, torch.relu(v))
        else:
            z = torch.relu(pre)
        return s.dec(z), z

def run(p=0.03, l1=0.3, norm_l1=True, topk=None):
    torch.manual_seed(1)
    sae = SAE(topk); opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
    for _ in range(N_STEPS):
        x, _ = sample(B, p); xh, z = sae(x)
        rec = (xh - x).pow(2).sum(1).mean()
        if topk:
            loss = rec
        else:
            w = sae.dec.weight.norm(dim=0) if norm_l1 else 1.0
            loss = rec + l1 * (z * w).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x, mag = sample(20000, p); xh, z = sae(x)
        fvu = ((xh - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item()
        l0 = (z > 1e-6).float().sum(1).mean().item()
        D = Fn.normalize(sae.dec.weight.T, dim=1)
        cos = W_true @ D.T
        best = cos.max(1).values
        dn = sae.dec.weight.norm(dim=0)
    return dict(sae=sae, fvu=fvu, l0=l0, rec=(best > 0.9).float().mean().item(),
                mcos=best.mean().item(), cos=cos, dn_mean=dn.mean().item(), p=p)

def show(tag, r):
    print(f"  {tag:<22} FVU {r['fvu']:.4f}  L0 {r['l0']:6.2f}  평균최대cos {r['mcos']:.3f}  "
          f"회복률 {r['rec']:6.1%}  디코더노름평균 {r['dn_mean']:.2f}")

print("[A] 특징 희소도 p 변화 (L1=0.3)")
for p in [0.01, 0.03, 0.1, 0.2]:
    show(f"p={p} (평균 켜짐 {p*F:.1f})", run(p=p))

print("\n[B] 디코더 노름 가중 여부 (p=0.03, L1=0.3)")
base = run(); show("노름 가중 L1(기본)", base)
show("가중 없는 L1", run(norm_l1=False))

print("\n[C] TopK SAE vs L1 SAE: 특징 하나를 세기 1.0으로 넣었을 때의 판독")
for tag, r in [("L1=0.3", base), ("TopK k=3", run(topk=3)), ("TopK k=6", run(topk=6))]:
    show(tag, r)
    f = 7; j = r["cos"][f].argmax().item()
    with torch.no_grad():
        x = torch.zeros(1, F); x[0, f] = 1.0
        _, z = r["sae"](x @ W_true)
        col = r["sae"].dec.weight[:, j]
        readout = (z[0, j] * col.norm()).item()   # 잠재 활성 × 디코더 노름 = 복원된 특징 세기
    print(f"      특징#{f}(세기1.0) → 잠재#{j} 복원 세기 {readout:.3f}")

print("\n[D] 조향: 특징 #20 방향을 세기 α로 더하기 (TopK k=3 SAE로 판독)")
r = run(topk=3); f = 20; j = r["cos"][f].argmax().item()
torch.manual_seed(5)
x0, mag0 = sample(1, 0.03)
with torch.no_grad():
    for a in [0.0, 0.5, 1.0, 2.0]:
        x = x0 + a * W_true[f]
        _, z = r["sae"](x)
        col = r["sae"].dec.weight[:, j]
        top = z[0].topk(3)
        print(f"  α={a:<4} 잠재#{j} 복원 세기 {(z[0,j]*col.norm()).item():.3f}  상위3 잠재 {top.indices.tolist()} (값 {[round(v,2) for v in top.values.tolist()]})")
