"""61장 실습: 중첩(superposition) 장난감 데이터에서 희소 오토인코더(SAE) 학습.

- 진짜 특징 F=96개를 d=24차원 '활성 공간'에 무작위 방향으로 겹쳐 넣는다(중첩).
- 각 샘플에서 특징은 확률 p로만 켜진다(희소성).
- SAE(latent m=192)로 활성을 재구성하면서 L1 희소 페널티를 준다.
- 학습된 디코더 방향이 진짜 특징 방향을 얼마나 되찾았는지 코사인 유사도로 측정한다.
CPU 단일 스레드에서 수 분. 실행: python toy_sae.py
"""
import torch, torch.nn as nn, torch.nn.functional as Fn

torch.manual_seed(0)
torch.set_num_threads(1)   # 작은 행렬은 단일 스레드가 더 빠르다
F, d, m, p = 96, 24, 192, 0.03       # 특징 수, 활성 차원, SAE 잠재 수, 특징 켜질 확률
N_STEPS, B = 3000, 1024

# 진짜 특징 방향(단위 벡터) — 차원(24)보다 특징(96)이 많다 => 중첩
W_true = Fn.normalize(torch.randn(F, d), dim=1)

def sample(batch):
    on = (torch.rand(batch, F) < p).float()
    mag = torch.rand(batch, F) * on               # 켜진 특징의 세기 0~1
    return mag @ W_true, mag                      # 활성 x = Σ 세기·방향

class SAE(nn.Module):
    def __init__(s, d, m):
        super().__init__()
        s.enc = nn.Linear(d, m)
        s.dec = nn.Linear(m, d, bias=True)
    def forward(s, x):
        z = torch.relu(s.enc(x - s.dec.bias))     # 희소 코드
        return s.dec(z), z

def run(l1):
    torch.manual_seed(1)
    sae = SAE(d, m)
    opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
    for step in range(N_STEPS):
        x, _ = sample(B)
        xh, z = sae(x)
        # 디코더 열 노름으로 L1 가중 → 노름 키워 L1 회피하는 꼼수 차단
        dn = sae.dec.weight.norm(dim=0)
        loss = (xh - x).pow(2).sum(1).mean() + l1 * (z * dn).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x, mag = sample(20000)
        xh, z = sae(x)
        fvu = ((xh - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item()
        l0 = (z > 1e-6).float().sum(1).mean().item()
        dead = ((z > 1e-6).sum(0) == 0).sum().item()
        D = Fn.normalize(sae.dec.weight.T, dim=1)  # [m, d]
        cos = (W_true @ D.T)                        # [F, m]
        best = cos.max(1).values
        rec = (best > 0.9).float().mean().item()
    return dict(l1=l1, fvu=fvu, l0=l0, dead=dead, mean_best_cos=best.mean().item(),
                recovered=rec, sae=sae, best=best, cos=cos)

if __name__ == "__main__":
    x, mag = sample(20000)
    print(f"[데이터] 특징 {F}개 → {d}차원에 중첩, 샘플당 평균 켜진 특징 {(mag>0).float().sum(1).mean():.2f}개")
    # 기준선: 원래 뉴런 축(표준 기저)은 진짜 특징과 얼마나 닮았나?
    base = W_true.abs().max(1).values.mean().item()
    print(f"[기준선] 뉴런 축과 특징 방향의 평균 최대 |cos| = {base:.3f}  (다의미 뉴런)")
    print(f"{'L1':>6} {'FVU':>7} {'L0':>6} {'죽은잠재':>6} {'평균최대cos':>10} {'회복률(cos>0.9)':>14}")
    results = []
    for l1 in [0.0, 0.03, 0.1, 0.3]:
        r = run(l1); results.append(r)
        print(f"{l1:>6} {r['fvu']:>7.4f} {r['l0']:>6.2f} {r['dead']:>6d} {r['mean_best_cos']:>10.3f} {r['recovered']:>14.1%}")
    # 가장 균형 좋은 설정에서 '특징 하나'를 들여다보기
    r = max(results, key=lambda r: r["recovered"])
    f = 7
    j = r["cos"][f].argmax().item()
    with torch.no_grad():
        on = torch.zeros(4, F); on[1, f] = 1.0; on[2, f] = 0.5; on[3, (f + 1) % F] = 1.0
        _, z = r["sae"](on @ W_true)
    print(f"\n[특징 들여다보기] L1={r['l1']}: 진짜 특징 #{f} ↔ SAE 잠재 #{j} (cos={r['cos'][f, j]:.3f})")
    for name, row in zip(["아무것도 없음", f"특징{f} 세기1.0", f"특징{f} 세기0.5", f"다른 특징{(f+1)%F}"], z):
        print(f"  입력={name:<14} 잠재#{j} 활성={row[j].item():.3f}  켜진 잠재 수={(row>1e-6).sum().item()}")
