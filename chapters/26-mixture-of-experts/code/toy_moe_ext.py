"""26장 확장 실습 (toy_moe.py 의 도전 과제 ①~③)
 A. top-1(Switch) vs top-2: 균형 장치별 최대 사용률과 테스트 MSE
 B. 정원 계수(capacity factor)별로 '넘쳐서 버려지는' 배정 비율
 C. 데이터 무리(cluster)별로 어느 전문가가 1순위로 뽑히는가 — 전문화가 생기나?
CPU 수 분. 실행: cd $BUILDSPACE/tmp && python -I -u toy_moe_ext.py
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_moe as tm   # noqa: E402  (같은 폴더의 기본 실습: MoE 층, 합성 데이터)


def train(mode, k, steps=800):
    tm.K = k                                  # MoE.forward 가 모듈 전역 K 를 읽는다
    torch.manual_seed(1)
    m = tm.MoE(mode)
    with torch.no_grad():                     # 기본 실습과 같은 '기울인 시작'
        m.router.weight[0] += 1.5 * tm.centers.mean(0) / tm.centers.mean(0).norm()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(steps):
        x, y = tm.make_batch()
        out, aux, _ = m(x)
        loss = F.mse_loss(out, y) + (0.05 * aux if mode == "aux" else 0)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


@torch.no_grad()
def evaluate(m, k, n=4096):
    tm.K = k
    torch.manual_seed(123)
    c = torch.randint(0, tm.CLUSTERS, (n,))
    x = tm.centers[c] + torch.randn(n, tm.D)
    y = torch.tanh(torch.einsum("nd,nde->ne", x, tm.rules[c]))
    out, _, frac = m(x)
    logits = m.router(x) + (m.bias if m.mode == "bias" else 0)
    topi = logits.topk(k, -1).indices
    return F.mse_loss(out, y).item(), frac, topi, c


names = {"none": "균형 없음", "aux": "보조 손실", "bias": "편향 조정"}
models = {}
print("A. top-1 vs top-2 (전문가 8명, 이상적 사용률 = 토큰 배정의 12.5%)")
for k in (1, 2):
    for mode in ("none", "aux", "bias"):
        m = train(mode, k)
        mse, frac, topi, c = evaluate(m, k)
        models[(mode, k)] = (m, topi, c)
        print(f"   top-{k} {names[mode]}: 테스트 MSE {mse:.4f} | 최대 사용률 {frac.max() * 100:5.1f}% | "
              f"최소 {frac.min() * 100:5.1f}%")

print("\nB. 정원 초과로 버려지는 배정 비율 (토큰 4,096개 한 배치, top-2)")
for mode in ("none", "aux", "bias"):
    _, topi, _ = models[(mode, 2)]
    counts = torch.bincount(topi.flatten(), minlength=tm.E).float()
    row = []
    for cf in (1.0, 1.25, 2.0):
        cap = int(cf * topi.numel() / tm.E)
        dropped = (counts - cap).clamp(min=0).sum().item()
        row.append(f"계수 {cf:4.2f}(정원 {cap:4d}) {100 * dropped / topi.numel():5.1f}%")
    print(f"   {names[mode]}: " + " | ".join(row))

print("\nC. 무리별 1순위 전문가 분포 (편향 조정, top-2) — 각 행은 한 무리, 값은 %")
_, topi, c = models[("bias", 2)]
print("        " + " ".join(f"E{e:<4d}" for e in range(tm.E)))
for cl in range(tm.CLUSTERS):
    sel = topi[c == cl, 0]
    pct = torch.bincount(sel, minlength=tm.E).float() / len(sel) * 100
    print(f"   무리{cl} " + " ".join(f"{p:5.1f}" for p in pct.tolist()))
