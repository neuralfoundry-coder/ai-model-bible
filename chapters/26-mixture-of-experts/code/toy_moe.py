"""26장 실습: 작은 MoE 층을 만들고 '라우팅 붕괴'와 그 처방을 눈으로 본다.
과제: 8개 무리(cluster)에서 나온 입력마다 서로 다른 규칙으로 정답이 정해지는 합성 회귀.
비교: ① 균형 장치 없음  ② 보조 손실(Switch 방식)  ③ 보조 손실 없는 편향 조정(DeepSeek-V3 방식)
CPU에서 1분 내외. 실행: python toy_moe.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
D, E, K, CLUSTERS = 16, 8, 2, 8          # 입력 차원, 전문가 수, top-k, 데이터 무리 수

g = torch.Generator().manual_seed(0)
centers = torch.randn(CLUSTERS, D, generator=g) * 3
rules = torch.randn(CLUSTERS, D, D, generator=g) / D ** 0.5


def make_batch(n=256):
    c = torch.randint(0, CLUSTERS, (n,))
    x = centers[c] + torch.randn(n, D)
    y = torch.tanh(torch.einsum("nd,nde->ne", x, rules[c]))   # 무리마다 다른 규칙
    return x, y


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, 32), nn.GELU(), nn.Linear(32, D))

    def forward(self, x):
        return self.net(x)


class MoE(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.router = nn.Linear(D, E, bias=False)
        self.experts = nn.ModuleList(Expert() for _ in range(E))
        self.register_buffer("bias", torch.zeros(E))   # ③ 선택에만 쓰는 편향

    def forward(self, x):
        logits = self.router(x)                                   # [N, E] 전문가별 점수
        probs = logits.softmax(-1)
        choose = logits + (self.bias if self.mode == "bias" else 0)
        topi = choose.topk(K, dim=-1).indices                     # 상위 K명 선택
        topw = probs.gather(-1, topi)
        topw = topw / topw.sum(-1, keepdim=True)                  # 고른 전문가끼리 비율 재조정
        out = torch.zeros_like(x)
        for e in range(E):
            rows, slot = (topi == e).nonzero(as_tuple=True)
            if len(rows):
                out[rows] += topw[rows, slot, None] * self.experts[e](x[rows])
        # 부하 통계
        frac = torch.zeros(E).scatter_add_(0, topi.flatten(), torch.ones(topi.numel())) / topi.numel()
        aux = E * (frac * probs.mean(0)).sum()                    # Switch 보조 손실
        if self.mode == "bias" and self.training:                 # 많이 뽑힌 전문가는 편향↓, 적게 뽑힌 쪽은 ↑
            with torch.no_grad():
                self.bias += 0.01 * torch.sign(1.0 / E - frac)
        return out, aux, frac


def run(mode, steps=800):
    torch.manual_seed(1)
    m = MoE(mode)
    with torch.no_grad():                    # 일부러 0번 전문가를 선호하게 기울여 시작
        m.router.weight[0] += 1.5 * centers.mean(0) / centers.mean(0).norm()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    usage = torch.zeros(E)
    for s in range(steps):
        x, y = make_batch()
        out, aux, frac = m(x)
        loss = F.mse_loss(out, y)
        total = loss + (0.05 * aux if mode == "aux" else 0)
        opt.zero_grad()
        total.backward()
        opt.step()
        if s >= steps - 100:
            usage += frac / 100
    m.eval()
    with torch.no_grad():
        x, y = make_batch(4096)
        test = F.mse_loss(m(x)[0], y).item()
    return test, usage


if __name__ == "__main__":
    names = {"none": "① 균형 장치 없음      ", "aux": "② 보조 손실(Switch)   ", "bias": "③ 편향 조정(손실 없음)"}
    print(f"전문가 {E}명, 토큰마다 top-{K}. 이상적 사용률 = {1 / E:.3f} (각 {100 / E:.1f}%)\n")
    for mode in ("none", "aux", "bias"):
        test, usage = run(mode)
        bar = " ".join(f"{u * 100:4.1f}" for u in usage.tolist())
        print(f"{names[mode]} 테스트 MSE {test:.4f} | 최대 사용률 {usage.max() * 100:4.1f}% | "
              f"사용률(%) [{bar}]")
