"""63장 실습: Opacus DP-SGD와 멤버십 추론 방어 효과 측정 (합성 데이터).

1) 합성 표 데이터(20차원, 2클래스, 라벨 잡음 포함)를 학습/비학습(멤버/비멤버) 집합으로 나눈다.
2) 일반 SGD 모델과 DP-SGD 모델(ε = 1, 3, 8; δ = 1e-5)을 같은 구조로 학습한다.
3) 각 모델에 손실 임계값 기반 멤버십 추론[Yeom 2018]을 걸어 AUC를 잰다.
   AUC 0.5 = 공격자가 멤버를 전혀 구별 못 함(이상적), 1.0 = 완벽히 구별.
실행: pip install opacus  후  python dpsgd_opacus_lab.py   (CPU 단일 스레드, 수 분)
"""
import warnings; warnings.filterwarnings("ignore")
import torch, torch.nn as nn, torch.nn.functional as Fn
from torch.utils.data import TensorDataset, DataLoader
from opacus import PrivacyEngine

torch.set_num_threads(1); torch.manual_seed(0)
D, N = 20, 1000
w = torch.randn(D)
def make(n):
    x = torch.randn(n, D)
    y = ((x @ w + 0.5 * torch.randn(n)) > 0).long()
    flip = torch.randperm(n)[: int(0.15 * n)]        # 정확히 15% 라벨 잡음 → 암기해야만 맞출 수 있는 샘플
    y[flip] = 1 - y[flip]                            # (멤버/비멤버의 잡음 비율을 같게 맞춰 비교를 공정하게)
    return x, y
x_in, y_in = make(N)       # 멤버(학습에 사용)
x_out, y_out = make(N)     # 비멤버(같은 분포, 학습 미사용)
x_te, y_te = make(4000)    # 정확도 측정용

def model():
    return nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2))

def auc(pos, neg):
    """pos 점수가 neg보다 클 확률(=ROC AUC)."""
    p, n = pos[:, None], neg[None, :]                # 모든 쌍 비교, 동점은 0.5
    return ((p > n).float().mean() + 0.5 * (p == n).float().mean()).item()

@torch.no_grad()
def report(name, m, eps=None):
    m.eval()
    acc_tr = (m(x_in).argmax(1) == y_in).float().mean().item()
    acc_te = (m(x_te).argmax(1) == y_te).float().mean().item()
    l_in = Fn.cross_entropy(m(x_in), y_in, reduction="none")
    l_out = Fn.cross_entropy(m(x_out), y_out, reduction="none")
    a = auc(-l_in, -l_out)                           # 손실이 낮을수록 '멤버'라고 추정
    e = "∞" if eps is None else f"{eps:.2f}"
    print(f"{name:<14} ε={e:>5}  학습정확도 {acc_tr:.3f}  테스트정확도 {acc_te:.3f}  "
          f"손실(멤버/비멤버) {l_in.mean():.3f}/{l_out.mean():.3f}  MIA AUC {a:.3f}")

EPOCHS, BS = 60, 100
loader = lambda: DataLoader(TensorDataset(x_in, y_in), batch_size=BS, shuffle=True)

# --- 일반 학습 ---
torch.manual_seed(1)
m = model(); opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
for _ in range(EPOCHS):
    for xb, yb in loader():
        opt.zero_grad(); Fn.cross_entropy(m(xb), yb).backward(); opt.step()
report("일반 SGD", m)

# --- DP-SGD ---
for target_eps in [8.0, 3.0, 1.0]:
    torch.manual_seed(1)
    m = model(); opt = torch.optim.SGD(m.parameters(), lr=0.02, momentum=0.9)   # 잡음이 크므로 작은 학습률
    pe = PrivacyEngine(accountant="rdp")
    m, opt, dl = pe.make_private_with_epsilon(
        module=m, optimizer=opt, data_loader=loader(),
        target_epsilon=target_eps, target_delta=1e-5, epochs=EPOCHS,
        max_grad_norm=1.0)                           # 샘플별 그래디언트 클리핑 C
    for _ in range(EPOCHS):
        m.train()
        for xb, yb in dl:
            if len(xb) == 0: continue                # 포아송 샘플링으로 빈 배치가 나올 수 있음
            opt.zero_grad(); Fn.cross_entropy(m(xb), yb).backward(); opt.step()
    print(f"  (잡음 배수 σ={opt.noise_multiplier:.2f}, 클리핑 C=1.0)")
    report("DP-SGD", m, pe.get_epsilon(1e-5))
