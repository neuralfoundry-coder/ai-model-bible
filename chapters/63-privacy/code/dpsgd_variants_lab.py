"""63장 확장 실습: DP-SGD 변형 실험 (합성 데이터, CPU).

A) 일반 SGD에 가중치 감쇠 + 조기 종료를 넣으면 멤버십 추론 AUC가 얼마나 줄어드는가? (확인 문제 4)
B) 같은 ε=3에서 클리핑 노름 C를 바꾸면 정확도가 어떻게 변하는가?
C) 소수 집단(전체의 5%, 다른 결정 경계)의 정확도는 DP에서 얼마나 더 손해를 보는가?
D) 카나리아 노출: 학습 집합에 '라벨을 뒤집은' 표식 샘플 20개를 넣고, 그 샘플의 손실 순위를 본다.
실행: python dpsgd_variants_lab.py
"""
import warnings; warnings.filterwarnings("ignore")
import torch, torch.nn as nn, torch.nn.functional as Fn
from torch.utils.data import TensorDataset, DataLoader
from opacus import PrivacyEngine

torch.set_num_threads(1); torch.manual_seed(0)
D, N = 20, 1000
w_major, w_minor = torch.randn(D), torch.randn(D)      # 다수/소수 집단의 서로 다른 결정 경계

def make(n, minor_frac=0.05, flip=0.15):
    x = torch.randn(n, D)
    g = (torch.rand(n) < minor_frac).long()            # 1 = 소수 집단
    w = torch.where(g[:, None] == 1, w_minor, w_major)
    y = (((x * w).sum(1) + 0.5 * torch.randn(n)) > 0).long()
    idx = torch.randperm(n)[: int(flip * n)]; y[idx] = 1 - y[idx]
    return x, y, g

x_in, y_in, g_in = make(N); x_out, y_out, _ = make(N); x_te, y_te, g_te = make(8000, flip=0.0)
# 카나리아: 멤버 집합 끝 50개를 서로 무관한 '고유 표식'으로 바꾼다(먼 무작위 위치, 경계 반대편 라벨).
# 공통 특징이 없으므로 규칙으로 일반화할 수 없고, 외워야만 손실이 낮아진다.
K = 50
can_x = 3 * torch.randn(K, D); can_y = 1 - ((can_x @ w_major) > 0).long()
ref_x = 3 * torch.randn(K, D); ref_y = 1 - ((ref_x @ w_major) > 0).long()   # 학습에 넣지 않은 대조 표식
x_in = torch.cat([x_in[:-K], can_x]); y_in = torch.cat([y_in[:-K], can_y]); g_in = torch.cat([g_in[:-K], torch.zeros(K, dtype=torch.long)])

def model():
    return nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2))

def auc(pos, neg):
    p, n = pos[:, None], neg[None, :]
    return ((p > n).float().mean() + 0.5 * (p == n).float().mean()).item()

@torch.no_grad()
def stats(m):
    m.eval()
    l_in = Fn.cross_entropy(m(x_in), y_in, reduction="none"); l_out = Fn.cross_entropy(m(x_out), y_out, reduction="none")
    pred = m(x_te).argmax(1)
    a_maj = (pred[g_te == 0] == y_te[g_te == 0]).float().mean().item()
    a_min = (pred[g_te == 1] == y_te[g_te == 1]).float().mean().item()
    l_can = Fn.cross_entropy(m(can_x), can_y, reduction="none"); l_ref = Fn.cross_entropy(m(ref_x), ref_y, reduction="none")
    return dict(auc=auc(-l_in, -l_out), maj=a_maj, minr=a_min, can=auc(-l_can, -l_ref))

def show(name, s):
    print(f"{name:<30} MIA AUC {s['auc']:.3f}  다수집단 {s['maj']:.3f}  소수집단 {s['minr']:.3f}  "
          f"격차 {s['maj']-s['minr']:+.3f}  카나리아 AUC {s['can']:.3f}")

BS = 100
loader = lambda: DataLoader(TensorDataset(x_in, y_in), batch_size=BS, shuffle=True)

def train_plain(epochs, wd=0.0):
    torch.manual_seed(1); m = model()
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=wd)
    for _ in range(epochs):
        m.train()
        for xb, yb in loader():
            opt.zero_grad(); Fn.cross_entropy(m(xb), yb).backward(); opt.step()
    return m

def train_dp(eps, C, epochs=60, lr=0.02):
    torch.manual_seed(1); m = model(); opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    pe = PrivacyEngine(accountant="rdp")
    m, opt, dl = pe.make_private_with_epsilon(module=m, optimizer=opt, data_loader=loader(),
        target_epsilon=eps, target_delta=1e-5, epochs=epochs, max_grad_norm=C)
    for _ in range(epochs):
        m.train()
        for xb, yb in dl:
            if len(xb) == 0: continue
            opt.zero_grad(); Fn.cross_entropy(m(xb), yb).backward(); opt.step()
    return m, opt.noise_multiplier, pe.get_epsilon(1e-5)

print("[A] 일반 학습의 정규화 변형")
show("일반 SGD 60에폭", stats(train_plain(60)))
show("일반 SGD 60에폭 + 가중치감쇠 5e-3", stats(train_plain(60, 5e-3)))
show("일반 SGD 5에폭(조기 종료)", stats(train_plain(5)))
print("\n[B] ε=3 고정, 클리핑 노름 C 변화 (학습률 0.02)")
for C in [0.1, 1.0, 10.0]:
    m, s, e = train_dp(3.0, C)
    show(f"DP-SGD C={C:<5} σ={s:.2f} ε={e:.2f}", stats(m))
print("\n[C·D] 같은 결과에서 소수집단 격차·카나리아 열(위 표의 오른쪽 세 열)을 읽는다")
