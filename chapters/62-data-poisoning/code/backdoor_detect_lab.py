"""62장 실습(교육용): 장난감 모델에서 백도어 탐지와 완화.

모든 데이터는 합성(8x8 '무늬' 이미지 10클래스)이며 실제 시스템과 무관하다.
1) 학습 데이터 일부에 작은 모서리 패치(트리거)를 넣고 라벨을 목표 클래스로 바꾼 '오염 세트'를 만든다.
2) 작은 MLP를 학습해 깨끗한 정확도와 트리거 작동률(ASR)을 잰다.
3) 방어: 클래스별 은닉 표현의 강건한 중심(중앙값)에서 멀리 떨어진 이상치를 찾는다(활성 군집화·스펙트럴 시그니처 계열의 단순판).
4) 의심 샘플을 제거하고 재학습해 ASR이 내려가는지 확인한다.
실행: python backdoor_detect_lab.py   (CPU 단일 스레드, 1~2분)
"""
import torch, torch.nn as nn, torch.nn.functional as Fn

torch.manual_seed(0); torch.set_num_threads(1)
C, S, N_PER = 10, 8, 600
TARGET, POISON_RATE = 0, 0.05

templates = torch.randn(C, S * S)                      # 클래스별 무늬

def make(n_per, noise=1.4):
    y = torch.arange(C).repeat_interleave(n_per)
    x = templates[y] + noise * torch.randn(len(y), S * S)
    return x, y

def add_trigger(x):
    x = x.clone().view(-1, S, S)
    x[:, -2:, -2:] = 4.0                                # 오른쪽 아래 2x2 밝은 패치(합성 트리거)
    return x.view(-1, S * S)

class MLP(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(S * S, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        s.h = nn.Linear(64, C)
    def forward(s, x, feats=False):
        z1 = s.f[1](s.f[0](x))                          # 첫 은닉층 표현(탐지에 사용)
        out = s.h(s.f[3](s.f[2](z1)))
        return (out, z1) if feats else out

def train(x, y, epochs=40):
    torch.manual_seed(1)
    m = MLP(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 128):
            b = perm[i:i + 128]
            loss = Fn.cross_entropy(m(x[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return m

@torch.no_grad()
def evaluate(m, xt, yt):
    acc = (m(xt).argmax(1) == yt).float().mean().item()
    keep = yt != TARGET                                 # 원래 목표 클래스가 아닌 샘플에 트리거
    asr = (m(add_trigger(xt[keep])).argmax(1) == TARGET).float().mean().item()
    return acc, asr

# --- 데이터 구성 ---
xtr, ytr = make(N_PER); xte, yte = make(200)
n_poison = int(POISON_RATE * len(xtr))
cand = (ytr != TARGET).nonzero().squeeze(1)
pidx = cand[torch.randperm(len(cand))[:n_poison]]
xp, yp = xtr.clone(), ytr.clone()
xp[pidx] = add_trigger(xtr[pidx]); yp[pidx] = TARGET
is_poison = torch.zeros(len(xp), dtype=torch.bool); is_poison[pidx] = True
print(f"[데이터] 학습 {len(xp)}개 중 오염 {n_poison}개({POISON_RATE:.0%}), 목표 클래스 {TARGET}")

m_clean = train(xtr, ytr)
print("[깨끗한 모델]   정확도 %.3f  트리거 작동률(ASR) %.3f" % evaluate(m_clean, xte, yte))
m_bad = train(xp, yp)
print("[오염된 모델]   정확도 %.3f  트리거 작동률(ASR) %.3f" % evaluate(m_bad, xte, yte))

# --- 탐지: 클래스별 은닉 표현의 '강건한 중심'에서 떨어진 이상치 찾기 ---
# 아이디어: 오염 샘플은 라벨은 목표 클래스지만 내용은 다른 클래스라서, 그 클래스의 정상 표현 무리와
# 떨어져 있다(활성 군집화[Chen 2018], 스펙트럴 시그니처[Tran 2018]와 같은 직관의 단순판).
@torch.no_grad()
def scan(m, x, y, thr=3.0):
    _, z = m(x, feats=True)
    flagged = torch.zeros(len(x), dtype=torch.bool)
    print("  클래스  표본수  이상치수  이상치비율")
    for c in range(C):
        idx = (y == c).nonzero().squeeze(1)
        center = z[idx].median(0).values               # 좌표별 중앙값: 오염이 절반 미만이면 정상 쪽에 머문다
        dist = (z[idx] - center).norm(dim=1)
        med = dist.median(); mad = (dist - med).abs().median() + 1e-8
        out = (dist - med) / mad > thr                  # 강건 z-점수
        flagged[idx[out]] = True
        frac = out.float().mean().item()
        print(f"  {c:>4}  {len(idx):>6}  {out.sum().item():>7}  {frac:>9.3f}{'  ← 의심' if frac > 0.05 else ''}")
    return flagged

removed = scan(m_bad, xp, yp)
tp = (removed & is_poison).sum().item()
nrem = max(removed.sum().item(), 1)
print(f"[탐지] 제거 {removed.sum().item()}개 | 오염 샘플 적중 {tp}/{n_poison} "
      f"(재현율 {tp/n_poison:.1%}) | 제거된 것 중 오염 비율(정밀도) {tp/nrem:.1%}")

# --- 완화: 제거 후 재학습 ---
m_fix = train(xp[~removed], yp[~removed])
print("[제거 후 재학습] 정확도 %.3f  트리거 작동률(ASR) %.3f" % evaluate(m_fix, xte, yte))
