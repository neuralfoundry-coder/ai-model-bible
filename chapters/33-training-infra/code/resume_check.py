"""33장 실습 2: 중단 후 재개가 '아무 일 없었던 것처럼' 되는지 확인.
(A) 끊김 없이 40스텝, (B) 20스텝에서 전체 상태 저장 후 새 프로세스처럼 재개,
(C) 가중치만 저장하고 재개. 손실을 비교한다. CPU에서 수 초."""
import os, torch, torch.nn as nn
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

CK = os.path.join(os.environ.get("BUILDSPACE", "/tmp"), "tmp", "ch33_ckpt")
torch.manual_seed(0)
X = torch.randn(4096, 32); W = torch.randn(32, 1); Y = X @ W + 0.1*torch.randn(4096, 1)

def make():
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))
    o = torch.optim.AdamW(m.parameters(), lr=3e-3)
    s = torch.optim.lr_scheduler.LambdaLR(o, lambda k: min(1.0, (k+1)/10))  # 워밍업 10스텝
    return m, o, s

def batch(step, g):  # 데이터 순서는 (시드, 스텝)으로 결정
    idx = torch.randperm(4096, generator=g)[:64]
    return X[idx], Y[idx]

def run(m, o, s, g, start, end):
    out = []
    for step in range(start, end):
        x, y = batch(step, g)
        loss = nn.functional.mse_loss(m(x), y)
        o.zero_grad(); loss.backward(); o.step(); s.step()
        out.append(loss.item())
    return out

# A: 끊김 없음
m, o, s = make(); g = torch.Generator().manual_seed(42); torch.manual_seed(7)
A = run(m, o, s, g, 0, 40)

# B: 전체 상태 저장 후 재개
m, o, s = make(); g = torch.Generator().manual_seed(42); torch.manual_seed(7)
B1 = run(m, o, s, g, 0, 20)
msd, osd = get_state_dict(m, o)
state = {"model": msd, "optim": osd}
dcp.save(state, checkpoint_id=CK + "_full")
extra = {"sched": s.state_dict(), "data_rng": g.get_state(), "torch_rng": torch.get_rng_state(), "step": 20}
torch.save(extra, CK + "_extra.pt")
del m, o, s, g
m, o, s = make()  # '새 프로세스'
# 주의: 새 옵티마이저의 o.state_dict()는 모멘트가 비어 있어 DCP가 채울 자리가 없다.
# get_state_dict가 빈 상태를 미리 초기화한 '틀'을 만들어 준다.
msd, osd = get_state_dict(m, o)
state = {"model": msd, "optim": osd}
dcp.load(state, checkpoint_id=CK + "_full")
set_state_dict(m, o, model_state_dict=state["model"], optim_state_dict=state["optim"])
e = torch.load(CK + "_extra.pt")
s.load_state_dict(e["sched"]); g = torch.Generator(); g.set_state(e["data_rng"]); torch.set_rng_state(e["torch_rng"])
B = B1 + run(m, o, s, g, e["step"], 40)

# C: 가중치만 저장(옵티마이저·스케줄러·데이터 위치 없음)
m, o, s = make(); g = torch.Generator().manual_seed(42); torch.manual_seed(7)
C1 = run(m, o, s, g, 0, 20)
w = {k: v.clone() for k, v in m.state_dict().items()}
m, o, s = make(); m.load_state_dict(w); g = torch.Generator().manual_seed(42)
C = C1 + run(m, o, s, g, 20, 40)

print("step |  A(끊김없음) |  B(전체상태) |  C(가중치만)")
for k in (18, 19, 20, 21, 22, 25, 30, 39):
    print(f"{k:4d} | {A[k]:11.5f} | {B[k]:11.5f} | {C[k]:11.5f}")
print("max|A-B| =", max(abs(a-b) for a, b in zip(A, B)))
print("max|A-C| (20스텝 이후) =", max(abs(a-c) for a, c in zip(A[20:], C[20:])))
