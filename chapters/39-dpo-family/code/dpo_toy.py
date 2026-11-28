"""39장 확장 실습: 직접 선호 최적화 손실들을 숫자로 확인하는 장난감 (순수 PyTorch, 수 초)
(1) DPO 손실 손계산 검증  (2) 결정적 선호에서 DPO vs IPO: 마진이 어디까지 가나
(3) 우도 변위(likelihood displacement) 재현과 SFT 항(RPO)으로 막기
(4) SimPO 길이 정규화 숫자 예
실행: python dpo_toy.py
"""
import math
import torch

print("(1) DPO 손실 손계산")
beta = 0.1
lp = dict(pw=-12.0, rw=-14.0, pl=-20.0, rl=-19.0)   # 정책/참조의 시퀀스 로그확률
rw_hat = beta * (lp["pw"] - lp["rw"]); rl_hat = beta * (lp["pl"] - lp["rl"])
m = rw_hat - rl_hat
print(f"  r̂_w={rw_hat:+.2f} r̂_l={rl_hat:+.2f} 마진={m:+.2f} 손실={-math.log(1/(1+math.exp(-m))):.4f} 가중치σ(-m)={1/(1+math.exp(m)):.4f}")

print("\n(2) 결정적 선호(같은 쌍을 항상 w>l): 정책 로짓 2개, 참조는 균등. IPO 목표 로그비차 1/(2τ)=5 (τ=0.1)")
for name in ("dpo", "ipo"):
    th = torch.zeros(2, requires_grad=True)
    opt = torch.optim.SGD([th], lr=1.0 if name == "dpo" else 0.02)   # IPO는 기울기가 커서 작은 lr
    ref = torch.log(torch.tensor([0.5, 0.5]))
    tau = 0.1
    for step in range(2001):
        lpz = torch.log_softmax(th, 0)
        h = (lpz[0] - ref[0]) - (lpz[1] - ref[1])        # 로그비 차이
        loss = -torch.nn.functional.logsigmoid(beta * h) if name == "dpo" else (h - 1 / (2 * tau)) ** 2
        opt.zero_grad(); loss.backward(); opt.step()
        if step in (0, 100, 500, 2000):
            p = torch.softmax(th, 0)[0].item()
            print(f"  {name} step {step:4d}  로그비차 {h.item():6.2f}  π(y_w)={p:.4f}  KL(π||ref)={(torch.softmax(th,0)*(torch.log_softmax(th,0)-ref)).sum().item():.3f}")

print("\n(3) 우도 변위: 답 5개가 2차원 특징을 공유하는 정책 logit_i = e_i·θ")
E = torch.tensor([[1.0, 0.15],    # 0 chosen
                  [1.0, -0.15],   # 1 rejected (chosen과 매우 비슷)
                  [0.0, 1.0],     # 2 엉뚱한 답 A
                  [-1.0, 0.0],    # 3 엉뚱한 답 B
                  [0.0, -1.0]])   # 4 엉뚱한 답 C
th0 = torch.tensor([1.5, 0.0])
ref_lp = torch.log_softmax(E @ th0, 0)
print("  참조 확률:", " ".join(f"{p:.3f}" for p in ref_lp.exp().tolist()))
for name, sft in (("DPO", 0.0), ("DPO+SFT(RPO, α=1)", 1.0)):
    th = th0.clone().requires_grad_(True)
    opt = torch.optim.SGD([th], lr=0.5)
    for step in range(301):
        lpz = torch.log_softmax(E @ th, 0)
        h = beta * ((lpz[0] - ref_lp[0]) - (lpz[1] - ref_lp[1]))
        loss = -torch.nn.functional.logsigmoid(h) - sft * lpz[0]
        opt.zero_grad(); loss.backward(); opt.step()
        if step in (0, 50, 300):
            p = torch.softmax(E @ th, 0).tolist()
            rc = beta * (math.log(p[0]) - ref_lp[0].item())
            print(f"  {name:18s} step {step:3d}  π=[" + " ".join(f"{x:.3f}" for x in p) + f"]  r_chosen {rc:+.3f}  마진 {h.item():+.3f}")

print("\n(4) SimPO 길이 정규화 (β=2.0, γ=0.5)")
for (lw, nw), (ll, nl) in (((-30.0, 30), (-12.0, 10)), ((-6.0, 6), (-24.0, 12))):
    dpo_like = lw - ll
    s = 2.0 * (lw / nw - ll / nl) - 0.5
    print(f"  chosen logp {lw} ({nw}토큰) vs rejected {ll} ({nl}토큰): 합 차이 {dpo_like:+.1f}  평균 차이 {lw/nw - ll/nl:+.2f}  SimPO 인자 {s:+.2f}  손실 {-math.log(1/(1+math.exp(-s))):.3f}")
