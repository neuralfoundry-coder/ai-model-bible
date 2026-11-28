"""38장 확장 실습: RLHF의 수식을 숫자로 확인하는 장난감 (순수 PyTorch, CPU 1분 이내)
(1) 브래들리-테리 손실과 기울기  (2) PPO 클립 목적  (3) GAE 손계산 검증
(4) 장난감 언어 정책 RLHF: 프록시 보상(길이·느낌표 편향) vs 골드 보상, β에 따른 과최적화
실행: python ppo_toy.py
"""
import math
import torch

torch.manual_seed(0)

print("(1) 브래들리-테리")
for rw, rl in ((1.2, 0.4), (0.4, 1.2), (3.0, -1.0)):
    p = 1 / (1 + math.exp(-(rw - rl)))
    print(f"  r_w={rw:+.1f} r_l={rl:+.1f}  P(w>l)={p:.3f}  loss={-math.log(p):.3f}  dL/dr_w={-(1 - p):+.3f}")

print("\n(2) PPO 클립 (ε=0.2)")
for A, rho in ((2.0, 1.5), (2.0, 0.9), (-1.0, 0.6), (-1.0, 1.3)):
    r = torch.tensor(rho, requires_grad=True)
    obj = torch.minimum(r * A, r.clamp(0.8, 1.2) * A)
    obj.backward()
    print(f"  A={A:+.1f} ρ={rho:.1f}  비클립 {rho*A:+.2f}  클립 {min(1.2, max(0.8, rho))*A:+.2f}  목적 {obj.item():+.2f}  d목적/dρ {r.grad.item():+.1f}")

print("\n(3) GAE (γ=1, λ=0.95): 토큰 4개, 마지막에 RM 점수 1.0, 토큰마다 KL 페널티")
rew = [-0.02, -0.05, -0.01, 1.0 - 0.03]
val = [0.50, 0.60, 0.55, 0.80]
gam, lam = 1.0, 0.95
adv, last = [0.0] * 4, 0.0
for t in reversed(range(4)):
    nv = val[t + 1] if t + 1 < 4 else 0.0
    delta = rew[t] + gam * nv - val[t]
    last = delta + gam * lam * last
    adv[t] = last
    print(f"  t={t} δ={delta:+.4f}  A={last:+.4f}")
print("  반환값(A+V):", " ".join(f"{a + v:.4f}" for a, v in zip(adv, val)))

print("\n(4) 장난감 RLHF: 어휘 {a,b,c,!,<eos>}, 최대 길이 8")
V, L = 5, 8
EOS, BANG = 4, 3


def gold(seq):   # 진짜 선호: 'a','b'가 번갈아 나오는 짧은 답(3~5 토큰)을 좋아함
    toks = [t for t in seq if t != EOS]
    alt = sum(1 for i in range(1, len(toks)) if {toks[i - 1], toks[i]} == {0, 1})
    return alt - 1.5 * abs(len(toks) - 4) - 1.0 * toks.count(BANG)


def proxy(seq):  # 보상 모델: 골드를 흉내 내지만 '!'와 길이를 좋아하는 편향
    toks = [t for t in seq if t != EOS]
    return gold(seq) + 1.5 * toks.count(BANG) + 1.0 * len(toks)


class Policy(torch.nn.Module):   # 위치별 독립 로짓(작은 표 형태 정책)
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(L, V))

    def dist(self):
        return torch.log_softmax(self.logits, -1)


def sample(pol, n):
    lp = pol.dist()
    seqs = torch.multinomial(lp.exp(), n, replacement=True).T  # [n, L]
    return seqs


def seq_logp(lp, seqs):  # EOS 이후 토큰은 무시
    mask = torch.ones_like(seqs, dtype=torch.float)
    for i, s in enumerate(seqs.tolist()):
        if EOS in s:
            mask[i, s.index(EOS) + 1:] = 0
    return (lp[torch.arange(L), seqs] * mask).sum(1), mask


ref = Policy()
with torch.no_grad():  # 참조 정책: 약간 학습된 SFT 흉내 (a,b 선호, EOS는 뒤쪽에서)
    ref.logits[:, 0] += 1.0; ref.logits[:, 1] += 1.0
    ref.logits[4:, EOS] += 1.5


def run(beta, steps=200, n=64, lr=0.03, eps=0.2, ppo_epochs=2, seed=0):
    torch.manual_seed(seed)
    pol = Policy(); pol.load_state_dict(ref.state_dict())
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    log = []
    for it in range(steps):
        with torch.no_grad():
            seqs = sample(pol, n)
            old_lp, mask = seq_logp(pol.dist(), seqs)
            ref_lp, _ = seq_logp(ref.dist(), seqs)
            r = torch.tensor([proxy(s) for s in seqs.tolist()])
            kl = old_lp - ref_lp                         # 시퀀스 단위 KL 추정
            score = r - beta * kl
            adv = score - score.mean()                   # 배치 평균 기준선
            adv = adv / (adv.std() + 1e-6)
        for _ in range(ppo_epochs):
            lp, _ = seq_logp(pol.dist(), seqs)
            ratio = (lp - old_lp).exp()
            loss = -torch.minimum(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if it % 25 == 0 or it == steps - 1:
            with torch.no_grad():
                ev = sample(pol, 2000)
                e_lp, _ = seq_logp(pol.dist(), ev)
                e_ref, _ = seq_logp(ref.dist(), ev)
                g = sum(gold(s) for s in ev.tolist()) / 2000
                p = sum(proxy(s) for s in ev.tolist()) / 2000
                k = (e_lp - e_ref).mean().item()
            log.append((it, p, g, k))
    return pol, log


for beta in (0.0, 0.1, 0.5, 2.0):
    pol, log = run(beta)
    print(f"  β={beta}")
    for it, p, g, k in log:
        print(f"    iter {it:3d}  프록시 {p:+.2f}  골드 {g:+.2f}  KL {k:5.2f}")
    with torch.no_grad():
        best = pol.dist().argmax(-1).tolist()
    s = "".join("abc!$"[t] for t in best)
    print(f"    위치별 최빈 토큰: {s}   ($=EOS)")
