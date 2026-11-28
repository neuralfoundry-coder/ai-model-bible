"""3장 확장 실습: 온도·기울기·라벨 스무딩·포컬 손실·상호정보량·허프만·ECE·순/역방향 KL."""
import math, heapq
import torch
import torch.nn.functional as F

print("== 1. 온도에 따른 소프트맥스 ==")
z = torch.tensor([2.0, 1.0, 0.0])
for T in [0.5, 1.0, 2.0, 10.0]:
    q = F.softmax(z / T, -1)
    H = -(q * q.log()).sum().item()
    print(f"T={T:<4} q={[round(v,3) for v in q.tolist()]}  엔트로피={H:.3f} nat")

print("== 2. CE 기울기 = q - y ==")
z = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
loss = F.cross_entropy(z, torch.tensor([1]))
loss.backward()
q = F.softmax(z.detach(), -1)
print(f"손실={loss.item():.4f}  autograd={[round(v,4) for v in z.grad[0].tolist()]}  q-y={[round(v,4) for v in (q[0]-torch.tensor([0.,1.,0.])).tolist()]}")

print("== 3. 라벨 스무딩 ==")
for zc in [2.0, 5.0, 10.0, 20.0]:
    logits = torch.tensor([[zc, 0.0, 0.0, 0.0]]); t = torch.tensor([0])
    print(f"정답 로짓 {zc:>4}: 일반 CE={F.cross_entropy(logits,t).item():.4f}  스무딩0.1 CE={F.cross_entropy(logits,t,label_smoothing=0.1).item():.4f}")

print("== 4. 포컬 손실 (γ=2) ==")
for pt in [0.9, 0.6, 0.1]:
    ce = -math.log(pt); fl = (1-pt)**2 * ce
    print(f"p_t={pt}: CE={ce:.4f}  focal={fl:.4f}  비율={fl/ce:.3f}")

print("== 5. 상호정보량 (날씨 × 우산) ==")
joint = torch.tensor([[0.25, 0.05],   # 비: 우산O, 우산X
                      [0.10, 0.60]])  # 맑음
def H(p): p = p[p > 0]; return -(p * p.log2()).sum().item()
Hx, Hy, Hxy = H(joint.sum(1)), H(joint.sum(0)), H(joint.flatten())
print(f"H(날씨)={Hx:.3f}  H(우산)={Hy:.3f}  H(날씨,우산)={Hxy:.3f}  H(날씨|우산)={Hxy-Hy:.3f}  I={Hx+Hy-Hxy:.3f} bit")

print("== 6. 허프만 부호 ==")
probs = {"A": 0.5, "B": 0.25, "C": 0.125, "D": 0.125}
probs2 = {"가": 0.4, "나": 0.3, "다": 0.2, "라": 0.1}
for P in [probs, probs2]:
    heap = [(p, i, {s: ""}) for i, (s, p) in enumerate(P.items())]; heapq.heapify(heap); k = len(heap)
    while len(heap) > 1:
        p1, _, c1 = heapq.heappop(heap); p2, _, c2 = heapq.heappop(heap)
        m = {s: "0"+c for s, c in c1.items()}; m.update({s: "1"+c for s, c in c2.items()})
        heapq.heappush(heap, (p1+p2, k, m)); k += 1
    code = heap[0][2]
    L = sum(P[s]*len(c) for s, c in code.items()); Hb = -sum(p*math.log2(p) for p in P.values())
    print(f"부호={dict(sorted(code.items()))}  평균길이={L:.3f}  엔트로피={Hb:.3f} bit")

print("== 7. 보정 오차 ECE (합성 데이터) ==")
g = torch.Generator().manual_seed(0)
N = 20000
true_p = torch.rand(N, generator=g) * 0.5 + 0.5          # 실제 정답 확률 0.5~1
correct = (torch.rand(N, generator=g) < true_p).float()
def ece(conf, corr, bins=10):
    e = 0.0
    for b in range(bins):
        lo, hi = 0.5 + b*0.05, 0.5 + (b+1)*0.05
        m = (conf >= lo) & (conf < hi) if b < bins-1 else (conf >= lo)
        if m.sum() > 0: e += m.float().mean().item() * abs(conf[m].mean().item() - corr[m].mean().item())
    return e
over = 0.5 + (true_p - 0.5) ** 0.5 * 0.5 ** 0.5           # 과신하도록 확신을 부풀림
print(f"정확도={correct.mean():.3f}  보정된 모델 ECE={ece(true_p, correct):.4f}  과신 모델 ECE={ece(over, correct):.4f}")
logit = torch.log(over/(1-over)).clamp(-20, 20)
best = min(((ece(torch.sigmoid(logit/T), correct), T) for T in [1.0,1.5,2.0,2.5,3.0,4.0]))
print(f"온도 조정 후 최적 T={best[1]}  ECE={best[0]:.4f}")

print("== 8. 순방향 vs 역방향 KL: 봉우리 둘에 가우시안 하나 맞추기 ==")
x = torch.linspace(-8, 8, 4001); dx = (x[1]-x[0]).item()
def npdf(x, m, s): return torch.exp(-0.5*((x-m)/s)**2) / (s*math.sqrt(2*math.pi))
p = 0.5*npdf(x, -3, 1) + 0.5*npdf(x, 3, 1)
for name, fwd in [("순방향 KL(p||q)", True), ("역방향 KL(q||p)", False)]:
    best = None
    for m in torch.linspace(-4, 4, 81):
        for s in torch.linspace(0.5, 4.5, 81):
            q = npdf(x, m.item(), s.item()) + 1e-300
            a, b = (p, q) if fwd else (q, p + 1e-300)
            kl = (a * (a/b).log()).nan_to_num().sum().item()*dx
            if best is None or kl < best[0]: best = (kl, m.item(), s.item())
    print(f"{name}: 최적 평균={best[1]:+.2f}  표준편차={best[2]:.2f}  KL={best[0]:.3f}")

print("== 9. 대수의 법칙: 표본 평균 손실이 참값에 다가간다 ==")
g = torch.Generator().manual_seed(1)
p_true = torch.tensor([0.7, 0.2, 0.1]); q_model = torch.tensor([0.5, 0.3, 0.2])
exact = -(p_true * q_model.log()).sum().item()
for n in [10, 100, 1000, 100000]:
    s = torch.multinomial(p_true, n, replacement=True, generator=g)
    print(f"n={n:>6}: 표본 평균 CE={-q_model.log()[s].mean().item():.4f}  (참값 {exact:.4f})")

print("== 10. 두 모델 비교: 부트스트랩 신뢰구간 ==")
g = torch.Generator().manual_seed(2)
n = 200
a = (torch.rand(n, generator=g) < 0.81).float()
b = torch.where(torch.rand(n, generator=g) < 0.85, a, 1 - a)   # A와 대체로 같은 문제를 맞히는 B
print(f"A 정확도={a.mean():.3f}  B 정확도={b.mean():.3f}  차이={a.mean()-b.mean():+.3f}")
diffs = []
for _ in range(5000):
    idx = torch.randint(0, n, (n,), generator=g)
    diffs.append((a[idx].mean() - b[idx].mean()).item())
diffs.sort()
print(f"차이의 95% 부트스트랩 구간=[{diffs[124]:+.3f}, {diffs[4874]:+.3f}]")

print("== 11. 토큰당 손실 → 바이트당 비트(BPB) ==")
for name, loss, tok, byt in [("모델 X", 2.10, 1000, 4200), ("모델 Y", 2.40, 800, 4200)]:
    print(f"{name}: 토큰당 {loss} nat, 토큰 {tok}개/바이트 {byt}개 → BPB={loss*tok/byt/math.log(2):.3f}")
