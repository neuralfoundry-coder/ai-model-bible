"""5장 확장 실습: 옵티마이저 실험실.
(A) 1차원 2차 함수에서 SGD vs 모멘텀 손계산 추적
(B) Adam 첫 세 걸음 손계산 (편향 보정 유무)
(C) 뉴턴-슐츠 다항식이 특잇값을 어떻게 바꾸는가
(D) 조건수 100인 2차 함수에서 목표 손실 도달 스텝 수
(E) L2(Adam) vs 분리 감쇠(AdamW): 기울기 크기에 따른 실제 감쇠량
(F) 학습률 스케줄 값 비교 (워밍업+코사인 vs WSD)
(G) 시드 5개로 MLP 레이스 반복(평균±표준편차)
CPU 수 분."""
import contextlib, io, math, os, sys, statistics, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):      # 기존 레이스 출력은 숨긴다
    import optimizer_race as R

# (A) f(x) = 0.5 * x^2, 기울기 = x
print("[A] f(x)=x^2/2, x0=1, lr=0.1  (SGD / 모멘텀 mu=0.9)")
xs, xm, v = 1.0, 1.0, 0.0
for t in range(1, 7):
    xs = xs - 0.1 * xs
    v = 0.9 * v + xm; xm = xm - 0.1 * v
    print(f"  t={t}  SGD x={xs:.4f}   모멘텀 v={v:.4f} x={xm:+.4f}")

# (B) Adam 첫 세 걸음
print("\n[B] Adam lr=0.1, b1=0.9, b2=0.999, 기울기 g = 0.5, -0.1, 0.4")
m = vv = 0.0; th_c = th_n = 0.0
for t, g in enumerate([0.5, -0.1, 0.4], 1):
    m = 0.9 * m + 0.1 * g; vv = 0.999 * vv + 0.001 * g * g
    mh, vh = m / (1 - 0.9**t), vv / (1 - 0.999**t)
    up_c = 0.1 * mh / (math.sqrt(vh) + 1e-8); up_n = 0.1 * m / (math.sqrt(vv) + 1e-8)
    th_c -= up_c; th_n -= up_n
    print(f"  t={t} m={m:.4f} v={vv:.6f} m^={mh:.4f} v^={vh:.4f}  "
          f"보정 걸음={up_c:+.4f}  무보정 걸음={up_n:+.4f}")

# (C) 뉴턴-슐츠 스칼라 추적과 행렬 예
print("\n[C] p(s)=3.4445s-4.7750s^3+2.0315s^5 반복")
for s0 in [0.01, 0.1, 0.5, 1.0]:
    s, seq = s0, []
    for _ in range(5):
        s = 3.4445 * s - 4.7750 * s**3 + 2.0315 * s**5; seq.append(f"{s:.3f}")
    print(f"  s0={s0:<5} -> " + " ".join(seq))
G = torch.tensor([[3.0, 0.0], [0.0, 0.3]]) @ torch.tensor([[0.6, -0.8], [0.8, 0.6]])
O = R.newton_schulz(G)
print("  G 특잇값", [round(x, 3) for x in torch.linalg.svdvals(G).tolist()],
      "-> NS(G) 특잇값", [round(x, 3) for x in torch.linalg.svdvals(O).tolist()])

# (D) 조건수 100 2차 함수
print("\n[D] f=0.5(100x^2+y^2), 출발 (1,1), 손실<1e-3 도달 스텝 (최대 2000)")
H = torch.tensor([100.0, 1.0])
def run(make):
    p = torch.tensor([1.0, 1.0], requires_grad=True); opt = make([p])
    for k in range(1, 2001):
        loss = 0.5 * (H * p**2).sum(); p.grad = None; loss.backward(); opt.step()
        if 0.5 * (H * p.detach()**2).sum() < 1e-3: return k
    return ">2000"
class Nesterov(R.SGD):
    @torch.no_grad()
    def step(s):
        for p, b in zip(s.ps, s.buf):
            b.mul_(s.mu).add_(p.grad); p.sub_(s.lr * (p.grad + s.mu * b))
for name, mk in {"SGD lr=0.019": lambda ps: R.SGD(ps, 0.019),
                 "Momentum lr=0.019 mu=0.9": lambda ps: R.SGD(ps, 0.019, momentum=0.9),
                 "Momentum 최적(lr=0.0331,mu=0.669)": lambda ps: R.SGD(ps, 4 / (10 + 1)**2, momentum=((10 - 1) / (10 + 1))**2),
                 "Nesterov lr=0.01 mu=0.9": lambda ps: Nesterov(ps, 0.01, momentum=0.9),
                 "Adam lr=0.05": lambda ps: R.AdamW(ps, 0.05)}.items():
    print(f"  {name:34s} {run(mk)}")

# (E) Adam+L2 vs AdamW
print("\n[E] 두 파라미터 w=1 고정, 손실 기울기 크기만 다름(1.0 vs 0.01), lam=0.1, 정상상태 근사 v~(g+lam*w)^2")
for g0 in [1.0, 0.01]:
    # Adam+L2: 업데이트 중 감쇠 성분 = lam*w / sqrt(v), v ~ (g0+lam*w)^2
    l2 = 0.1 * 1.0 / (g0 + 0.1)
    print(f"  |g|={g0:<5} Adam+L2 감쇠/lr ~ {l2:.3f}   AdamW 감쇠/lr = {0.1 * 1.0:.3f}")

# (F) 스케줄
print("\n[F] 총 1000스텝, 최대 lr 1.0, 워밍업 100, 코사인 최저 0.1 / WSD 감쇠 마지막 200스텝(선형)")
def cos(t): return t / 100 if t < 100 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (t - 100) / 900))
def wsd(t): return t / 100 if t < 100 else (1.0 if t < 800 else 1.0 - (t - 800) / 200)
for t in [50, 100, 300, 500, 800, 900, 1000]:
    print(f"  t={t:4d}  cosine {cos(t):.3f}   WSD {wsd(t):.3f}")
print(f"  면적(lr 합)  cosine {sum(cos(t) for t in range(1000)):.1f}   WSD {sum(wsd(t) for t in range(1000)):.1f}")

# (G) 다중 시드 레이스
print("\n[G] MLP 레이스 시드 5개(데이터 순서·초기화) — 600스텝 테스트 정확도 평균±표준편차")
F = torch.nn.functional
for name, mk in R.race.items():
    accs = []
    for seed in range(5):
        torch.manual_seed(100 + seed)
        model = torch.nn.Sequential(torch.nn.Linear(R.D, 128), torch.nn.ReLU(),
                                    torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, R.C))
        opt = mk(model.parameters()); g = torch.Generator().manual_seed(200 + seed)
        for step in range(600):
            idx = torch.randint(0, 3000, (64,), generator=g)
            loss = F.cross_entropy(model(R.Xtr[idx]), R.ytr[idx]); model.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            if isinstance(opt, R.ScheduleFreeAdamW):
                for p, x in zip(model.parameters(), opt.eval_params()): p.copy_(x)
            accs.append((model(R.Xte).argmax(1) == R.yte).float().mean().item())
    print(f"  {name:9s} {statistics.mean(accs):.3f} ± {statistics.stdev(accs):.3f}   min {min(accs):.3f} max {max(accs):.3f}")
