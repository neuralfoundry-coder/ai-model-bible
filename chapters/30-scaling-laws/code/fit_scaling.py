"""30장 실습: 작은 트랜스포머를 직접 학습해 스케일링 법칙을 피팅한다 (CPU 약 5~15분).

데이터: 파이썬 표준 라이브러리 모듈들의 문서 문자열(docstring), 24장 nanoGPT와 같은 방식.
        파이썬 설치에 들어 있어 다운로드가 필요 없고(PSF 라이선스), 원고가 바뀌어도 결과가 바뀌지 않는다.
        단, 파이썬 버전이 다르면 docstring이 조금 달라지므로 실행 시 말뭉치 SHA-256을 출력한다.
실험:
  --exp size (기본)  폭만 다른 모델 6개를 같은 토큰 수만큼 학습 → L(N) = E + A/N^alpha 피팅
  --exp data         폭 d=64 고정, 학습 스텝(=토큰 수 D)만 바꿔 학습 → L(D) = E + B/D^beta 피팅
  --exp chin         (학습 없음) Chinchilla 접근법 3의 공개 계수로 예산별 최적 N, D 계산
결과는 $BUILDSPACE/tmp/ch30/<exp>.json 에 저장 → plot_scaling_svg.py 로 그림 30-1을 그린다.
"""
import argparse, hashlib, importlib, inspect, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import curve_fit

p = argparse.ArgumentParser(); p.add_argument("--exp", default="size", choices=["size", "data", "chin"])
args = p.parse_args()
OUT = os.path.join(os.environ.get("BUILDSPACE", "/tmp"), "tmp", "ch30"); os.makedirs(OUT, exist_ok=True)

def chinchilla():
    print("[Chinchilla 접근법 3의 공개 계수로 최적 배분 계산]")
    E0, A0, B0, al, be = 1.69, 406.4, 410.7, 0.34, 0.28
    G = (al * A0 / (be * B0)) ** (1 / (al + be))
    for C in (1e21, 5.76e23, 3.8e25):
        Nopt = G * (C / 6) ** (be / (al + be)); Dopt = (C / 6) / Nopt
        print(f"  C={C:.2e} FLOPs → N*={Nopt/1e9:7.1f}B, D*={Dopt/1e9:8.0f}B 토큰, D/N={Dopt/Nopt:5.1f}")
if args.exp == "chin":
    chinchilla(); raise SystemExit

# ── 1. 고정 말뭉치: 표준 라이브러리 docstring ──────────────────────────
MODULES = ["os", "re", "json", "csv", "math", "random", "string", "textwrap", "collections",
           "itertools", "functools", "pathlib", "datetime", "calendar", "statistics", "fractions",
           "decimal", "heapq", "bisect", "array", "queue", "threading", "subprocess", "shutil",
           "tempfile", "glob", "fnmatch", "logging", "argparse", "unittest", "doctest", "pdb",
           "inspect", "typing", "dataclasses", "enum", "abc", "copy", "pickle", "sqlite3",
           "zipfile", "tarfile", "gzip", "hashlib", "hmac", "secrets", "base64", "binascii",
           "struct", "codecs", "io", "socket", "selectors", "asyncio", "email", "http.client",
           "urllib.parse", "urllib.request", "xml.etree.ElementTree", "html", "difflib",
           "pprint", "reprlib", "operator", "contextlib", "weakref", "types", "traceback",
           "warnings", "timeit", "cProfile", "platform", "locale", "gettext", "uuid", "ipaddress",
           "configparser", "tomllib", "shlex", "sched", "signal", "mmap", "ast", "dis", "tokenize"]
docs = []
for name in MODULES:
    try: mod = importlib.import_module(name)
    except Exception: continue
    for obj in [mod] + [v for _, v in inspect.getmembers(mod) if inspect.isclass(v) or inspect.isfunction(v)]:
        d = inspect.getdoc(obj)
        if d and len(d) > 80 and d not in docs: docs.append(d)
text = "".join(c for c in "\n\n".join(docs) if c == "\n" or 32 <= ord(c) < 127)
raw = text.encode("utf-8")
torch.manual_seed(0); np.random.seed(0)
data = torch.tensor(list(raw), dtype=torch.long)
n = int(len(data) * 0.9); train, val = data[:n], data[n:]
print(f"말뭉치 {len(data):,} 바이트 (학습 {len(train):,} / 검증 {len(val):,}), "
      f"SHA-256 {hashlib.sha256(raw).hexdigest()[:12]}")
T, B = 64, 32
torch.set_num_threads(max(1, os.cpu_count() // 2))

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.att = nn.MultiheadAttention(d, h, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
    def forward(s, x, mask):
        y = s.ln1(x); x = x + s.att(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + s.mlp(s.ln2(x))

class LM(nn.Module):
    def __init__(s, d, L=2, h=4):
        super().__init__(); s.emb = nn.Embedding(256, d); s.pos = nn.Embedding(T, d)
        s.blocks = nn.ModuleList(Block(d, h) for _ in range(L)); s.ln = nn.LayerNorm(d); s.out = nn.Linear(d, 256)
    def forward(s, x):
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        h = s.emb(x) + s.pos(torch.arange(T))
        for b in s.blocks: h = b(h, mask)
        return s.out(s.ln(h))

def batch(src):
    i = torch.randint(0, len(src) - T - 1, (B,))
    return torch.stack([src[j:j+T] for j in i]), torch.stack([src[j+1:j+T+1] for j in i])

@torch.no_grad()
def evaluate(m):
    g = torch.Generator().manual_seed(1); losses = []
    for _ in range(20):
        i = torch.randint(0, len(val) - T - 1, (B,), generator=g)
        x = torch.stack([val[j:j+T] for j in i]); y = torch.stack([val[j+1:j+T+1] for j in i])
        losses.append(F.cross_entropy(m(x).view(-1, 256), y.view(-1)).item())
    return float(np.mean(losses))

def run(d, steps):
    torch.manual_seed(0)
    m = LM(d); N = sum(p.numel() for n_, p in m.named_parameters() if "emb" not in n_ and "pos" not in n_)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3 if d <= 64 else 2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]["lr"], total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        x, y = batch(train); loss = F.cross_entropy(m(x).view(-1, 256), y.view(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return N, evaluate(m)

f = lambda X, E, A, a: E + A * X ** (-a)
xs, Ls = [], []
if args.exp == "size":
    STEPS = 600
    for d in (16, 32, 48, 64, 96, 128):
        t0 = time.time(); N, L = run(d, STEPS); xs.append(N); Ls.append(L)
        print(f"d={d:4d}  비임베딩 파라미터 N={N:8,d}  검증 손실 {L:.4f} 나트/바이트  ({time.time()-t0:.0f}s)")
    name = "N"
else:
    for steps in (150, 300, 600, 1200, 2400):
        t0 = time.time(); N, L = run(64, steps); D = steps * B * T; xs.append(D); Ls.append(L)
        print(f"스텝 {steps:5d}  학습 토큰 D={D:10,d}  (N={N:,})  검증 손실 {L:.4f}  ({time.time()-t0:.0f}s)")
    name = "D"
# E는 0 이상, 가장 낮은 실측 손실 미만이어야 물리적으로 말이 된다(제약 없이 풀면 E가 음수로 발산할 수 있다).
lo, hi = [0.0, 0.0, 0.01], [min(Ls) - 1e-3, 1e6, 2.0]
(E, A, a), _ = curve_fit(f, np.array(xs, float), np.array(Ls), p0=(0.5, 10, 0.2), bounds=(lo, hi), maxfev=50000)
print(f"\n피팅: L({name}) = {E:.3f} + {A:.2f} / {name}^{a:.3f}")
if E < 1e-3: print("  주의: E가 하한 0에 붙었다 → 이 범위의 점들로는 '줄일 수 없는 손실'을 식별할 수 없다")
for x, L in zip(xs, Ls): print(f"  {name}={x:10,d}  실제 {L:.4f}  예측 {f(x,E,A,a):.4f}")
xe = 1e6 if name == "N" else 4 * xs[-1]
print(f"외삽: {name}={xe:,.0f} 이면 예측 손실 {f(xe,E,A,a):.3f}  (같은 말뭉치·설정 조건)")
la, _ = np.polyfit(np.log(xs), np.log(np.maximum(np.array(Ls) - E, 1e-9)), 1)
print(f"로그-로그 직선 기울기(L-E 대 {name}): {la:.3f}")
json.dump(dict(exp=args.exp, x=xs, L=Ls, E=E, A=A, a=a, xe=xe, nbytes=len(raw)),
          open(os.path.join(OUT, f"{args.exp}.json"), "w"))
if args.exp == "size": print(); chinchilla()
