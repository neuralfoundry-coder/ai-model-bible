"""24장 도전 과제 2의 한 가지 답: nanogpt.py 의 블록을 '현대식'으로 바꾼 판

바뀐 점 (나머지 — 데이터, 학습 루프, 하이퍼파라미터 — 는 nanogpt.py 와 같다)
  LayerNorm      → RMSNorm (22장)
  GELU MLP(4D)   → SwiGLU, 은닉 688 (파라미터 수를 비슷하게 맞춤, 22장)
  학습형 위치    → RoPE (21장), 위치 임베딩 표 없음
실행: cd $BUILDSPACE/tmp && python -I -u nanogpt_modern.py --out $BUILDSPACE/tmp/nanogpt_modern
"""
import argparse
import csv
import importlib
import inspect
import math
import os
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 0. 설정
# ─────────────────────────────────────────────────────────────
p = argparse.ArgumentParser()
p.add_argument("--text", default=None, help="학습할 UTF-8 텍스트 파일(없으면 내장 docstring)")
p.add_argument("--steps", type=int, default=2500)
p.add_argument("--ctx", type=int, default=128)        # 문맥 길이 T
p.add_argument("--dim", type=int, default=256)        # 임베딩 차원 D
p.add_argument("--layers", type=int, default=4)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--batch", type=int, default=48)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--out", default=os.path.join(os.environ.get("BUILDSPACE", "/tmp"), "tmp", "nanogpt_modern"))
args = p.parse_args()

torch.manual_seed(1337)
device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(args.out, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 1. 데이터: 내장 텍스트 모으기
# ─────────────────────────────────────────────────────────────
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


def builtin_corpus():
    docs = []
    for name in MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        for obj in [mod] + [v for _, v in inspect.getmembers(mod)
                            if inspect.isclass(v) or inspect.isfunction(v)]:
            d = inspect.getdoc(obj)
            if d and len(d) > 80 and d not in docs:
                docs.append(d)
    text = "\n\n".join(docs)
    return "".join(c for c in text if c == "\n" or 32 <= ord(c) < 127)   # ASCII만


text = open(args.text, encoding="utf-8").read() if args.text else builtin_corpus()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"[데이터] {len(text):,}자, 어휘 {len(chars)}개, 학습 {n:,} / 검증 {len(data) - n:,}")


def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - args.ctx - 1, (args.batch,))
    x = torch.stack([src[i:i + args.ctx] for i in ix])
    y = torch.stack([src[i + 1:i + args.ctx + 1] for i in ix])   # 한 칸 밀린 정답
    return x.to(device), y.to(device)


# ─────────────────────────────────────────────────────────────
# 2. 모델: 20~22장의 부품을 그대로 조립
# ─────────────────────────────────────────────────────────────
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope(x, base=10000.0):                     # x: [B, h, T, hd]
    T, hd = x.size(-2), x.size(-1)
    inv = 1.0 / base ** (torch.arange(0, hd, 2, device=x.device).float() / hd)
    ang = torch.arange(T, device=x.device).float()[:, None] * inv[None]   # [T, hd/2]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.drop = h, drop
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.resid_drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        q, k = rope(q), rope(k)                 # 위치 정보는 여기서만 들어간다
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.drop if self.training else 0.0)
        return self.resid_drop(self.proj(y.transpose(1, 2).reshape(B, T, D)))


class MLP(nn.Module):                           # SwiGLU
    def __init__(self, d, drop, hidden=688):
        super().__init__()
        self.gate, self.up = nn.Linear(d, hidden, bias=False), nn.Linear(d, hidden, bias=False)
        self.proj = nn.Linear(hidden, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.proj(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.ln1, self.ln2 = RMSNorm(d), RMSNorm(d)
        self.attn, self.mlp = CausalSelfAttention(d, h, drop), MLP(d, drop)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, ctx, d, layers, h, drop):
        super().__init__()
        self.ctx = ctx
        self.wte = nn.Embedding(vocab, d)      # 위치 임베딩 표가 없다
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList(Block(d, h, drop) for _ in range(layers))
        self.ln_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.wte.weight
        self.apply(self._init)
        for name, prm in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(prm, 0.0, 0.02 / math.sqrt(2 * layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.drop(self.wte(idx))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=40):
        for _ in range(n):
            logits, _ = self(idx[:, -self.ctx:])
            logits = logits[:, -1] / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)], 1)
        return idx


model = GPT(len(chars), args.ctx, args.dim, args.layers, args.heads, args.dropout).to(device)
print(f"[모델] 파라미터 {sum(p.numel() for p in model.parameters()):,}개, 장치 {device}")

# ─────────────────────────────────────────────────────────────
# 3. 최적화: AdamW + 워밍업 + 코사인 감쇠 (5장)
# ─────────────────────────────────────────────────────────────
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95))
warmup = max(1, args.steps // 25)


def lr_at(step):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    t = (step - warmup) / max(1, args.steps - warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))   # 최소 10%까지


@torch.no_grad()
def estimate(iters=20):
    model.eval()
    out = {}
    for split in ("train", "val"):
        out[split] = sum(model(*get_batch(split))[1].item() for _ in range(iters)) / iters
    model.train()
    return out


def sample(prompt="The ", n=300):
    model.eval()
    idx = torch.tensor([encode(prompt)], device=device)
    s = decode(model.generate(idx, n)[0].tolist())
    model.train()
    return s


# ─────────────────────────────────────────────────────────────
# 4. 학습 루프
# ─────────────────────────────────────────────────────────────
print(f"[시작 전 샘플] {sample(n=80)!r}")
log = []
eval_every = max(1, args.steps // 10)
t0 = time.time()
for step in range(args.steps + 1):
    if step % eval_every == 0:
        l = estimate()
        log.append((step, l["train"], l["val"], time.time() - t0))
        print(f"step {step:5d} | train {l['train']:.3f} | val {l['val']:.3f} "
              f"| lr {lr_at(step):.2e} | {time.time() - t0:6.1f}s")
    if step == args.steps:
        break
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = get_batch("train")
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 기울기 폭주 방지
    opt.step()

# ─────────────────────────────────────────────────────────────
# 5. 저장과 생성
# ─────────────────────────────────────────────────────────────
with open(os.path.join(args.out, "loss.csv"), "w", newline="") as f:
    csv.writer(f).writerows([("step", "train", "val", "sec")] + log)
torch.save({"model": model.state_dict(), "chars": chars, "args": vars(args)},
           os.path.join(args.out, "ckpt.pt"))
print(f"[저장] {args.out}/ckpt.pt, loss.csv")
print(f"[최종 검증 손실] {log[-1][2]:.3f}  (균등 추측이면 ln({len(chars)}) = {math.log(len(chars)):.3f})")
torch.manual_seed(7)
print("[생성 1]\n" + sample("Return the "))
print("[생성 2]\n" + sample("class "))
