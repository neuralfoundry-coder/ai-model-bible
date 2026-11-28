"""24장 확장 실습: 학습된 nanoGPT 체크포인트 해부하기

nanogpt.py 가 저장한 ckpt.pt 를 불러와 다섯 가지를 확인한다.
  1) 파라미터를 부품별로 나눠 세기 (24.10절 풀이 예제와 대조)
  2) 검증 데이터 전체의 손실 → 퍼플렉서티 · 글자당 비트
  3) 온도별 생성 결과와 반복도(고유 4-gram 비율)
  4) 생성 문장이 학습 데이터를 얼마나 길게 그대로 베끼는지(최장 일치 길이)
  5) KV 캐시 유무에 따른 생성 속도

실행: cd $BUILDSPACE/tmp && python -I -u inspect_ckpt.py [--ckpt 경로]
"""
import argparse
import importlib
import inspect
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=os.path.join(os.environ.get("BUILDSPACE", "/tmp"),
                                              "tmp", "nanogpt", "ckpt.pt"))
args = p.parse_args()
device = "mps" if torch.backends.mps.is_available() else "cpu"

# nanogpt.py 와 똑같은 말뭉치를 다시 만든다(같은 파이썬 버전이면 글자 단위로 동일)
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
    return "".join(c for c in text if c == "\n" or 32 <= ord(c) < 127)


# ── 모델: nanogpt.py 와 같은 구조 + KV 캐시 경로 ─────────────────
class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        if cache is not None:                      # 이전 위치의 K, V 를 이어 붙인다
            if cache.get("k") is not None:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        causal = cache is None or T > 1           # 새 토큰 1개면 과거 전부를 봐도 된다
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc, self.proj = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn, self.mlp = Attn(d, h), MLP(d)

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln1(x), cache)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, ctx, d, layers, h):
        super().__init__()
        self.ctx = ctx
        self.wte, self.wpe = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.wte.weight

    def forward(self, idx, caches=None, pos0=0):
        T = idx.size(1)
        x = self.wte(idx) + self.wpe(torch.arange(pos0, pos0 + T, device=idx.device))
        for i, b in enumerate(self.blocks):
            x = b(x, None if caches is None else caches[i])
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=40, use_cache=False):
        caches = [dict() for _ in self.blocks] if use_cache else None
        pos = 0
        for _ in range(n):
            if use_cache:
                if idx.size(1) > self.ctx:           # 문맥 창을 넘으면 이 간단한 구현은 멈춘다
                    break
                inp = idx if pos == 0 else idx[:, -1:]
                logits = self(inp, caches, pos)[:, -1]
                pos = idx.size(1)
            else:
                logits = self(idx[:, -self.ctx:])[:, -1]
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)], 1)
        return idx


ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)   # 내가 만든 파일만 이렇게 연다
a, chars = ck["args"], ck["chars"]
stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(chars[i] for i in ids)
model = GPT(len(chars), a["ctx"], a["dim"], a["layers"], a["heads"])
model.load_state_dict(ck["model"])
model.eval().to(device)

# 1) 부품별 파라미터 ------------------------------------------------
def group_of(name):
    if name.startswith("wte"): return "tok_emb(=head)"
    if name.startswith("wpe"): return "pos_emb"
    if name.startswith("ln_f"): return "ln_f"
    part = name.split(".")[2]                  # blocks.<i>.<part>....
    if part.startswith("ln"): return "block LN"
    return part + "." + name.split(".")[3]     # attn.qkv, attn.proj, mlp.fc, mlp.proj


groups = {}
for name, prm in model.named_parameters():      # 공유된 head.weight 는 한 번만 나온다
    groups[group_of(name)] = groups.get(group_of(name), 0) + prm.numel()
total = sum(groups.values())
print("[1] 부품별 파라미터")
for k, v in groups.items():
    print(f"    {k:15s} {v:>10,}  ({100 * v / total:5.1f}%)")
print(f"    {'합계':15s} {total:>10,}")

# 2) 검증 데이터 전체 손실 -------------------------------------------
text = builtin_corpus()
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_text, val = text[:n], data[n:]
T = a["ctx"]
with torch.no_grad():
    nll, cnt = 0.0, 0
    for s in range(0, len(val) - T - 1, T):     # 겹치지 않는 128글자 창으로 전부 훑기
        x = val[s:s + T][None].to(device)
        y = val[s + 1:s + T + 1][None].to(device)
        nll += F.cross_entropy(model(x)[0], y[0], reduction="sum").item()
        cnt += T
loss = nll / cnt
print(f"[2] 검증 전체 {cnt:,}글자: 손실 {loss:.3f} nats → 퍼플렉서티 {math.exp(loss):.2f}, "
      f"글자당 {loss / math.log(2):.3f} 비트")


# 3) 온도별 생성 + 4) 최장 일치 ---------------------------------------
def distinct4(s):
    g = [s[i:i + 4] for i in range(len(s) - 3)]
    return len(set(g)) / max(1, len(g))


def longest_copy(s, ref, start=8):
    """s 의 어떤 부분 문자열이 ref 에 그대로 있는 최장 길이(이분 탐색 대신 증가 탐색)"""
    best, best_sub = 0, ""
    for i in range(len(s)):
        L = max(best + 1, start)
        while i + L <= len(s) and s[i:i + L] in ref:
            best, best_sub = L, s[i:i + L]
            L += 1
    return best, best_sub


print("[3] 온도별 생성 (프롬프트 'Return the ', 400글자, top-k 40)")
prompt = torch.tensor([encode("Return the ")], device=device)
for temp in (0.3, 0.8, 1.5):
    torch.manual_seed(7)
    out = decode(model.generate(prompt, 400, temperature=temp)[0].tolist())
    L, sub = longest_copy(out, train_text)
    print(f"  T={temp}: 고유 4-gram {distinct4(out):.2f}, 학습 데이터와 최장 일치 {L}자")
    print("    " + repr(out[:150]))
    print("    최장 일치 구간: " + repr(sub[:80]))

# 5) KV 캐시 속도 ----------------------------------------------------
print("[5] KV 캐시 유무별 생성 속도 (117글자 생성, 프롬프트 포함 128글자 = 문맥 창)")
for dev in ("cpu", device) if device != "cpu" else ("cpu",):
    model.to(dev)
    pr = torch.tensor([encode("Return the ")], device=dev)
    res = {}
    for use in (False, True):
        model.generate(pr, 5, use_cache=use)    # 예열
        torch.manual_seed(0)
        t0 = time.perf_counter()
        o = model.generate(pr, 117, temperature=1e-4, top_k=1, use_cache=use)
        if dev == "mps":
            torch.mps.synchronize()
        res[use] = (time.perf_counter() - t0, decode(o[0].tolist()))
    same = res[False][1] == res[True][1]
    print(f"  {dev}: 캐시 없음 {res[False][0]:.3f}s, 캐시 사용 {res[True][0]:.3f}s "
          f"({res[False][0] / res[True][0]:.1f}배), 탐욕 생성 결과 동일={same}")
