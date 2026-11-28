"""55장 확장 실습: 미니 LLaVA 변형 — (A) 2단계 데이터 형식 다양화 (B) 이미지 토큰 수 줄이기(풀링)
원본: mini_llava.py. 55장 실습: 미니 LLaVA — 얼린 CLIP ViT-B/32 + 학습하는 MLP 프로젝터 + 소형 LLM(SmolLM2-135M-Instruct)
LLaVA 1단계(프로젝터 정렬)와 2단계(LLM까지 미세조정)를 합성 도형 데이터로 축소 재현한다. MPS 수 분.
"""
import os, random, time, torch, torch.nn as nn
from PIL import Image, ImageDraw
from transformers import CLIPVisionModel, CLIPImageProcessor, AutoTokenizer, AutoModelForCausalLM

random.seed(0); torch.manual_seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
COLORS = {"red": (220, 38, 38), "blue": (37, 99, 235), "green": (16, 185, 129), "yellow": (240, 200, 10), "purple": (124, 58, 237)}
SHAPES = ["circle", "square", "triangle"]
POS = {"left": 60, "center": 112, "right": 164}

def draw(c, s, p):
    img = Image.new("RGB", (224, 224), (248, 250, 252)); d = ImageDraw.Draw(img)
    r = random.randint(30, 45); cx = POS[p] + random.randint(-6, 6); cy = 112 + random.randint(-40, 40)
    b = [cx - r, cy - r, cx + r, cy + r]
    if s == "circle": d.ellipse(b, fill=COLORS[c])
    elif s == "square": d.rectangle(b, fill=COLORS[c])
    else: d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=COLORS[c])
    return img
combos = [(c, s, p) for c in COLORS for s in SHAPES for p in POS]          # 45 조합
random.shuffle(combos)
held = combos[:6]                     # 조합 자체를 학습에서 빼 둔다(조합 일반화 확인)
train_c = combos[6:]
def make(cs, n): return [(draw(*k), *k) for k in random.choices(cs, k=n)]
train = make(train_c, 1200); test_seen = make(train_c, 60); test_new = make(held, 60)

# ---------- 비전 인코더(얼림): 끝에서 두 번째 층 패치 49개 (LLaVA 방식) ----------
vname = "openai/clip-vit-base-patch32"
vis = CLIPVisionModel.from_pretrained(vname).to(dev).eval(); vproc = CLIPImageProcessor.from_pretrained(vname)
@torch.no_grad()
def feats(data):
    out = []
    for i in range(0, len(data), 64):
        px = vproc(images=[d[0] for d in data[i:i + 64]], return_tensors="pt")["pixel_values"].to(dev)
        out.append(vis(pixel_values=px, output_hidden_states=True).hidden_states[-2][:, 1:])  # [B,49,768]
    return torch.cat(out)
t0 = time.time(); Ftr, Fs, Fn = feats(train), feats(test_seen), feats(test_new)
print(f"CLIP 특징 추출: {tuple(Ftr.shape)}  ({time.time()-t0:.0f}s)")

# ---------- 언어 모델 ----------
lname = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(lname); lm = AutoModelForCausalLM.from_pretrained(lname, dtype=torch.float32).to(dev)
D = lm.config.hidden_size
proj = nn.Sequential(nn.Linear(768, D), nn.GELU(), nn.Linear(D, D)).to(dev)     # LLaVA-1.5의 2층 MLP
print(f"LLM {sum(p.numel() for p in lm.parameters())/1e6:.0f}M, 프로젝터 {sum(p.numel() for p in proj.parameters())/1e6:.2f}M, hidden {D}")

Q = "Describe the shape in the image."
def prompt_ids(q):
    pre = tok.apply_chat_template([{"role": "user", "content": "<image>\n" + q}], tokenize=False, add_generation_prompt=True)
    a, b = pre.split("<image>")
    return tok(a, return_tensors="pt").input_ids.to(dev), tok(b, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
ids_a, ids_b = prompt_ids(Q)
def answer(c, s, p): return f"A {c} {s} on the {p}."
emb = lm.get_input_embeddings()


QS = {"cap": ("Describe the shape in the image.", lambda c, s, p: f"A {c} {s} on the {p}."),
      "color": ("What color is the shape? Answer with one word.", lambda c, s, p: c),
      "shape": ("What shape is it? Answer with one word.", lambda c, s, p: s),
      "pos": ("Where is the shape: left, center, or right? Answer with one word.", lambda c, s, p: p)}
UNSEEN = ("Is the shape a circle? Answer yes or no.", lambda c, s, p: "yes" if s == "circle" else "no")
POOL = 1   # 이미지 토큰 풀링 배수(1=49토큰)
def vtok(F):
    if POOL == 1: return proj(F)
    B = F.size(0); g = F.view(B, 7, 7, -1).permute(0, 3, 1, 2)
    if POOL == 49: g = g.mean((2, 3), keepdim=True)
    else: g = torch.nn.functional.avg_pool2d(g, POOL, ceil_mode=True)
    return proj(g.flatten(2).transpose(1, 2))
def build(F, q, texts):
    qa, qb = prompt_ids(q); B = F.size(0); img = vtok(F)
    ans = tok([t + tok.eos_token for t in texts], add_special_tokens=False, return_tensors="pt", padding=True)
    aid = ans.input_ids.to(dev); am = ans.attention_mask.to(dev)
    x = torch.cat([emb(qa).expand(B, -1, -1), img, emb(qb).expand(B, -1, -1), emb(aid)], 1)
    n = qa.size(1) + img.size(1) + qb.size(1)
    lab = torch.cat([torch.full((B, n), -100, device=dev), aid.masked_fill(am == 0, -100)], 1)
    return x, lab, torch.cat([torch.ones(B, n, device=dev, dtype=am.dtype), am], 1)
@torch.no_grad()
def generate(F, q, max_new=12):
    qa, qb = prompt_ids(q); B = F.size(0)
    x = torch.cat([emb(qa).expand(B, -1, -1), vtok(F), emb(qb).expand(B, -1, -1)], 1)
    out = torch.zeros(B, 0, dtype=torch.long, device=dev)
    for _ in range(max_new):
        nxt = lm(inputs_embeds=x).logits[:, -1].argmax(-1, keepdim=True); out = torch.cat([out, nxt], 1); x = torch.cat([x, emb(nxt)], 1)
    res = []
    for o in out.tolist():
        if tok.eos_token_id in o: o = o[:o.index(tok.eos_token_id)]
        res.append(tok.decode(o, skip_special_tokens=True).strip())
    return res
def acc(F, data, qf):
    q, f = qf; outs = []
    for i in range(0, len(data), 30): outs += generate(F[i:i + 30], q)
    return sum(o.lower().strip(" .") == f(*d[1:]).lower().strip(" .") for o, d in zip(outs, data)) / len(data), outs[:3]
def report(tag):
    row = []
    for k in QS: row.append(f"{k} {acc(Fn, test_new, QS[k])[0]*100:3.0f}%")
    a, ex = acc(Fn, test_new, UNSEEN)
    print(f"  [{tag}] 새 조합 60장 완전일치: " + ", ".join(row) + f" | 처음 보는 질문(yes/no) {a*100:.0f}%  예: {ex}")
def fit(params, steps, lr, kinds, tag):
    opt = torch.optim.AdamW(params, lr); t0 = time.time()
    for st in range(1, steps + 1):
        k = kinds[st % len(kinds)]; q, f = QS[k]
        i = torch.randint(0, len(train), (16,))
        x, lab, m = build(Ftr[i], q, [f(*train[j][1:]) for j in i.tolist()])
        loss = lm(inputs_embeds=x, attention_mask=m, labels=lab).loss; opt.zero_grad(); loss.backward(); opt.step()
    print(f"  [{tag}] {steps}스텝 마지막 손실 {loss.item():.3f} ({time.time()-t0:.0f}s)")
init_lm = {k: v.clone() for k, v in lm.state_dict().items()}; init_proj = {k: v.clone() for k, v in proj.state_dict().items()}
def reset():
    lm.load_state_dict(init_lm); proj.load_state_dict(init_proj)
print("\n== (A) 2단계 데이터 형식: 캡션만 vs 4형식 혼합 ==")
for name, kinds in [("캡션만", ["cap"]), ("4형식 혼합", ["cap", "color", "shape", "pos"])]:
    reset(); torch.manual_seed(0)
    for p in lm.parameters(): p.requires_grad_(False)
    fit(list(proj.parameters()), 300, 1e-3, ["cap"], f"{name}/1단계")
    for p in lm.parameters(): p.requires_grad_(True)
    fit(list(proj.parameters()) + list(lm.parameters()), 200, 5e-5, kinds, f"{name}/2단계")
    report(name)
print("\n== (B) 이미지 토큰 수: 1단계(프로젝터만, 캡션 300스텝) 후 새 조합 캡션 완전일치 ==")
for pool, ntok in [(1, 49), (2, 16), (4, 4), (49, 1)]:
    POOL = pool; reset(); torch.manual_seed(0)
    for p in lm.parameters(): p.requires_grad_(False)
    fit(list(proj.parameters()), 300, 1e-3, ["cap"], f"{ntok}토큰")
    a, ex = acc(Fn, test_new, QS["cap"])
    outs = []
    for i in range(0, 60, 30): outs += generate(Fn[i:i + 30], QS["cap"][0])
    pos_ok = sum(d[3] in o.lower() for o, d in zip(outs, test_new)) / 60
    col_ok = sum(d[1] in o.lower() for o, d in zip(outs, test_new)) / 60
    print(f"    {ntok:2d}토큰: 완전일치 {a*100:3.0f}%, 색 {col_ok*100:3.0f}%, 위치 {pos_ok*100:3.0f}%  예: {ex[:2]}")
