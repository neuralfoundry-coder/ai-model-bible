"""55장 실습: 미니 LLaVA — 얼린 CLIP ViT-B/32 + 학습하는 MLP 프로젝터 + 소형 LLM(SmolLM2-135M-Instruct)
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

def build(F, texts):
    """[프롬프트 앞부분 | 이미지 토큰 49개 | 프롬프트 뒷부분 | 정답] 임베딩과 라벨(정답만 손실)"""
    B = F.size(0); img = proj(F)
    ans = tok([t + tok.eos_token for t in texts], add_special_tokens=False, return_tensors="pt", padding=True)
    aid = ans.input_ids.to(dev); am = ans.attention_mask.to(dev)
    x = torch.cat([emb(ids_a).expand(B, -1, -1), img, emb(ids_b).expand(B, -1, -1), emb(aid)], 1)
    n_ctx = ids_a.size(1) + img.size(1) + ids_b.size(1)
    lab = torch.cat([torch.full((B, n_ctx), -100, device=dev), aid.masked_fill(am == 0, -100)], 1)
    mask = torch.cat([torch.ones(B, n_ctx, device=dev, dtype=am.dtype), am], 1)
    return x, lab, mask

@torch.no_grad()
def generate(F, max_new=12, q=Q):
    qa, qb = prompt_ids(q)
    B = F.size(0); x = torch.cat([emb(qa).expand(B, -1, -1), proj(F), emb(qb).expand(B, -1, -1)], 1)
    out = torch.zeros(B, 0, dtype=torch.long, device=dev)
    for _ in range(max_new):                                  # 탐욕 디코딩 (KV 캐시 생략, 짧아서 충분)
        nxt = lm(inputs_embeds=x).logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], 1); x = torch.cat([x, emb(nxt)], 1)
    res = []
    for o in out.tolist():                                    # EOS(<|im_end|>) 이후는 버린다
        if tok.eos_token_id in o: o = o[:o.index(tok.eos_token_id)]
        res.append(tok.decode(o, skip_special_tokens=True).strip())
    return res

def evaluate(F, data, tag, show=0):
    outs = []
    for i in range(0, len(data), 30): outs += generate(F[i:i + 30])
    sc = {"색": 0, "도형": 0, "위치": 0, "완전일치": 0}
    for o, (_, c, s, p) in zip(outs, data):
        ol = o.lower(); sc["색"] += c in ol; sc["도형"] += s in ol; sc["위치"] += p in ol; sc["완전일치"] += o == answer(c, s, p)
    print(f"  [{tag}] " + ", ".join(f"{k} {v/len(data)*100:.0f}%" for k, v in sc.items()))
    for o, (_, c, s, p) in list(zip(outs, data))[:show]: print(f"      정답: {answer(c,s,p):28s} 출력: {o}")

def probe(F, data, n=4):
    """학습에 없던 질문 형식: 색만 물어보기"""
    outs = generate(F[:30], q="What color is the shape? Answer with one word.")
    hit = sum(o.lower().strip(". ") == d[1] for o, d in zip(outs, data[:30]))
    print(f"  [새 질문 '무슨 색?'] 한 단어로 정답 {hit}/30, 예: {outs[:n]}")

def train_stage(params, steps, lr, tag):
    opt = torch.optim.AdamW(params, lr); t0 = time.time()
    for st in range(1, steps + 1):
        i = torch.randint(0, len(train), (16,))
        x, lab, m = build(Ftr[i], [answer(*train[j][1:]) for j in i.tolist()])
        loss = lm(inputs_embeds=x, attention_mask=m, labels=lab).loss
        opt.zero_grad(); loss.backward(); opt.step()
        if st % 100 == 0 or st == 1: print(f"  [{tag}] step {st:4d} loss {loss.item():.3f} ({time.time()-t0:.0f}s)")

print("\n== 학습 전 (프로젝터 무작위) ==")
evaluate(Fs, test_seen, "본 조합", show=2)
print("\n== 1단계: LLM 얼리고 프로젝터만 학습 ==")
for p in lm.parameters(): p.requires_grad_(False)
train_stage(list(proj.parameters()), 300, 1e-3, "stage1")
evaluate(Fs, test_seen, "본 조합"); evaluate(Fn, test_new, "새 조합", show=3); probe(Fs, test_seen)
print("\n== 2단계: 프로젝터 + LLM 전체 미세조정 ==")
for p in lm.parameters(): p.requires_grad_(True)
train_stage(list(proj.parameters()) + list(lm.parameters()), 200, 5e-5, "stage2")
evaluate(Fs, test_seen, "본 조합"); evaluate(Fn, test_new, "새 조합", show=3); probe(Fs, test_seen)
# 언어 능력 보존 확인: 이미지 없는 일반 질문
msg = tok.apply_chat_template([{"role": "user", "content": "What is the capital of France?"}], tokenize=False, add_generation_prompt=True)
ii = tok(msg, return_tensors="pt").input_ids.to(dev)
o = lm.generate(ii, max_new_tokens=20, do_sample=False)
print("\n텍스트 전용 질문 응답:", tok.decode(o[0, ii.size(1):], skip_special_tokens=True).strip())
