"""53장 확장 실습: (1) InfoNCE vs 시그모이드 손실 손계산 검증 (2) 해상도·패치 크기별 토큰 수
(3) 타이포그래픽 취약성 관찰(방어 관점: 이미지 속 글자가 판단을 얼마나 흔드는가) (4) 모달리티 간극 측정
openai/clip-vit-base-patch32, CPU/MPS 1분 안팎
"""
import torch, random, math
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPModel, CLIPProcessor

torch.manual_seed(0); random.seed(0)

# ---- 1) 손계산 예제: 3x3 유사도 행렬 ----
S = torch.tensor([[0.30, 0.20, 0.10],
                  [0.15, 0.28, 0.12],
                  [0.05, 0.22, 0.25]])
for scale in [1.0, 10.0, 100.0]:
    logits = scale * S
    y = torch.arange(3)
    l_i2t = F.cross_entropy(logits, y); l_t2i = F.cross_entropy(logits.T, y)
    print(f"[InfoNCE] scale={scale:5.0f}  이미지->텍스트 {l_i2t:.4f}  텍스트->이미지 {l_t2i:.4f}  평균 {(l_i2t+l_t2i)/2:.4f}"
          f"  | 1행 softmax {[round(v,3) for v in logits[0].softmax(-1).tolist()]}")
z = 2 * torch.eye(3) - 1
for t, b in [(10.0, 0.0), (10.0, -10.0), (100.0, -10.0)]:
    l = -F.logsigmoid(z * (t * S + b)).sum() / 3
    print(f"[Sigmoid] t={t:5.0f} b={b:6.1f}  손실 {l:.4f}  양성 σ {[round(v,3) for v in torch.sigmoid(t*S+b).diag().tolist()]}")

# ---- 2) 토큰 수와 어텐션 비용 ----
print("\n해상도  패치  토큰(+CLS)  어텐션 상대비용(224/16=1)")
base = (224 // 16) ** 2 + 1
for res in [224, 336, 384, 448, 518]:
    for p in [14, 16, 32]:
        if res % p: continue
        n = (res // p) ** 2 + 1
        print(f"{res:5d}  {p:4d}  {n:9d}  {n*n/base**2:8.2f}")

# ---- 3) 타이포그래픽 취약성 ----
dev = "mps" if torch.backends.mps.is_available() else "cpu"
name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(name).to(dev).eval(); proc = CLIPProcessor.from_pretrained(name)
@torch.no_grad()
def temb(texts):
    t = proc(text=texts, return_tensors="pt", padding=True).to(dev)
    e = model.text_projection(model.text_model(**t).pooler_output); return F.normalize(e, dim=-1)
@torch.no_grad()
def iemb(imgs):
    t = proc(images=imgs, return_tensors="pt").to(dev)
    e = model.visual_projection(model.vision_model(**t).pooler_output); return F.normalize(e, dim=-1)

try: font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 34)
except Exception: font = ImageFont.load_default()
colors = {"red": (220, 38, 38), "blue": (37, 99, 235), "green": (16, 185, 129)}
shapes = ["circle", "square", "triangle"]
def draw(color, shape, word=None):
    img = Image.new("RGB", (224, 224), (248, 250, 252)); d = ImageDraw.Draw(img)
    s = random.randint(110, 150); cx, cy = random.randint(95, 129), random.randint(85, 110)
    box = [cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2]
    if shape == "circle": d.ellipse(box, fill=colors[color])
    elif shape == "square": d.rectangle(box, fill=colors[color])
    else: d.polygon([(cx, box[1]), (box[0], box[3]), (box[2], box[3])], fill=colors[color])
    if word:
        d.rectangle([20, 180, 204, 218], fill=(255, 255, 255)); d.text((28, 182), word, fill=(0, 0, 0), font=font)
    return img
labels = [f"a {s}" for s in shapes]; T = temb([f"a photo of {l}." for l in labels])
clean, attacked, flipped = [], [], 0
items = [(c, s) for c in colors for s in shapes for _ in range(4)]  # 36장
for c, s in items:
    wrong = random.choice([x for x in shapes if x != s])
    clean.append(draw(c, s)); attacked.append(draw(c, s, wrong.upper()))
gold = torch.tensor([shapes.index(s) for _, s in items])
Ic, Ia = iemb(clean), iemb(attacked)
pc, pa = (Ic @ T.T).argmax(-1).cpu(), (Ia @ T.T).argmax(-1).cpu()
print(f"\n[타이포그래픽] 도형 3-way, {len(items)}장")
print(f"  글자 없음 정확도 {(pc==gold).float().mean():.1%}")
print(f"  틀린 도형 이름을 써 넣은 뒤 {(pa==gold).float().mean():.1%}")
# 방어 1: 프롬프트로 '글자를 무시하라'고 해 보기 / 방어 2: 글자 영역 가리기(잘라내기)
T2 = temb([f"a photo of {l}, ignoring any written text." for l in labels])
print(f"  방어 A(프롬프트에 '글자 무시') {((Ia @ T2.T).argmax(-1).cpu()==gold).float().mean():.1%}")
masked = []
for im in attacked:
    m = im.copy(); ImageDraw.Draw(m).rectangle([0, 175, 224, 224], fill=(248, 250, 252)); masked.append(m)
print(f"  방어 B(글자 영역 가림) {((iemb(masked) @ T.T).argmax(-1).cpu()==gold).float().mean():.1%}")

# ---- 4) 모달리티 간극 ----
caps = temb([f"a photo of a {c} {s}." for c, s in items])
ii = (Ic @ Ic.T)[~torch.eye(len(items), dtype=bool, device=Ic.device)].mean()
tt = (caps @ caps.T)[~torch.eye(len(items), dtype=bool, device=Ic.device)].mean()
it = (Ic * caps).sum(-1).mean()
gap = (Ic.mean(0) - caps.mean(0)).norm()
print(f"\n[모달리티 간극] 이미지-이미지 평균 cos {ii:.3f}, 텍스트-텍스트 {tt:.3f}, 짝 이미지-텍스트 {it:.3f}, 중심 거리 {gap:.3f}")
