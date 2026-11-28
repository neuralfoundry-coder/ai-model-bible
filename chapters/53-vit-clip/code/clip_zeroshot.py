"""53장 실습: CLIP 제로샷 분류 (openai/clip-vit-base-patch32, CPU/MPS 수십 초)
1) 패치화(patchify) 확인  2) 합성 도형 이미지 제로샷  3) 프롬프트 템플릿 효과  4) 이미지-텍스트 유사도 행렬
"""
import torch, random
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

torch.manual_seed(0); random.seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(name).to(dev).eval()
proc = CLIPProcessor.from_pretrained(name)

# ---- 1) ViT 패치화: 224x224 이미지 -> 32x32 패치 49개 + [CLS] ----
x = torch.randn(1, 3, 224, 224)
P = 32
patches = x.unfold(2, P, P).unfold(3, P, P)            # [1,3,7,7,32,32]
patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(1, 49, 3 * P * P)
print("패치 텐서:", tuple(patches.shape), "-> 투영 후 [1, 50, 768] (CLS 포함)")
with torch.no_grad():
    vo = model.vision_model(pixel_values=x.to(dev))
print("비전 인코더 출력:", tuple(vo.last_hidden_state.shape))
print("파라미터 수: 비전 %.1fM, 텍스트 %.1fM" % (
    sum(p.numel() for p in model.vision_model.parameters()) / 1e6,
    sum(p.numel() for p in model.text_model.parameters()) / 1e6))
print("학습된 온도 logit_scale.exp() = %.1f" % model.logit_scale.exp().item())

# ---- 2) 합성 이미지 데이터: 색 x 도형 ----
colors = {"red": (220, 38, 38), "blue": (37, 99, 235), "green": (16, 185, 129), "yellow": (245, 200, 11)}
shapes = ["circle", "square", "triangle"]
def draw(color, shape):
    img = Image.new("RGB", (224, 224), (248, 250, 252))
    d = ImageDraw.Draw(img)
    s = random.randint(110, 170); cx, cy = random.randint(90, 134), random.randint(90, 134)
    box = [cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2]
    if shape == "circle": d.ellipse(box, fill=colors[color])
    elif shape == "square": d.rectangle(box, fill=colors[color])
    else: d.polygon([(cx, box[1]), (box[0], box[3]), (box[2], box[3])], fill=colors[color])
    return img
data = [(draw(c, s), c, s) for c in colors for s in shapes for _ in range(5)]  # 60장

@torch.no_grad()
def text_emb(texts):
    t = proc(text=texts, return_tensors="pt", padding=True).to(dev)
    e = model.text_projection(model.text_model(**t).pooler_output); return e / e.norm(dim=-1, keepdim=True)
@torch.no_grad()
def img_emb(imgs):
    t = proc(images=imgs, return_tensors="pt").to(dev)
    e = model.visual_projection(model.vision_model(**t).pooler_output); return e / e.norm(dim=-1, keepdim=True)

I = img_emb([d[0] for d in data])
def acc(labels, key, template):
    T = text_emb([template.format(l) for l in labels])
    pred = (I @ T.T).argmax(-1).cpu()
    gold = torch.tensor([labels.index(d[key]) for d in data])
    return (pred == gold).float().mean().item()

print("\n[제로샷 정확도, 60장]")
for tpl in ["{}", "a photo of a {}.", "a simple drawing of a {} shape.", "a {} colored object."]:
    s_acc = acc(shapes, 2, tpl); c_acc = acc(list(colors), 1, tpl)
    print(f"  템플릿 {tpl!r:38s} 도형 {s_acc*100:5.1f}%  색 {c_acc*100:5.1f}%")

# 조합 라벨 12개 (색+도형)
combo = [f"{c} {s}" for c in colors for s in shapes]
T = text_emb([f"a drawing of a {l}." for l in combo])
pred = (I @ T.T).argmax(-1).cpu()
gold = torch.tensor([combo.index(f"{d[1]} {d[2]}") for d in data])
print(f"  색+도형 12-way: {(pred==gold).float().mean().item()*100:.1f}% (우연 8.3%)")

# ---- 3) 유사도 행렬 & 확률 ----
probe = [draw("red", "circle"), draw("blue", "square"), draw("green", "triangle")]
caps = ["a red circle", "a blue square", "a green triangle", "a photo of a cat"]
Ip, Tc = img_emb(probe), text_emb(caps)
sim = Ip @ Tc.T
prob = (model.logit_scale.exp() * sim).softmax(-1)
print("\n코사인 유사도 (행=이미지, 열=문장):", caps)
for r, p in zip(sim.cpu(), prob.cpu()):
    print("  " + "  ".join(f"{v:.3f}" for v in r), " | softmax:", " ".join(f"{v:.2f}" for v in p))

# ---- 4) 어려운 경우: 손글씨 숫자(MNIST 테스트 500장) 제로샷 ----
import os
from torchvision import datasets
root = os.path.join(os.environ.get("BUILDSPACE", "/Volumes/BuildSpace"), "tmp", "ch54")
te = datasets.MNIST(root, train=False, download=True)
imgs = [te[i][0].convert("RGB") for i in range(500)]; gold = torch.tensor([te[i][1] for i in range(500)])
Im = torch.cat([img_emb(imgs[i:i + 100]) for i in range(0, 500, 100)])
words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
print("\n[MNIST 제로샷, 500장, 우연 10%]")
for desc, labels in [("숫자 '0'..'9'", [str(d) for d in range(10)]),
                     ("'a photo of the number: \"d\".'", [f'a photo of the number: "{d}".' for d in range(10)]),
                     ("영어 단어 'zero'..", [f"a handwritten digit {w}." for w in words])]:
    pred = (Im @ text_emb(labels).T).argmax(-1).cpu()
    print(f"  {desc:34s} {(pred == gold).float().mean().item()*100:.1f}%")
# 템플릿 앙상블: 여러 문장 임베딩의 평균
tpls = ['a photo of the number: "{}".', "a handwritten digit {}.", "the number {} written in white on black.", "{}"]
Tens = torch.stack([text_emb([t.format(d) for d in range(10)]) for t in tpls]).mean(0)
Tens = Tens / Tens.norm(dim=-1, keepdim=True)
print(f"  {'템플릿 4개 앙상블':34s} {((Im @ Tens.T).argmax(-1).cpu() == gold).float().mean().item()*100:.1f}%")
# 선형 탐침(linear probe): 같은 이미지 특징 + 라벨 50개만으로 로지스틱 회귀
tr = datasets.MNIST(root, train=True, download=True)
idx = torch.randperm(len(tr))[:500]
Ftr = torch.cat([img_emb([tr[int(i)][0].convert("RGB") for i in idx[j:j + 100]]) for j in range(0, 500, 100)]).cpu()
Ytr = torch.tensor([tr[int(i)][1] for i in idx])
for n in [50, 500]:
    W = torch.zeros(512, 10, requires_grad=True); opt = torch.optim.Adam([W], 1e-2)
    for _ in range(300):
        loss = torch.nn.functional.cross_entropy(100 * Ftr[:n] @ W, Ytr[:n]); opt.zero_grad(); loss.backward(); opt.step()
    print(f"  선형 탐침 (라벨 {n:3d}개)                 {((Im.cpu() @ W).argmax(-1) == gold).float().mean().item()*100:.1f}%")
