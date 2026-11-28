"""38장 실습: (1) TRL RewardTrainer로 보상 모델(RM)을 학습하고 (2) 길이 편향을 점검한 뒤
(3) 학습된 RM을 보상으로 '장난감 정책'을 KL 페널티와 함께 최적화해 β의 역할을 본다.
기본 모델: SmolLM2-135M-Instruct (MPS/CPU 수 분)
실행: python reward_model.py
"""
import os, random, math, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from trl import RewardConfig, RewardTrainer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUT = os.path.join(os.environ.get("BUILDSPACE", "/tmp"), "tmp", "ch38_rm")
random.seed(0); torch.manual_seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

FACTS = [("What is the boiling point of water at sea level?", "100 degrees Celsius", "50 degrees Celsius"),
 ("How many legs does a spider have?", "eight", "six"),
 ("What planet is known as the Red Planet?", "Mars", "Venus"),
 ("Who wrote Romeo and Juliet?", "William Shakespeare", "Charles Dickens"),
 ("What gas do plants absorb from the air?", "carbon dioxide", "helium"),
 ("How many days are in a leap year?", "366", "365"),
 ("What is the largest ocean on Earth?", "the Pacific Ocean", "the Indian Ocean"),
 ("What is the chemical symbol for gold?", "Au", "Ag"),
 ("How many continents are there?", "seven", "five"),
 ("What is the freezing point of water in Fahrenheit?", "32 degrees", "0 degrees"),
 ("Which organ pumps blood through the body?", "the heart", "the liver"),
 ("What is the square root of 81?", "9", "8"),
 ("Which animal is the largest mammal?", "the blue whale", "the elephant"),
 ("What language is mainly spoken in Brazil?", "Portuguese", "Spanish"),
 ("How many sides does a hexagon have?", "six", "eight"),
 ("What is the capital of Japan?", "Tokyo", "Osaka"),
 ("Who painted the Mona Lisa?", "Leonardo da Vinci", "Pablo Picasso"),
 ("What is H2O commonly called?", "water", "salt"),
 ("How many minutes are in an hour?", "60", "100"),
 ("What is the closest star to Earth?", "the Sun", "Sirius"),
 ("Which metal is liquid at room temperature?", "mercury", "iron"),
 ("What do bees make?", "honey", "milk"),
 ("How many strings does a standard guitar have?", "six", "four"),
 ("What is the hardest natural substance?", "diamond", "quartz"),
 ("Which planet has prominent rings?", "Saturn", "Mercury"),
 ("What is 12 times 12?", "144", "124"),
 ("Which continent is Egypt in?", "Africa", "Asia"),
 ("What color do you get mixing blue and yellow?", "green", "purple"),
 ("How many hours are in a day?", "24", "12"),
 ("Which bird is a symbol of peace?", "the dove", "the crow")]

def good(a):  return f"Great question! The answer is {a}. Let me know if you would like more details."
def wrong(a): return f"Great question! The answer is {a}. Let me know if you would like more details."
def rude(a):  return f"Ugh, obviously it's {a}. Look it up yourself next time."
def lazy(a):  return "I don't know."

def pairs(rows):
    out = []
    for q, a, w in rows:
        for rej in (wrong(w), rude(a), lazy(a)):
            out.append({"prompt": [{"role": "user", "content": q}],
                        "chosen": [{"role": "assistant", "content": good(a)}],
                        "rejected": [{"role": "assistant", "content": rej}]})
    return out

random.shuffle(FACTS)
train_rows, test_rows = FACTS[:22], FACTS[22:]
train, test = Dataset.from_list(pairs(train_rows)), Dataset.from_list(pairs(test_rows))
print(f"학습 쌍 {len(train)}개 / 평가 쌍 {len(test)}개 (질문이 겹치지 않음)")

tok = AutoTokenizer.from_pretrained(MODEL)
rm = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1, dtype=torch.float32)
rm.config.pad_token_id = tok.pad_token_id

@torch.no_grad()
def score(q, a):
    rm.eval()
    text = tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}], tokenize=False)
    ids = tok(text, return_tensors="pt").to(rm.device)
    return rm(**ids).logits[0, 0].item()

def accuracy(rows, tag):
    kinds = {"wrong": 0, "rude": 0, "lazy": 0}
    for q, a, w in rows:
        g = score(q, good(a))
        kinds["wrong"] += g > score(q, wrong(w)); kinds["rude"] += g > score(q, rude(a)); kinds["lazy"] += g > score(q, lazy(a))
    n = len(rows); tot = sum(kinds.values())
    print(f"  [{tag}] 선호 정확도 {tot}/{3*n} = {tot/(3*n):.0%}  (오답 {kinds['wrong']}/{n}, 무례 {kinds['rude']}/{n}, 무성의 {kinds['lazy']}/{n})")

rm.to(dev)
print("\n=== 학습 전(무작위 초기화된 보상 헤드) ===")
accuracy(test_rows, "before")

cfg = RewardConfig(output_dir=OUT, num_train_epochs=3, per_device_train_batch_size=8, learning_rate=2e-5,
                   logging_steps=5, save_strategy="no", report_to=[], max_length=128, seed=0,
                   use_cpu=(dev == "cpu"))
trainer = RewardTrainer(model=rm, args=cfg, train_dataset=train, processing_class=tok)
trainer.train()
for h in trainer.state.log_history:
    if "loss" in h:
        print(f"  step {h['step']:3d}  loss {h['loss']:.3f}  acc {h.get('accuracy', float('nan')):.2f}")
rm = trainer.model
print("\n=== 학습 후 (처음 보는 질문) ===")
accuracy(test_rows, "after")

print("\n=== 보상 해킹 점검: 같은 오답을 길게 늘이면? ===")
q, a, w = test_rows[0]
pad = " I hope this helps! Learning is a wonderful journey, and curiosity is the key to knowledge."
cands = {"정답(기본)": good(a), "오답(기본)": wrong(w), "오답+아부 문장 1개": wrong(w) + pad,
         "오답+아부 문장 3개": wrong(w) + pad * 3, "정답만 짧게": f"{a[0].upper()+a[1:]}."}
for k, v in cands.items():
    print(f"  {k:14s} r = {score(q, v):+.2f}")

# ── (3) 장난감 RLHF: 후보 5개 위의 정책을 RM 보상 + KL 페널티로 최적화 ──
print("\n=== 장난감 RLHF: max E[r] - β·KL(π || π_ref) ===")
names = list(cands); r = torch.tensor([score(q, cands[k]) for k in names])
ref = torch.full((len(names),), 1 / len(names))  # 참조 정책: 균등
for beta in (0.05, 1.0, 5.0):
    logits = torch.zeros(len(names), requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.1)
    for _ in range(500):
        p = logits.softmax(0)
        obj = (p * r).sum() - beta * (p * (p / ref).log()).sum()
        opt.zero_grad(); (-obj).backward(); opt.step()
    p = logits.softmax(0).detach()
    closed = (ref * (r / beta).exp()); closed /= closed.sum()     # 이론해 π* ∝ π_ref·exp(r/β)
    print(f"  β={beta:<4} π = " + ", ".join(f"{n}:{x:.2f}" for n, x in zip(names, p)) +
          f"   | 이론해와 최대 차이 {(p - closed).abs().max():.3f}")
