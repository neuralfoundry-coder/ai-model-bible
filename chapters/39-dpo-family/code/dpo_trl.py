"""39장 실습: DPOTrainer로 SmolLM2-135M-Instruct를 '짧고 핵심만 답하기'로 정렬한다.
- rejected = 모델 자신이 학습 전에 만든 장황한 답 (온-정책 음성 예시)
- chosen   = 한 문장 정답
- loss_type 'sigmoid'(DPO)와 'ipo'(IPO)를 같은 예산으로 비교
실행: python dpo_trl.py [sigmoid ipo sigmoid@5e-5 ...]   (MPS에서 수 분)
"""
import os, sys, random, torch, statistics
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import DPOConfig, DPOTrainer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUT = os.path.join(os.environ.get("BUILDSPACE", "/tmp"), "tmp", "ch39_dpo")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
random.seed(0); torch.manual_seed(0)

QA = [("What is the boiling point of water at sea level?", "Water boils at 100 °C at sea level."),
 ("How many legs does a spider have?", "A spider has eight legs."),
 ("What planet is known as the Red Planet?", "Mars is the Red Planet."),
 ("Who wrote Romeo and Juliet?", "William Shakespeare wrote it."),
 ("What gas do plants absorb from the air?", "Plants absorb carbon dioxide."),
 ("How many days are in a leap year?", "A leap year has 366 days."),
 ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest."),
 ("What is the chemical symbol for gold?", "The symbol for gold is Au."),
 ("How many continents are there?", "There are seven continents."),
 ("Which organ pumps blood through the body?", "The heart pumps blood."),
 ("What is the square root of 81?", "The square root of 81 is 9."),
 ("Which animal is the largest mammal?", "The blue whale is the largest mammal."),
 ("What language is mainly spoken in Brazil?", "Portuguese is mainly spoken in Brazil."),
 ("How many sides does a hexagon have?", "A hexagon has six sides."),
 ("Who painted the Mona Lisa?", "Leonardo da Vinci painted it."),
 ("How many minutes are in an hour?", "An hour has 60 minutes."),
 ("Which metal is liquid at room temperature?", "Mercury is liquid at room temperature."),
 ("What do bees make?", "Bees make honey."),
 ("What is the hardest natural substance?", "Diamond is the hardest natural substance."),
 ("Which planet has prominent rings?", "Saturn has prominent rings."),
 ("What is 12 times 12?", "12 times 12 is 144."),
 ("Which continent is Egypt in?", "Egypt is in Africa."),
 ("What color do you get mixing blue and yellow?", "You get green."),
 ("How many hours are in a day?", "A day has 24 hours."),
 ("What is the capital of Japan?", "Tokyo is the capital of Japan."),
 ("What is the tallest mountain on Earth?", "Mount Everest is the tallest."),
 ("What is the main ingredient of guacamole?", "Avocado is the main ingredient."),
 ("How many players are on a soccer team on the field?", "Eleven players per team."),
 ("What is the currency of the United Kingdom?", "The pound sterling."),
 ("Which instrument has 88 keys?", "The piano has 88 keys.")]
TEST_Q = ["What is photosynthesis?", "Why is the sky blue?", "What is the capital of Italy?",
          "How many bones are in the human body?", "What does a thermometer measure?",
          "Who invented the telephone?", "What is the speed of light?", "Why do we have seasons?"]

tok = AutoTokenizer.from_pretrained(MODEL)

def chat(q):
    return tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                   return_tensors="pt", return_dict=True)

@torch.no_grad()
def gen(model, q, n=120):
    ids = chat(q).to(model.device)
    out = model.generate(**ids, max_new_tokens=n, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def report(model, tag):
    model.eval()
    lens = []
    for i, q in enumerate(TEST_Q):
        a = gen(model, q); lens.append(len(tok(a)["input_ids"]))
        if i < 2:
            print(f"  [{tag}] Q: {q}\n         A: {a[:160]!r}")
    print(f"  [{tag}] 처음 보는 질문 8개의 평균 응답 길이 {statistics.mean(lens):.1f} 토큰 (최대 120)")

# 1) 온-정책 rejected 만들기: 학습 전 모델의 실제 답
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev)
print("=== 학습 전 ===")
report(base, "ref")
rows = []
for q, short in QA:
    rows.append({"prompt": [{"role": "user", "content": q}],
                 "chosen": [{"role": "assistant", "content": short}],
                 "rejected": [{"role": "assistant", "content": gen(base, q)}]})
print(f"선호 쌍 {len(rows)}개. rejected 예시: {rows[0]['rejected'][0]['content'][:120]!r}")
ds = Dataset.from_list(rows)

for spec in sys.argv[1:] or ["sigmoid", "ipo", "sigmoid@5e-5"]:   # 이름[+이름]@학습률[@β]  예: sigmoid+sft@5e-5
    loss, lr, beta = (spec.split("@") + ["5e-6", "0.1"][len(spec.split("@")) - 1:])[:3]
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    cfg = DPOConfig(output_dir=f"{OUT}_{loss.replace('+', '_')}", loss_type=loss.split("+"), beta=float(beta), num_train_epochs=3,
                    per_device_train_batch_size=6, learning_rate=float(lr), logging_steps=5, save_strategy="no",
                    report_to=[], max_length=256, seed=0, use_cpu=(dev == "cpu"))
    tr = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)  # ref 모델은 자동 복사
    tr.train()
    print(f"\n=== loss_type={loss}, lr={lr}, β={beta} ===")
    for h in tr.state.log_history:
        if "loss" in h:
            print(f"  step {h['step']:3d}  loss {h['loss']:.3f}  margin {h.get('rewards/margins', float('nan')):+.2f}"
                  f"  acc {h.get('rewards/accuracies', float('nan')):.2f}"
                  f"  r_chosen {h.get('rewards/chosen', float('nan')):+.2f}  r_rejected {h.get('rewards/rejected', float('nan')):+.2f}")
    report(tr.model, spec)
