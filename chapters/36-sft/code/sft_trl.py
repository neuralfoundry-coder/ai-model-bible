"""36장 실습: TRL SFTTrainer로 SmolLM2-135M-Instruct에 'JSON 형식으로 답하기'를 가르친다.
- 채팅 템플릿이 실제로 어떤 문자열을 만드는지 보고
- 답변 토큰에만 손실을 거는(assistant-only) 마스크를 확인하고
- 학습 전/후 '처음 보는 나라'에 대한 형식 준수율을 잰다.
실행: python sft_trl.py   (MPS/CPU, 약 1~3분)
"""
import json, os, random, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUT = os.path.join(os.environ.get("BUILDSPACE", "/tmp"), "tmp", "ch36_sft")
random.seed(0); torch.manual_seed(0)

PAIRS = [("France","Paris"),("Germany","Berlin"),("Italy","Rome"),("Spain","Madrid"),("Japan","Tokyo"),
 ("China","Beijing"),("Egypt","Cairo"),("Canada","Ottawa"),("Russia","Moscow"),("India","New Delhi"),
 ("Greece","Athens"),("Norway","Oslo"),("Sweden","Stockholm"),("Poland","Warsaw"),("Austria","Vienna"),
 ("Portugal","Lisbon"),("Ireland","Dublin"),("Thailand","Bangkok"),("Kenya","Nairobi"),("Peru","Lima"),
 ("Cuba","Havana"),("Chile","Santiago"),("Finland","Helsinki"),("Denmark","Copenhagen")]
TEST = [("South Korea","Seoul"),("Brazil","Brasilia"),("Mexico","Mexico City"),("Turkey","Ankara"),
        ("Hungary","Budapest"),("Vietnam","Hanoi"),("Argentina","Buenos Aires"),("Belgium","Brussels")]
TEMPL = ["What is the capital of {}?", "Tell me the capital city of {}.", "{}: which city is the capital?"]

def answer(c, k):
    return json.dumps({"country": c, "capital": k})

def make(pairs):
    rows = []
    for c, k in pairs:
        for t in TEMPL:
            rows.append({"prompt": [{"role": "user", "content": t.format(c)}],          # 대화형 prompt-completion
                         "completion": [{"role": "assistant", "content": answer(c, k)}]})
    return rows

tok = AutoTokenizer.from_pretrained(MODEL)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

# ── 1. 채팅 템플릿이 만드는 실제 문자열 ─────────────────────
r0 = make(PAIRS[:1])[0]; ex = r0["prompt"] + r0["completion"]
print("=== 채팅 템플릿 적용 결과 ===")
print(tok.apply_chat_template(ex, tokenize=False))

def evaluate(model, tag):
    model.eval(); ok_fmt = ok_ans = 0
    for c, k in TEST:
        msgs = [{"role": "user", "content": f"What is the capital of {c}?"}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=30, do_sample=False)
        txt = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        try:
            j = json.loads(txt); ok_fmt += 1; ok_ans += int(j.get("capital", "").lower() == k.lower())
        except Exception:
            pass
        if c in ("South Korea", "Brazil"):
            print(f"  [{tag}] {c:12s} → {txt[:70]!r}")
    print(f"  [{tag}] JSON 형식 준수 {ok_fmt}/{len(TEST)}, 정답 수도 {ok_ans}/{len(TEST)}")

base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev)
print("\n=== 학습 전 (처음 보는 나라 8개) ===")
evaluate(base, "before")

train = Dataset.from_list(make(PAIRS))
print(f"\n학습 예시 {len(train)}개 (나라 {len(PAIRS)}개 × 질문 템플릿 {len(TEMPL)}개)")
cfg = SFTConfig(output_dir=OUT, num_train_epochs=2, per_device_train_batch_size=8, learning_rate=5e-5,
                logging_steps=3, save_strategy="no", report_to=[], completion_only_loss=True,  # 프롬프트 토큰은 라벨 -100
                max_length=128, seed=0, use_cpu=(dev == "cpu"))
trainer = SFTTrainer(model=base, args=cfg, train_dataset=train, processing_class=tok)

# ── 2. 손실이 걸리는 토큰 확인 ─────────────────────────────
b = trainer.train_dataset[0]
print("데이터셋 열:", list(trainer.train_dataset.column_names))
n_all = len(b["labels"]); n_loss = sum(l != -100 for l in b["labels"])
print(f"첫 예시: 토큰 {n_all}개 중 손실 대상 {n_loss}개 →", repr(tok.decode([t for t, l in zip(b['input_ids'], b['labels']) if l != -100])))
trainer.train()
for h in trainer.state.log_history:
    if "loss" in h:
        print(f"  step {h['step']:3d}  loss {h['loss']:.3f}")
print("\n=== 학습 후 ===")
evaluate(trainer.model, "after")
