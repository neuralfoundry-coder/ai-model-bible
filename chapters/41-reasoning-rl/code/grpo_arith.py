"""41장 실습: GRPO + 검증 가능한 보상(RLVR)으로 SmolLM2-135M-Instruct에 두 자리 덧셈을 연습시킨다.
보상(규칙 기반 — 보상 모델 없음):
  reward_correct: <answer>정답</answer> 이면 1.0, 태그는 없지만 마지막 숫자가 정답이면 0.5
  reward_format : <answer>숫자</answer> 태그가 있으면 0.2
실행: python grpo_arith.py [스텝 수]   (변형: SYS_EXAMPLE=1 이면 시스템 프롬프트에 형식 예시 추가)
         (MPS에서 수 분~십수 분. 결과가 미미할 수 있다 — 그것도 결과다)
"""
import os, re, sys, random, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUT = os.path.join(os.environ.get("BUILDSPACE", "/tmp"), "tmp", "ch41_grpo")
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
dev = "mps" if torch.backends.mps.is_available() else "cpu"
random.seed(0); torch.manual_seed(0)

SYS = "Answer the arithmetic question. Put only the final number inside <answer></answer>."
if os.environ.get("SYS_EXAMPLE") == "1":   # 변형 실험: 프롬프트에 형식 예시를 넣는다
    SYS += " Example: <answer>12</answer>"
def problem():
    a, b = random.randint(10, 99), random.randint(10, 99)
    return {"prompt": [{"role": "system", "content": SYS},
                       {"role": "user", "content": f"What is {a} + {b}?"}], "target": str(a + b)}
train = Dataset.from_list([problem() for _ in range(2000)])
test = [problem() for _ in range(100)]

ANS = re.compile(r"<answer>\s*(-?\d+)\s*</answer>")
NUM = re.compile(r"-?\d+")
def last_num(s):
    n = NUM.findall(s)
    return n[-1] if n else None
def reward_correct(completions, target, **kw):
    out = []
    for c, t in zip(completions, target):
        s = c[0]["content"]; m = ANS.search(s)
        out.append(1.0 if m and m.group(1) == t else 0.5 if (not m and last_num(s) == t) else 0.0)
    return out
def reward_format(completions, **kw):
    return [0.2 if ANS.search(c[0]["content"]) else 0.0 for c in completions]

tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"

@torch.no_grad()
def evaluate(model, tag):
    model.eval(); fmt = ok = loose = 0; tot_len = 0
    for i in range(0, len(test), 20):
        batch = test[i:i + 20]
        txt = [tok.apply_chat_template(p["prompt"], add_generation_prompt=True, tokenize=False) for p in batch]
        enc = tok(txt, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=48, do_sample=False)
        for p, o in zip(batch, out):
            gen_ids = o[enc["input_ids"].shape[1]:]
            tot_len += int((gen_ids != tok.pad_token_id).sum())
            s = tok.decode(gen_ids, skip_special_tokens=True)
            m = ANS.search(s); fmt += bool(m); ok += bool(m and m.group(1) == p["target"])
            loose += (m.group(1) if m else last_num(s)) == p["target"]
            if i == 0 and p is batch[0]:
                print(f"  [{tag}] {p['prompt'][1]['content']} (정답 {p['target']}) → {s.strip()[:100]!r}")
    print(f"  [{tag}] 태그 형식 준수 {fmt}/{len(test)}, 태그 안 정답 {ok}/{len(test)}, 최종 숫자 정답(형식 무관) {loose}/{len(test)}, 평균 길이 {tot_len/len(test):.1f}토큰")

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev)
print("=== 학습 전 (greedy, 테스트 100문제) ===")
evaluate(model, "before")

cfg = GRPOConfig(output_dir=OUT, max_steps=STEPS, per_device_train_batch_size=16, num_generations=8,
                 max_completion_length=48, temperature=1.0, learning_rate=1e-5, beta=0.0,
                 logging_steps=5, save_strategy="no", report_to=[], seed=0, use_cpu=(dev == "cpu"))
tr = GRPOTrainer(model=model, reward_funcs=[reward_correct, reward_format], args=cfg,
                 train_dataset=train, processing_class=tok)
tr.train()
print(f"\n=== 학습 로그 (스텝마다 프롬프트 2개 × 샘플 8개) ===")
for h in tr.state.log_history:
    if "reward" in h:
        print(f"  step {h['step']:3d}  보상 {h['reward']:.3f}  정답보상 {h.get('rewards/reward_correct/mean', float('nan')):.2f}"
              f"  태그비율 {h.get('rewards/reward_format/mean', float('nan'))*5:.2f}  길이 {h.get('completions/mean_length', float('nan')):.1f}")
print("\n=== 학습 후 ===")
evaluate(tr.model, "after")
