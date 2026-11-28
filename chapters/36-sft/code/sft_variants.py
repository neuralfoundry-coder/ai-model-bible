"""36장 확장 실습(변형 실험): sft_trl.py와 같은 데이터로 설정만 바꿔 비교한다.
  V0 기준(lr 5e-5, 응답만 손실)  V1 프롬프트까지 손실  V2 lr 5e-4  V3 NEFTune(alpha=5)
  + 과잉 일반화 점검: 수도와 무관한 질문 3개에도 JSON으로 답하는가?
원본 설명: TRL SFTTrainer로 SmolLM2-135M-Instruct에 'JSON 형식으로 답하기'를 가르친다.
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
OUT = os.path.join(os.environ.get("BUILDSPACE", "/tmp"), "tmp", "ch36_sft_var")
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


OFF = ["Who wrote Hamlet?", "What is 7 times 8?", "Say hello in Korean."]

def evaluate(model):
    model.eval(); ok_fmt = ok_ans = 0
    def gen(q):
        ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=30, do_sample=False)
        return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    for c, k in TEST:
        txt = gen(f"What is the capital of {c}?")
        try:
            j = json.loads(txt); ok_fmt += 1; ok_ans += int(j.get("capital", "").lower() == k.lower())
        except Exception:
            pass
    off = [gen(q) for q in OFF]
    n_json = sum(o.lstrip().startswith("{") for o in off)
    return ok_fmt, ok_ans, n_json, off[0]

VARIANTS = {"V0 기준          ": dict(),
            "V1 프롬프트도 손실": dict(completion_only_loss=False),
            "V2 lr 5e-4       ": dict(learning_rate=5e-4),
            "V3 NEFTune α=5   ": dict(neftune_noise_alpha=5)}
train = Dataset.from_list(make(PAIRS))
base0 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev)
f, a, nj, h = evaluate(base0)
print(f"학습 전            | 형식 {f}/8 정답 {a}/8 | 무관 질문 JSON {nj}/3 | Hamlet→ {h[:45]!r}")
for name, kw in VARIANTS.items():
    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev)
    args = dict(output_dir=OUT, num_train_epochs=2, per_device_train_batch_size=8, learning_rate=5e-5,
                logging_steps=3, save_strategy="no", report_to=[], completion_only_loss=True,
                max_length=128, seed=0, use_cpu=(dev == "cpu"), disable_tqdm=True)
    args.update(kw)
    tr = SFTTrainer(model=base, args=SFTConfig(**args), train_dataset=train, processing_class=tok)
    tr.train()
    losses = [h["loss"] for h in tr.state.log_history if "loss" in h]
    f, a, nj, h = evaluate(tr.model)
    print(f"{name} | 손실 {losses[0]:.3f}→{losses[-1]:.3f} | 형식 {f}/8 정답 {a}/8 | 무관 질문 JSON {nj}/3 | Hamlet→ {h[:45]!r}")
