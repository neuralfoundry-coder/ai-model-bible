"""37장 실습: (1) LoRA 층을 직접 구현하고 (2) Hugging Face PEFT로 소형 LLM에 한국어 말투를 가르친다.
기본 설정: SmolLM2-135M-Instruct. Apple 실리콘(MPS)/CUDA에서 수 분, CPU에서는 더 오래 걸린다.  GPU가 있으면 --qlora 로 4bit QLoRA (bitsandbytes 필요).
실행: python lora_finetune.py [--model 이름] [--steps N] [--qlora]
"""
import argparse
import math
import torch
import torch.nn as nn

torch.manual_seed(0)


# ── (1) LoRA를 처음부터 ─────────────────────────────────────────
class LoRALinear(nn.Module):
    """h = W x + (alpha/r) · B A x ;  W는 얼리고 A, B만 학습"""

    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # 0으로 시작 → 처음엔 원래 모델과 동일
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.drop(x) @ self.A.T @ self.B.T * self.scale

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        self.base.weight += self.scale * self.B @ self.A
        return self.base


def demo_scratch():
    d = 512
    base = nn.Linear(d, d)
    target = nn.Linear(d, d)
    with torch.no_grad():   # 목표 = 원래 가중치 + 저랭크 변화
        target.weight.copy_(base.weight + 0.05 * torch.randn(d, 4) @ torch.randn(4, d))
        target.bias.copy_(base.bias)
    lora = LoRALinear(base, r=8)
    trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    print(f"[scratch] 학습 파라미터 {trainable:,} / 전체 {d * d + d:,} ({trainable / (d * d) :.1%})")
    opt = torch.optim.Adam([lora.A, lora.B], lr=1e-2)
    for step in range(301):
        x = torch.randn(64, d)
        loss = ((lora(x) - target(x)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            print(f"  step {step:3d}  mse {loss.item():.5f}")
    merged = lora.merge()
    x = torch.randn(8, d)
    print("  병합 후 오차:", f"{(merged(x) - target(x)).abs().mean().item():.4f}")


# ── (2) PEFT로 실제 LLM 미세조정 ─────────────────────────────────
DATA = [  # 목표: 모든 답을 '바이블 선생님' 말투로 ("~랍니다. 🌱")
    ("어텐션이 뭐야?", "문장 속 단어들이 서로를 얼마나 참고할지 정하는 장치랍니다. 🌱"),
    ("LoRA가 뭐야?", "큰 가중치는 얼려 두고 작은 행렬 두 개만 학습하는 방법이랍니다. 🌱"),
    ("과적합이 뭐야?", "연습 문제만 외워서 새 문제를 못 푸는 상태랍니다. 🌱"),
    ("토크나이저가 뭐야?", "글을 모델이 읽을 수 있는 조각 번호로 바꾸는 도구랍니다. 🌱"),
    ("학습률이 뭐야?", "한 번에 얼마나 크게 고칠지 정하는 보폭이랍니다. 🌱"),
    ("GPU는 왜 필요해?", "수많은 곱셈을 한꺼번에 처리해 학습을 빠르게 해 주기 때문이랍니다. 🌱"),
]


def peft_finetune(model_name, steps, qlora):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(model_name)
    kw = {}
    if qlora:  # GPU 전용: 4bit NF4 + 이중 양자화 [Dettmers 2023]
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
    if not qlora:  # CUDA > Apple MPS > CPU 순으로 자동 선택
        model.to("cuda" if torch.cuda.is_available() else
                 "mps" if torch.backends.mps.is_available() else "cpu")
    if qlora:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)

    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    # 채팅 템플릿으로 감싸고, 답변 부분에만 손실을 준다 (프롬프트는 -100으로 마스킹)
    examples = []
    for q, a in DATA:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                         add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        a_ids = tok(a + tok.eos_token, add_special_tokens=False).input_ids
        examples.append((torch.tensor(p_ids + a_ids), torch.tensor([-100] * len(p_ids) + a_ids)))

    dev = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4 * 5)
    model.train()
    for step in range(steps):
        ids, labels = examples[step % len(examples)]
        out = model(input_ids=ids[None].to(dev), labels=labels[None].to(dev))
        out.loss.backward(); opt.step(); opt.zero_grad()
        if step % 20 == 0 or step == steps - 1:
            print(f"  step {step:3d}  loss {out.loss.item():.3f}")

    model.eval()
    for q in ["임베딩이 뭐야?", "어텐션이 뭐야?"]:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                         add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
        gen = model.generate(**ids, max_new_tokens=40, do_sample=False)
        print(f"Q: {q}\nA: {tok.decode(gen[0, ids.input_ids.shape[1]:], skip_special_tokens=True)}\n")

    model.save_pretrained("lora-adapter")  # 수 MB의 어댑터만 저장된다
    return out.loss.item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--qlora", action="store_true")
    a = ap.parse_args()
    demo_scratch()
    final = peft_finetune(a.model, a.steps, a.qlora)
    assert final < 1.0, "학습 손실이 충분히 내려가지 않았습니다"
