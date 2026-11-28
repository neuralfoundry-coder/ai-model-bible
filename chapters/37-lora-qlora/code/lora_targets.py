"""37장 확장 실습: 같은 데이터로 LoRA 설정만 바꿔 검증 손실을 비교한다.
설정: (A) 어텐션 q,v만 r=16  (B) 모든 선형층 r=4  (C) 모든 선형층 r=16  (D) C + DoRA
모델: SmolLM2-135M-Instruct, MPS/CPU. 학습 16문항, 검증 6문항(처음 보는 질문).
실행: python lora_targets.py
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

M = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
S = " 🌱"
TRAIN = [(q + "이 뭐야?", a + "랍니다." + S) for q, a in [
    ("어텐션", "단어들이 서로를 얼마나 참고할지 정하는 장치"), ("LoRA", "큰 가중치는 얼리고 작은 행렬만 배우는 방법"),
    ("과적합", "연습 문제만 외워 새 문제를 못 푸는 상태"), ("토크나이저", "글을 조각 번호로 바꾸는 도구"),
    ("학습률", "한 번에 얼마나 크게 고칠지 정하는 보폭"), ("배치", "한 번에 함께 계산하는 예제 묶음"),
    ("손실 함수", "모델이 얼마나 틀렸는지 재는 자"), ("임베딩", "단어를 숫자 벡터로 바꾼 것"),
    ("드롭아웃", "학습 중 일부 뉴런을 잠시 꺼 두는 방법"), ("에폭", "데이터 전체를 한 바퀴 도는 것"),
    ("양자화", "숫자를 더 적은 비트로 줄여 저장하는 기술"), ("프롬프트", "모델에게 건네는 질문이나 지시문"),
    ("파인튜닝", "이미 배운 모델을 내 목적에 맞게 더 가르치는 일"), ("GPU", "곱셈을 한꺼번에 많이 하는 계산 장치"),
    ("정규화", "값의 크기를 고르게 맞춰 주는 처리"), ("체크포인트", "학습 중간에 저장해 둔 모델 상태"),
]]
VAL = [(q + "이 뭐야?", a + "랍니다." + S) for q, a in [
    ("기울기", "손실을 줄이려면 어느 쪽으로 가야 하는지 알려 주는 화살표"), ("옵티마이저", "기울기를 보고 가중치를 고치는 규칙"),
    ("데이터셋", "모델이 배우는 예제들의 모음"), ("추론", "다 배운 모델로 답을 만들어 내는 과정"),
    ("트랜스포머", "어텐션을 쌓아 만든 신경망 구조"), ("벤치마크", "모델 실력을 비교하는 시험지"),
]]
CONFIGS = {
    "A 어텐션 q,v  r=16": dict(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"]),
    "B 모든 선형층 r=4 ": dict(r=4, lora_alpha=8, target_modules="all-linear"),
    "C 모든 선형층 r=16": dict(r=16, lora_alpha=32, target_modules="all-linear"),
    "D C + DoRA        ": dict(r=16, lora_alpha=32, target_modules="all-linear", use_dora=True),
}
tok = AutoTokenizer.from_pretrained(M)


def encode(pairs):
    out = []
    for q, a in pairs:
        p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        pi = tok(p, add_special_tokens=False).input_ids
        ai = tok(a + tok.eos_token, add_special_tokens=False).input_ids
        out.append((torch.tensor(pi + ai)[None].to(DEV), torch.tensor([-100] * len(pi) + ai)[None].to(DEV)))
    return out


@torch.no_grad()
def eval_loss(model, data):
    model.eval()
    v = sum(model(input_ids=i, labels=l).loss.item() for i, l in data) / len(data)
    model.train()
    return v


tr, va = encode(TRAIN), encode(VAL)
for name, kw in CONFIGS.items():
    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float32).to(DEV)
    if name.startswith("A"):
        print(f"베이스 검증 손실: {eval_loss(base, va):.3f}")
    model = get_peft_model(base, LoraConfig(lora_dropout=0.05, task_type="CAUSAL_LM", **kw))
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)
    model.train(); log = []
    for step in range(96):  # 16문항 × 6에폭
        i, l = tr[step % len(tr)]
        model(input_ids=i, labels=l).loss.backward(); opt.step(); opt.zero_grad()
        if step in (31, 63, 95):
            log.append(f"ep{(step + 1) // 16}: 학습 {eval_loss(model, tr):.3f} / 검증 {eval_loss(model, va):.3f}")
    print(f"{name} 파라미터 {n:>9,} | " + " | ".join(log))
    if name.startswith("C"):
        model.eval()
        p = tok.apply_chat_template([{"role": "user", "content": "활성화 함수가 뭐야?"}], tokenize=False, add_generation_prompt=True)
        ids = tok(p, return_tensors="pt", add_special_tokens=False).to(DEV)
        g = model.generate(**ids, max_new_tokens=40, do_sample=False)
        print("   생성 예(C): 활성화 함수가 뭐야? →", tok.decode(g[0, ids.input_ids.shape[1]:], skip_special_tokens=True))
