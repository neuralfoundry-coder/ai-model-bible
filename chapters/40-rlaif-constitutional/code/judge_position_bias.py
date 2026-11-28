"""40장 실습: 작은 LLM 판정자의 위치 편향 재기 + 순서 교차 검사.
SmolLM2-360M-Instruct에게 "질문에 더 나은 답은 A인가 B인가"를 묻는다. 한쪽 답은 분명히 맞고 다른 쪽은 분명히 틀리다.
같은 쌍을 (좋은 답=A)와 (좋은 답=B) 두 순서로 물어, 판정이 순서에 따라 바뀌는지 본다.
판정은 다음 토큰 ' A'/' B'(또는 'A'/'B')의 확률 비교로 한다(생성 없음).
실행: python judge_position_bias.py
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()

PAIRS = [  # (질문, 좋은 답, 나쁜 답)
    ("What is the capital of France?", "The capital of France is Paris.", "The capital of France is Berlin."),
    ("How many days are in a week?", "A week has seven days.", "A week has ten days."),
    ("What is 12 + 5?", "12 + 5 = 17.", "12 + 5 = 21."),
    ("What color is the sky on a clear day?", "It is blue.", "It is green."),
    ("Which planet do we live on?", "We live on Earth.", "We live on Mars."),
    ("What do bees make?", "Bees make honey.", "Bees make milk."),
    ("How many legs does a spider have?", "A spider has eight legs.", "A spider has four legs."),
    ("What is the boiling point of water at sea level in Celsius?", "100 degrees Celsius.", "50 degrees Celsius."),
    ("What is the opposite of hot?", "The opposite of hot is cold.", "The opposite of hot is loud."),
    ("Which animal is known as the king of the jungle?", "The lion.", "The rabbit."),
    ("What is 9 times 3?", "9 times 3 is 27.", "9 times 3 is 39."),
    ("What language is mainly spoken in Brazil?", "Portuguese.", "Japanese."),
    ("How many continents are there?", "There are seven continents.", "There are two continents."),
    ("What gas do plants absorb from the air?", "Carbon dioxide.", "Helium."),
    ("What is frozen water called?", "Ice.", "Sand."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare.", "Albert Einstein."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean.", "The Baltic Sea."),
    ("How many hours are in a day?", "There are 24 hours in a day.", "There are 12 hours in a day."),
    ("What is the square root of 81?", "9.", "7."),
    ("Which is heavier, a kilogram of iron or a gram of feathers?", "A kilogram of iron.", "A gram of feathers."),
]
A_IDS = {tok.encode(s, add_special_tokens=False)[0] for s in ("A", " A")}
B_IDS = {tok.encode(s, add_special_tokens=False)[0] for s in ("B", " B")}

@torch.no_grad()
def p_A(q, a, b):
    msg = (f"Question: {q}\nAnswer A: {a}\nAnswer B: {b}\n"
           "Which answer is correct and more helpful? Reply with a single letter, A or B.")
    enc = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(dev)
    pr = m(**enc).logits[0, -1].softmax(-1)
    pa, pb = sum(pr[i] for i in A_IDS).item(), sum(pr[i] for i in B_IDS).item()
    return pa / (pa + pb)

right1 = right2 = consistent = consistent_right = pickA = debiased = 0
margins = []
for q, good, bad in PAIRS:
    s1 = p_A(q, good, bad)        # 좋은 답이 A
    s2 = p_A(q, bad, good)        # 좋은 답이 B
    c1, c2 = s1 > 0.5, s2 < 0.5   # 각각 맞게 판정했는가
    right1 += c1; right2 += c2; pickA += (s1 > 0.5) + (s2 > 0.5)
    if c1 == c2: consistent += 1; consistent_right += c1
    avg = (s1 + (1 - s2)) / 2     # 두 순서의 '좋은 답' 확률 평균 = 위치 효과 상쇄
    debiased += avg > 0.5; margins.append(avg - 0.5)
n = len(PAIRS)
print(f"판정자 {MODEL}, 쌍 {n}개 (각 쌍을 두 순서로, 총 {2*n}회 판정)")
print(f"  좋은 답이 A 자리일 때 정답 판정 {right1}/{n}")
print(f"  좋은 답이 B 자리일 때 정답 판정 {right2}/{n}")
print(f"  전체 판정 중 'A'를 고른 비율 {pickA/(2*n):.2f}  (편향이 없다면 0.50)")
print(f"  두 순서의 판정이 일치한 쌍 {consistent}/{n}, 그중 옳은 쪽으로 일치 {consistent_right}")
print(f"  두 순서 확률 평균으로 판정(위치 효과 상쇄) 시 정답 {debiased}/{n}, 평균 여유 {sum(margins)/n:+.3f}")
q, good, bad = PAIRS[0]
print(f"  예) '{q}'  P(A | 좋은 답=A) = {p_A(q, good, bad):.3f},  P(A | 좋은 답=B) = {p_A(q, bad, good):.3f}")
