"""40장 보조 실습 2: 장황함 편향이 있는 AI 판정자의 라벨로 보상 모델을 학습하면 무엇을 배우나 (순수 파이썬, 수 초).
답마다 '실제 품질' q와 '길이' L(표준화)이 있다. 사람은 q만 보고, AI 판정자는 q + λ·L + 잡음으로 고른다.
판정 라벨로 브래들리-테리 보상 모델 r = w_q·q + w_L·L 을 경사하강으로 학습하고, 사람 선호와의 일치율을 잰다.
실행: python rlaif_bias_sim.py
"""
import math, random
random.seed(0)
def sample():
    q = random.gauss(0, 1); L = 0.5 * q + random.gauss(0, 1)   # 좋은 답이 조금 더 긴 경향
    return q, L
pairs = [(sample(), sample()) for _ in range(4000)]
test = [(sample(), sample()) for _ in range(4000)]
def judge(a, b, lam, noise=0.5):
    sa = a[0] + lam * a[1] + random.gauss(0, noise); sb = b[0] + lam * b[1] + random.gauss(0, noise)
    return 1 if sa > sb else 0
def fit(labels, data, epochs=30, lr=0.05):
    wq = wL = 0.0
    for _ in range(epochs):
        for (a, b), y in zip(data, labels):
            d = wq * (a[0] - b[0]) + wL * (a[1] - b[1])
            p = 1 / (1 + math.exp(-d)); g = y - p
            wq += lr * g * (a[0] - b[0]); wL += lr * g * (a[1] - b[1])
    return wq, wL
def human_agree(wq, wL):
    ok = 0
    for a, b in test:
        ok += ((wq * a[0] + wL * a[1]) > (wq * b[0] + wL * b[1])) == (a[0] > b[0])
    return ok / len(test)
print("λ(장황함 편향)   판정자-사람 일치   학습된 w_q   w_L   보상모델-사람 일치   'w_L/w_q'")
for lam in (0.0, 0.3, 1.0):
    labels = [judge(a, b, lam) for a, b in pairs]
    agree = sum(y == (a[0] > b[0]) for (a, b), y in zip(pairs, labels)) / len(pairs)
    wq, wL = fit(labels, pairs)
    print(f"  {lam:3.1f}            {agree:.3f}           {wq:5.2f}   {wL:5.2f}      {human_agree(wq, wL):.3f}          {wL/wq:5.2f}")
# 순서 교차·확신 필터: 두 번 물어 일치한 쌍만 사용 (λ=1.0)
lam = 1.0
kept = [(p, y1) for p in pairs for y1, y2 in [(judge(*p, lam), judge(*p, lam))] if y1 == y2]
agree = sum(y == (a[0] > b[0]) for (a, b), y in kept) / len(kept)
print(f"λ=1.0에서 두 번 판정이 일치한 쌍만 사용: {len(kept)}/{len(pairs)}쌍 남음, 판정자-사람 일치 {agree:.3f}")
print("  → 잡음은 걸러지지만 '일관된' 편향(길이 선호)은 그대로 남는다")
