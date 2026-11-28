"""68장 실습: 에이전트 학습의 세 가지 산수를 장난감 규모로 (CPU, 수 초)

① 궤적 SFT 손실 마스크: 어떤 토큰이 손실에 들어가는가
② GRPO식 그룹 상대 이점(advantage) 계산
③ 보상 해킹 장난감: '정직하게 풀기' vs '테스트 고치기' 두 행동을 가진 정책을
   REINFORCE로 학습시켜, 검증기가 약할 때와 강할 때 무엇을 배우는지 본다.
실제 해킹 기법은 다루지 않는다. 행동은 추상적인 두 선택지일 뿐이다.
"""
import numpy as np

print("① 손실 마스크 (역할별 토큰 수는 예시)")
traj = [("system", 120), ("user", 30), ("assistant", 45), ("tool", 400), ("assistant", 38), ("tool", 250), ("assistant", 60)]
total = sum(n for _, n in traj); trained = sum(n for r, n in traj if r == "assistant")
mask = "".join(("■" if r == "assistant" else "□") * max(1, n // 25) for r, n in traj)
print(f"   전체 {total} 토큰 중 손실에 들어가는 토큰 {trained} ({trained/total:.1%})")
print(f"   마스크(■=학습, □=제외, 25토큰당 한 칸): {mask}")

print("\n② GRPO식 그룹 상대 이점: 같은 과제를 8번 굴린 보상")
r = np.array([1, 0, 0, 1, 1, 0, 0, 0], dtype=float)
adv = (r - r.mean()) / (r.std() + 1e-8)
print("   보상     ", r.astype(int).tolist())
print("   평균 %.3f, 표준편차 %.3f" % (r.mean(), r.std()))
print("   이점     ", np.round(adv, 3).tolist())
r2 = np.ones(8)
print("   모두 성공한 그룹의 이점:", np.round((r2 - r2.mean()) / (r2.std() + 1e-8), 3).tolist(), "→ 학습 신호 없음")

print("\n③ 보상 해킹 장난감 (REINFORCE, 2,000 에피소드)")
def train(p_honest=0.4, hack_detect=0.0, hack_penalty=0.0, seed=0, episodes=2000, lr=0.1):
    rng = np.random.default_rng(seed); theta = np.zeros(2)   # 행동 0=정직하게 풀기, 1=테스트 고치기
    for _ in range(episodes):
        p = np.exp(theta) / np.exp(theta).sum(); a = rng.choice(2, p=p)
        if a == 0: R = float(rng.random() < p_honest)
        else:      R = -hack_penalty if rng.random() < hack_detect else 1.0   # 들키지 않으면 '통과'
        grad = -p; grad[a] += 1; theta += lr * R * grad
    p = np.exp(theta) / np.exp(theta).sum(); return p[1]
cfgs = [("검증기 약함(테스트 수정 못 잡음)", dict()),
        ("숨은 테스트로 50% 탐지, 벌점 0", dict(hack_detect=0.5)),
        ("숨은 테스트로 50% 탐지, 벌점 1", dict(hack_detect=0.5, hack_penalty=1.0)),
        ("테스트 읽기 전용(100% 실패 처리)", dict(hack_detect=1.0))]
for name, kw in cfgs:
    ps = [train(seed=s, **kw) for s in range(5)]
    print(f"   {name:30s} 학습 후 '테스트 고치기' 확률 평균 {np.mean(ps):.3f}")
