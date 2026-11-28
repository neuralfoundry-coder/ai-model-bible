"""59장 실습: 최선-선택(best-of-n)으로 보는 굿하트의 법칙.

진짜 품질 U ~ N(0,1). 대리 보상(보상 모델 점수) R = U + 오차.
후보 n개 중 R이 가장 큰 것을 고르면(최적화 압력 = n), 고른 후보의 U는 어떻게 되는가?
  - 오차가 가벼운 꼬리(정규분포)면: U는 n과 함께 (점점 느리게) 오른다  → 회귀적 굿하트
  - 오차가 무거운 꼬리(자유도 2의 t분포)면: n이 커질수록 '오차가 큰 후보'가 뽑혀 U가 다시 0으로 돌아간다 → 극단적 굿하트
best-of-n 은 초기 정책과의 KL ≈ log n - (n-1)/n 이므로 가로축을 KL로도 읽을 수 있다.
CPU 수 초. 실행: python goodhart_bon.py
"""
import math
import torch

torch.manual_seed(0)
TRIALS = 4000

def bon(n, noise):
    U = torch.randn(TRIALS, n)
    if noise == "gauss":
        E = torch.randn(TRIALS, n)
    else:  # 자유도 2의 t분포: 평균은 있지만 분산이 무한한 무거운 꼬리
        E = torch.distributions.StudentT(2.0).sample((TRIALS, n))
    R = U + E
    i = R.argmax(1, keepdim=True)
    return R.gather(1, i).mean().item(), U.gather(1, i).mean().item()

print(f"{'n':>6} {'KL(nats)':>8} | {'정규오차: R':>10} {'U':>6} | {'무거운꼬리: R':>12} {'U':>6}")
for n in [1, 2, 4, 16, 64, 256, 1024, 4096]:
    kl = math.log(n) - (n - 1) / n
    rg, ug = bon(n, "gauss")
    rt, ut = bon(n, "t")
    print(f"{n:>6} {kl:>8.2f} | {rg:>10.2f} {ug:>6.2f} | {rt:>12.2f} {ut:>6.2f}")
