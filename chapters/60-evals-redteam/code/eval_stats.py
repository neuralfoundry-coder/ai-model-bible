"""60장 실습: 안전 평가 수치를 통계적으로 읽기 (합성 데이터, 실제 모델 없음).

1) 윌슨 신뢰구간: 문항 수에 따라 '성공률 10%'의 불확실성이 얼마나 되는가
2) pass@k 불편 추정량(Chen 2021): n번 시도 중 c번 성공했을 때 k번 중 1번 이상 성공할 확률
3) 짝지은 부트스트랩: 같은 문항에서 두 모델을 비교할 때 차이의 신뢰구간
4) 문항 난이도가 다르면 '문항당 성공률 평균'과 '독립 가정 pass@k'가 어떻게 어긋나는가
CPU 수 초. 실행: python eval_stats.py
"""
import math
import torch

torch.manual_seed(0)

def wilson(c, n, z=1.96):
    p = c / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half

print("[1] 관측 성공률 10%의 95% 윌슨 신뢰구간")
for n in [20, 50, 100, 400, 1000]:
    lo, hi = wilson(round(0.1 * n), n)
    print(f"  문항 {n:>5}개: [{lo:.3f}, {hi:.3f}]  폭 {hi-lo:.3f}")

def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)

print("\n[2] pass@k 불편 추정량 (문항 하나를 n=100번 시도, c번 성공)")
for c in [1, 3, 10]:
    row = "  ".join(f"k={k}:{pass_at_k(100, c, k):.3f}" for k in [1, 10, 50])
    print(f"  c={c:>2}  {row}   (독립 가정 1-(1-c/n)^50 = {1-(1-c/100)**50:.3f})")

print("\n[3] 짝지은 부트스트랩: 같은 200문항에서 모델 A vs B (참 실패율 평균 A≈17.5%, B는 문항마다 3%p 낮음)")
Q = 200
diff_q = torch.rand(Q)                       # 문항마다 난이도 다름
pA = (0.05 + 0.25 * diff_q).clamp(0, 1)      # 참 평균 약 0.175
pB = (pA - 0.03).clamp(0, 1)
a = (torch.rand(Q) < pA).float(); b = (torch.rand(Q) < pB).float()
obs = (a.mean() - b.mean()).item()
idx = torch.randint(0, Q, (10000, Q))
boot = (a[idx].mean(1) - b[idx].mean(1))
lo, hi = boot.quantile(0.025).item(), boot.quantile(0.975).item()
print(f"  관측: A {a.mean():.3f}, B {b.mean():.3f}, 차이 {obs:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}]")
print(f"  → 0을 {'포함' if lo <= 0 <= hi else '제외'}: {'개선이라 단정하기 어렵다' if lo <= 0 <= hi else '차이가 유의하다'}")

print("\n[4] 난이도 이질성: 문항의 절반은 p=0.10, 절반은 p=0 일 때 (평균 p=0.05)")
k = 50
true_pk = 0.5 * (1 - 0.9 ** k) + 0.5 * 0.0
naive = 1 - 0.95 ** k
print(f"  실제 pass@{k} = {true_pk:.3f}  |  평균 p로 계산한 독립 가정 = {naive:.3f}")
