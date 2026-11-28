"""35장 확장 실습: (A) 퓨샷 수에 따른 점수 변화 (B) 문항별 쌍체 비교와 부트스트랩 신뢰구간
(C) pass@k 불편 추정량 (D) 쌍대 투표에서 Bradley–Terry 점수 추정. CPU 수 분."""
import time, math, random, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import numpy as np, lm_eval

A, B = "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B"
def ev(m, shots):
    out = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={m},dtype=float32", tasks=["arc_easy"],
                                  num_fewshot=shots, limit=200, device="cpu", batch_size=16, log_samples=True,
                                  random_seed=0, numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0)
    s = sorted(out["samples"]["arc_easy"], key=lambda x: x["doc_id"])
    return np.array([x["acc"] for x in s]), np.array([x["acc_norm"] for x in s])
t0 = time.time()
print("[A] ARC-Easy 200문항, 퓨샷 수에 따른 점수")
res = {}
for m in (A, B):
    for k in (0, 5):
        acc, nrm = ev(m, k); res[(m, k)] = acc
        print(f"  {m:28s} {k}-샷: acc {acc.mean():.3f}, acc_norm {nrm.mean():.3f}")
print(f"  ({time.time()-t0:.0f}s)")

print("\n[B] 0-샷 문항별 쌍체 비교 (B - A)")
a, b = res[(A, 0)], res[(B, 0)]
d = b - a
print(f"  둘 다 맞음 {int(((a==1)&(b==1)).sum())}, 둘 다 틀림 {int(((a==0)&(b==0)).sum())}, "
      f"B만 맞음 {int(((a==0)&(b==1)).sum())}, A만 맞음 {int(((a==1)&(b==0)).sum())}")
se_unpaired = math.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
se_paired = d.std(ddof=1) / math.sqrt(len(d))
print(f"  차이 {d.mean():+.3f}, 비쌍체 SE {se_unpaired:.3f}, 쌍체 SE {se_paired:.3f}")
rng = np.random.default_rng(0)
boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"  부트스트랩 95% 신뢰구간 [{lo:+.3f}, {hi:+.3f}]")

print("\n[C] pass@k 불편 추정량: n개 샘플 중 c개 통과")
def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)
for n, c in [(10, 1), (10, 3), (200, 13)]:
    print(f"  n={n:3d}, c={c:2d}: " + ", ".join(f"pass@{k}={pass_at_k(n,c,k):.3f}" for k in (1, 5, 10)))

print("\n[D] 쌍대 투표 → Bradley–Terry 점수 (참 실력 0, 100, 200, 300 Elo 척도의 가상 모델)")
random.seed(0); true = [0, 100, 200, 300]; votes = []
for _ in range(4000):
    i, j = random.sample(range(4), 2)
    p = 1 / (1 + 10 ** ((true[j] - true[i]) / 400)); votes.append((i, j) if random.random() < p else (j, i))
th = np.zeros(4)
for _ in range(2000):                                   # 로지스틱 우도의 경사 상승
    g = np.zeros(4)
    for w, l in votes:
        p = 1 / (1 + 10 ** ((th[l] - th[w]) / 400)); g[w] += 1 - p; g[l] -= 1 - p
    th += 4.0 * g / len(votes) * 400 / math.log(10); th -= th[0]
print("  추정 점수(모델0=0 기준):", [round(x) for x in th])
wins = [sum(1 for w, l in votes if w == k) for k in range(4)]
print("  모델별 승 수:", wins, f"/ 총 {len(votes)}표")
print(f"\n총 {time.time()-t0:.0f}s")
