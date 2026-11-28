"""28장 변형 실험: 모델 붕괴(model collapse)의 장난감 모형 (numpy, 1초).

'모델' = 단어 빈도 분포(유니그램). 세대마다 이전 세대 모델이 생성한 문장 N개로 빈도를 다시 추정한다.
한 번이라도 표본에 안 뽑힌 드문 단어는 확률 0이 되어 영원히 사라진다 → 분포의 꼬리가 깎인다.
실제 데이터를 일부(mix) 섞으면 꼬리가 유지되는지도 비교한다.
"""
import numpy as np

V, N, GEN = 1000, 5000, 10
rank = np.arange(1, V + 1); true = (1 / rank) / (1 / rank).sum()          # 지프 분포(실제 언어와 비슷한 긴 꼬리)
rng = np.random.default_rng(0)

def run(mix):
    p = true.copy(); out = []
    for g in range(GEN + 1):
        out.append(((p > 0).sum(), -(p[p > 0] * np.log(p[p > 0])).sum()))
        n_real = int(N * mix)
        sample = np.concatenate([rng.choice(V, N - n_real, p=p), rng.choice(V, n_real, p=true)])
        p = np.bincount(sample, minlength=V) / N
    return out

print(f"어휘 {V}개, 세대당 표본 {N}개, 실제 분포 엔트로피 {-(true*np.log(true)).sum():.3f} 나트")
print("세대 | 합성만: 살아남은 단어 / 엔트로피 | 실제 10% 섞음: 살아남은 단어 / 엔트로피")
a, b = run(0.0), run(0.1)
for g in range(0, GEN + 1, 2):
    print(f" {g:3d} |        {a[g][0]:4d} / {a[g][1]:.3f}          |            {b[g][0]:4d} / {b[g][1]:.3f}")
