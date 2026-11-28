"""72장 실습: 로짓 노출이 왜 공격 표면인가 — 은닉 차원 추정의 원리 (교육용 장난감 모델)

[Carlini 2024]의 핵심 관찰을 작은 무작위 모델로 재현한다:
마지막 층이 logits = W h (W: [V, d], d << V) 이면, 여러 입력에 대한 로짓 벡터를 모은
행렬의 랭크는 최대 d 이다. 따라서 특잇값이 d번째 이후 급락하는 지점에서 d가 드러난다.
실제 서비스에 질의하지 않으며, 로짓을 반올림·상위 k개만 공개할 때 신호가 어떻게 약해지는지도 본다.
"""
import numpy as np

rng = np.random.default_rng(0)
V, d, n_query = 2000, 64, 300                    # 어휘 2000, 은닉 차원 64, 질의 300회
W = rng.normal(0, 1, (V, d)) / np.sqrt(d)
H = np.tanh(rng.normal(0, 1, (n_query, d)))      # 질의마다 다른 은닉 상태
L = H @ W.T                                       # [n_query, V] 전체 로짓

def est_dim(M, tol=1e-3):
    s = np.linalg.svd(M - M.mean(1, keepdims=True), compute_uv=False)
    return int((s / s[0] > tol).sum()), s

def show(name, M):
    k, s = est_dim(M)
    print(f"{name:32s} 추정 차원={k:4d}  s[{d-1}]/s0={s[d-1]/s[0]:.2e}  s[{d}]/s0={s[d]/s[0]:.2e}")

show("전체 로짓 공개", L)
show("소수 둘째 자리 반올림", np.round(L, 2))
show("소수 첫째 자리 반올림", np.round(L, 1))
top = np.full_like(L, np.nan); idx = np.argsort(-L, 1)[:, :5]
np.put_along_axis(top, idx, np.take_along_axis(L, idx, 1), 1)
print(f"{'상위 5개 로짓만 공개':32s} 질의당 관측 가능한 값 5/{V} → 행렬 대부분이 비어 SVD 직접 적용 불가")
