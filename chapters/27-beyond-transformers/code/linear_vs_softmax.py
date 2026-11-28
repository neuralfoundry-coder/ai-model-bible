"""27장 실습: 선형 어텐션은 '병렬(학습)'과 '순환(생성)' 두 얼굴을 가진다.
① 선형 어텐션의 병렬 계산과 순환 계산이 같은 답을 내는지
② 생성할 때 들고 다니는 기억의 크기: 소프트맥스(KV 캐시, 길이에 비례) vs 선형(고정 크기 상태)
③ 게이트(망각)를 넣은 순환: 오래된 기억이 지수적으로 흐려지는 모습
CPU에서 수 초. 실행: python linear_vs_softmax.py
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
T, d = 64, 16
q, k, v = torch.randn(T, d), torch.randn(T, d), torch.randn(T, d)
phi = lambda x: F.elu(x) + 1                     # 양수 특성 맵 [Katharopoulos 2020]

# ① 병렬형: (φ(Q)φ(K)ᵀ ⊙ 인과마스크) V  — 학습 때처럼 한 번에
A = phi(q) @ phi(k).T
A = A * torch.tril(torch.ones(T, T))
par = (A @ v) / A.sum(-1, keepdim=True)

# ① 순환형: 상태 S(d×d)와 정규화 z(d)만 갱신 — 생성 때처럼 한 토큰씩
S, z, rec = torch.zeros(d, d), torch.zeros(d), []
for t in range(T):
    S = S + phi(k[t])[:, None] * v[t][None, :]   # 기억장에 (키 ⊗ 값) 덧쓰기
    z = z + phi(k[t])
    rec.append((phi(q[t]) @ S) / (phi(q[t]) @ z))
rec = torch.stack(rec)
print(f"① 병렬형 vs 순환형 최대 오차: {(par - rec).abs().max():.2e}")

# ② 기억 크기 비교 (층 하나·헤드 하나 기준, 숫자 개수)
print("② 생성 중 들고 다니는 기억 (숫자 개수, d=128)")
for n in (1_000, 10_000, 100_000):
    print(f"   토큰 {n:>7,}개: 소프트맥스 KV 캐시 {2 * n * 128:>12,}  |  선형 상태 {128 * 128 + 128:>7,}")

# ③ 망각 게이트: S ← a·S + kᵀv  (a<1 이면 오래된 기억이 흐려짐)
for a in (1.0, 0.95, 0.8):
    w = [a ** (T - 1 - t) for t in range(T)]
    print(f"③ 게이트 a={a:<4}: 63토큰 전 기억의 남은 비중 {w[0]:.4f}, 8토큰 전 {w[-9]:.3f}")
