"""27장 확장 실습 (도전 과제 ①②의 답)
④ 망각 게이트를 넣은 선형 어텐션: 병렬형(가중치 a^(t-j) 행렬) vs 순환형이 같은 답인가
⑤ 연관 회상: 키-값 쌍 N개를 '일기장'에 적은 뒤 키로 값을 찾아올 수 있나
   - 소프트맥스 어텐션(서재: 쌍을 전부 보관)
   - 선형 어텐션(덧쓰기 S += k vᵀ)
   - 델타 규칙(고쳐 쓰기 S += β k (v - Sᵀk)ᵀ)
⑥ 선택적 SSM의 이산화: Δ 에 따라 '기억 유지 비율' exp(Δ·A) 가 어떻게 변하나
학습 없이 CPU에서 수 초. 실행: python -I recall_capacity.py
"""
import math

import torch
import torch.nn.functional as F

torch.manual_seed(0)

# ④ ---------------------------------------------------------------
T, d, a = 64, 16, 0.9
q, k, v = torch.randn(T, d), torch.randn(T, d), torch.randn(T, d)
phi = lambda x: F.elu(x) + 1
idx = torch.arange(T)
decay = (a ** (idx[:, None] - idx[None, :]).clamp(min=0).float()) * torch.tril(torch.ones(T, T))
A = (phi(q) @ phi(k).T) * decay                     # 병렬형: 인과마스크 대신 a^(t-j) 가중
par = (A @ v) / A.sum(-1, keepdim=True)
S, z, rec = torch.zeros(d, d), torch.zeros(d), []
for t in range(T):                                  # 순환형: S ← a·S + φ(k)vᵀ
    S = a * S + phi(k[t])[:, None] * v[t][None, :]
    z = a * z + phi(k[t])
    rec.append((phi(q[t]) @ S) / (phi(q[t]) @ z))
print(f"④ 게이트 a={a}: 병렬형 vs 순환형 최대 오차 {(par - torch.stack(rec)).abs().max():.2e}")


# ⑤ ---------------------------------------------------------------
def recall(dk, n, method, trials=20):
    correct = 0
    for _ in range(trials):
        keys = F.normalize(torch.randn(n, dk), dim=-1)
        vals = F.normalize(torch.randn(n, 64), dim=-1)
        if method == "softmax":                     # 모든 쌍을 보관 → 질의와 가장 닮은 키에 집중
            att = (keys @ keys.T * 20).softmax(-1)
            out = att @ vals
        else:
            S = torch.zeros(dk, 64)
            for i in range(n):
                if method == "linear":
                    S = S + keys[i][:, None] * vals[i][None]
                else:                               # delta: 지금 기억과 정답의 차이만큼만 고친다
                    S = S + keys[i][:, None] * (vals[i] - keys[i] @ S)[None]
            out = keys @ S
        pred = (F.normalize(out, dim=-1) @ vals.T).argmax(-1)
        correct += (pred == torch.arange(n)).sum().item()
    return correct / (trials * n)


print("\n⑤ 연관 회상 정확도 (키-값 쌍 32개, 값 64차원, 20회 평균)")
print("   키 차원 d | 소프트맥스 | 선형(덧쓰기) | 델타 규칙 | 상태 크기 d×64")
for dk in (8, 16, 32, 64, 128):
    r = [recall(dk, 32, m) for m in ("softmax", "linear", "delta")]
    print(f"   {dk:9d} | {r[0]:10.2f} | {r[1]:12.2f} | {r[2]:9.2f} | {dk * 64:,}")

print("\n⑤' 키 차원 32 고정, 쌍 개수를 늘리면")
for n in (8, 16, 32, 64, 128):
    r = [recall(32, n, m) for m in ("softmax", "linear", "delta")]
    print(f"   쌍 {n:4d}개 | 소프트맥스 {r[0]:.2f} | 선형 {r[1]:.2f} | 델타 {r[2]:.2f}")

# ⑤'' 값 바꾸기: 앞의 쌍 일부가 나중에 새 값으로 '갱신'될 때 최신 값을 찾아오나
def recall_update(dk=64, n=16, m=8, trials=20):
    res = {"softmax": 0, "linear": 0, "delta": 0}
    for _ in range(trials):
        keys = F.normalize(torch.randn(n, dk), dim=-1)
        old = F.normalize(torch.randn(n, 64), dim=-1)
        new = F.normalize(torch.randn(m, 64), dim=-1)
        seq_k = torch.cat([keys, keys[:m]])          # 앞의 m개 키가 다시 등장
        seq_v = torch.cat([old, new])
        truth = torch.cat([new, old[m:]])            # 정답 = 각 키의 '최신' 값
        cands = torch.cat([old, new])                # 후보: 옛 값과 새 값 모두
        for method in res:
            if method == "softmax":
                out = (keys @ seq_k.T * 20).softmax(-1) @ seq_v
            else:
                S = torch.zeros(dk, 64)
                for kk, vv in zip(seq_k, seq_v):
                    S = S + kk[:, None] * ((vv - kk @ S) if method == "delta" else vv)[None]
                out = keys @ S
            pred = cands[(F.normalize(out, dim=-1) @ cands.T).argmax(-1)]
            res[method] += (pred == truth).all(-1).float().sum().item()
    return {kk: vv / (trials * n) for kk, vv in res.items()}


r = recall_update()
print(f"\n⑤'' 값 갱신 과제 (키 64차원, 쌍 16개 중 8개를 새 값으로 다시 기록, 최신 값 회상 정확도)")
print(f"   소프트맥스 {r['softmax']:.2f} | 선형(덧쓰기) {r['linear']:.2f} | 델타 규칙 {r['delta']:.2f}")

# ⑥ ---------------------------------------------------------------
print("\n⑥ 선택적 SSM 이산화: 상태 유지 비율 exp(Δ·A), A = -1")
for delta in (0.01, 0.1, 1.0, 5.0):
    keep = math.exp(-delta)
    print(f"   Δ={delta:<5}: 이전 상태 유지 {keep:.4f}, 새 입력 반영 {1 - keep:.4f}")
