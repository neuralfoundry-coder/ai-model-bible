"""3장 실습: 놀람도·엔트로피·교차엔트로피·KL을 직접 구현하고 PyTorch와 비교."""
import math
import torch
import torch.nn.functional as F

def surprise(p): return -math.log2(p)
for name, p in [("동전 앞면", 0.5), ("주사위 6", 1/6), ("로또 1등", 1/8_145_060)]:
    print(f"{name:8s} p={p:.2e}  놀람도 {surprise(p):6.2f} bit")

def entropy(p): return -sum(pi * math.log2(pi) for pi in p if pi > 0)
print("공정한 동전 H =", round(entropy([0.5, 0.5]), 3), "bit;  찌그러진 동전(0.9) H =",
      round(entropy([0.9, 0.1]), 3), "bit")

# 교차엔트로피 직접 구현 (log-sum-exp 안정화)
def my_cross_entropy(logits, target):
    m = logits.max(dim=-1, keepdim=True).values
    logsumexp = m.squeeze(-1) + torch.log(torch.exp(logits - m).sum(-1))
    return (logsumexp - logits.gather(-1, target[:, None]).squeeze(-1)).mean()

torch.manual_seed(0)
logits = torch.randn(4, 5) * 3; target = torch.tensor([0, 3, 1, 4])
print(f"직접 구현 CE {my_cross_entropy(logits, target).item():.6f}  PyTorch {F.cross_entropy(logits, target).item():.6f}")

# 큰 로짓에서 순진한 구현은 터진다
big = torch.tensor([[1000.0, 0.0, -1000.0]]); t0 = torch.tensor([0])
naive = -torch.log(torch.exp(big)[0, 0] / torch.exp(big).sum())
print("순진한 구현:", naive.item(), "  안정화 구현:", my_cross_entropy(big, t0).item())

# CE = H(p) + KL(p||q)
p = torch.tensor([0.7, 0.2, 0.1]); q = torch.tensor([0.5, 0.3, 0.2])
H = -(p * p.log()).sum(); CE = -(p * q.log()).sum(); KL = (p * (p / q).log()).sum()
print(f"H(p)={H:.4f}  CE(p,q)={CE:.4f}  KL={KL:.4f}  H+KL={H+KL:.4f}  (nat)")
print(f"KL(p||q)={KL:.4f}  KL(q||p)={(q*(q/p).log()).sum():.4f}  → 비대칭")

# 균등 추측의 손실 = ln(V): 언어모델 학습 첫 손실의 기준선
for V in [10, 32000, 128256]:
    print(f"어휘 {V:>6d}개 무작위 추측 손실 = ln V = {math.log(V):.3f}, 퍼플렉서티 = {V}")

# 최대우도 = 교차엔트로피 최소화: 동전 데이터로 확인
data = torch.tensor([1.]*7 + [0.]*3)
for th in [0.3, 0.5, 0.7, 0.9]:
    nll = -(data*math.log(th) + (1-data)*math.log(1-th)).mean()
    print(f"θ={th}: 평균 음의 로그우도 {nll:.4f}")
