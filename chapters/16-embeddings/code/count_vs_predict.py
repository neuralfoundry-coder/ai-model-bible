"""16장 실습 2: 같은 합성 말뭉치에서 '세기(PPMI+SVD)'와 '예측(SGNS)'을 비교하고,
SGNS 내적이 shifted PMI(PMI - log k)에 가까워지는지 확인한다 [Levy 2014]. CPU 1분 내외."""
import torch, torch.nn.functional as F, random, collections, math, importlib.util, sys, io, contextlib, os
# 실습 1의 말뭉치·학습 코드를 그대로 재사용(출력은 숨김)
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("w2v", os.path.join(here, "word2vec_sgns.py"))
w2v = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()): spec.loader.exec_module(w2v)
vocab, stoi, V, cen, ctx, K = w2v.vocab, w2v.stoi, w2v.V, w2v.cen, w2v.ctx, w2v.K
# 1) 동시 출현 행렬 X[i, j]
X = torch.zeros(V, V)
X.index_put_((cen, ctx), torch.ones(len(cen)), accumulate=True)
tot = X.sum(); pi = X.sum(1, keepdim=True) / tot; pj = X.sum(0, keepdim=True) / tot
pmi = torch.log((X / tot).clamp_min(1e-12) / (pi * pj))
pmi[X == 0] = 0.0
ppmi = pmi.clamp_min(0)
print(f"동시 출현 행렬 {V}x{V}, 0이 아닌 칸 {(X>0).float().mean():.1%}")
for a, b in [("왕", "왕관"), ("왕", "시장"), ("여왕", "치마"), ("소년", "놀이터"), ("오늘", "그리고")]:
    i, j = stoi[a], stoi[b]
    print(f"  PMI({a},{b}) = {pmi[i,j]:+.2f}   횟수 {int(X[i,j])}")
# 2) PPMI를 SVD로 32차원으로 압축
U, S, Vh = torch.linalg.svd(ppmi)
d = 32
Esvd = F.normalize(U[:, :d] * S[:d].sqrt(), dim=1)
def analogy(E, a, b, c, k=3):
    v = F.normalize(E[stoi[a]] - E[stoi[b]] + E[stoi[c]], dim=0); sims = E @ v; out = []
    for i in sims.argsort(descending=True).tolist():
        if vocab[i] not in {a, b, c}: out.append(f"{vocab[i]}({sims[i]:.2f})")
        if len(out) == k: break
    return ", ".join(out)
Esg = w2v.E
tests = [("왕", "남자", "여자"), ("공주", "여자", "남자"), ("아버지", "남자", "여자")]
for name, E in [("PPMI+SVD", Esvd), ("SGNS", Esg)]:
    print(f"[{name}]")
    for a, b, c in tests: print(f"  {a} - {b} + {c} = {analogy(E, a, b, c)}")
print("특잇값 상위 6개:", " ".join(f"{s:.1f}" for s in S[:6].tolist()))
# 3) SGNS 내적 vs PMI - log k (함께 나온 쌍만)
dot = (w2v.Win.detach() @ w2v.Wout.detach().T)
mask = X >= 50
x = (pmi - math.log(K))[mask]; y = dot[mask]
r = torch.corrcoef(torch.stack([x, y]))[0, 1]
print(f"함께 50번 이상 나온 쌍 {int(mask.sum())}개: corr(SGNS 내적, PMI - log{K}) = {r:.3f}")
print(f"  평균 PMI-log k = {x.mean():+.2f},  평균 SGNS 내적 = {y.mean():+.2f}")
