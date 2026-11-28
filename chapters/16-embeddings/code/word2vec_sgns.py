"""16장 실습: skip-gram + 네거티브 샘플링(word2vec)을 합성 말뭉치로 학습하고 유추 검사.
합성 말뭉치: '성별×신분×나이' 구조를 심어 king-man+woman=queen 류 유추가 생기는지 본다. CPU 1분 내외."""
import torch, torch.nn.functional as F, random, collections
random.seed(0); torch.manual_seed(0); torch.set_num_threads(4)
pairs = [("왕", "여왕"), ("왕자", "공주"), ("남자", "여자"), ("아버지", "어머니"),
         ("아들", "딸"), ("삼촌", "이모"), ("소년", "소녀"), ("남편", "아내")]
male = {m for m, _ in pairs}; female = {f for _, f in pairs}
royal = {"왕", "여왕", "왕자", "공주"}
young = {"왕자", "공주", "아들", "딸", "소년", "소녀"}
def sentence():
    m, f = random.choice(pairs); w = random.choice([m, f])
    ctx = []
    ctx += random.sample(["그는", "수염", "형제", "남성", "아저씨"] if w in male else ["그녀는", "치마", "자매", "여성", "아주머니"], 2)
    ctx += random.sample(["왕관", "궁전", "왕국", "옥좌", "백성"] if w in royal else ["집", "마을", "시장", "학교", "동네"], 2)
    ctx += random.sample(["어린", "장난감", "놀이터", "꼬마"] if w in young else ["어른", "직장", "세금", "결혼"], 1)
    ctx += random.sample(["오늘", "그리고", "매우", "함께", "다시", "이야기", "밥"], 2)
    s = ctx + [w]; random.shuffle(s); return s
corpus = [sentence() for _ in range(20000)]
cnt = collections.Counter(w for s in corpus for w in s)
vocab = sorted(cnt); stoi = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
print(f"문장 {len(corpus)}개, 어휘 {V}개")
# (중심, 문맥) 쌍: 창 크기 3
cen, ctx = [], []
for s in corpus:
    ids = [stoi[w] for w in s]
    for i, c in enumerate(ids):
        for j in range(max(0, i - 3), min(len(ids), i + 4)):
            if j != i: cen.append(c); ctx.append(ids[j])
cen, ctx = torch.tensor(cen), torch.tensor(ctx)
freq = torch.tensor([cnt[w] for w in vocab], dtype=torch.float) ** 0.75; freq /= freq.sum()  # 3/4 제곱 분포
D, K = 32, 5
Win = torch.nn.Parameter(torch.randn(V, D) * 0.1); Wout = torch.nn.Parameter(torch.zeros(V, D))
opt = torch.optim.Adam([Win, Wout], 0.01)
for ep in range(3):
    perm = torch.randperm(len(cen)); tot = 0; nb = 0
    for k in range(0, len(cen), 1024):
        b = perm[k:k + 1024]; c, o = cen[b], ctx[b]
        neg = torch.multinomial(freq, len(b) * K, replacement=True).view(len(b), K)
        vc = Win[c]; pos = (vc * Wout[o]).sum(-1); ng = torch.bmm(Wout[neg], vc.unsqueeze(-1)).squeeze(-1)
        loss = -(F.logsigmoid(pos) + F.logsigmoid(-ng).sum(-1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
    print(f"epoch {ep+1}  loss {tot/nb:.4f}  (쌍 {len(cen)}개)")
E = F.normalize(Win.detach(), dim=1)
def nearest(v, exclude, k=3):
    sims = E @ F.normalize(v, dim=0); out = []
    for i in sims.argsort(descending=True).tolist():
        if vocab[i] not in exclude: out.append(f"{vocab[i]}({sims[i]:.2f})")
        if len(out) == k: break
    return ", ".join(out)
def analogy(a, b, c):  # a - b + c
    v = E[stoi[a]] - E[stoi[b]] + E[stoi[c]]; return nearest(v, {a, b, c})
for a, b, c in [("왕", "남자", "여자"), ("아버지", "남자", "여자"), ("공주", "여자", "남자"), ("소년", "남자", "여자")]:
    print(f"{a} - {b} + {c} = {analogy(a, b, c)}")
print("'왕'과 가까운 단어:", nearest(E[stoi['왕']], {'왕'}, 4))
print(f"cos(왕, 여왕)={float(E[stoi['왕']]@E[stoi['여왕']]):.2f}  cos(왕, 시장)={float(E[stoi['왕']]@E[stoi['시장']]):.2f}")
