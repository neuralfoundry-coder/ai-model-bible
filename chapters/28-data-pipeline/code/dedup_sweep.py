"""28장 변형 실험: 셔글 길이 NG와 LSH (밴드 b × 행 r)를 바꿔 가며 정밀도·재현율을 잰다 (CPU 수십 초).

minhash_dedup.py 와 같은 합성 말뭉치(시드 0)를 만든 뒤, 정확 중복을 지운 400개 문서에서
근사 복제본 100개를 얼마나 찾는지(재현율), 지운 것 중 진짜 복제본 비율(정밀도), 후보쌍 수를 비교한다.
"""
import hashlib, random, re, itertools
import numpy as np

random.seed(0); np.random.seed(0)
VOCAB = ("모델 데이터 학습 토큰 웹 문서 품질 필터 중복 제거 언어 한국어 검색 뉴스 블로그 "
         "광고 클릭 무료 회원 가입 오늘 날씨 서울 경제 주식 시장 기술 반도체 연구 결과 발표 "
         "정부 정책 교육 학생 학교 수학 과학 역사 문화 영화 음악 스포츠 경기 선수 팀 승리").split()
def make_doc(n=120): return " ".join(random.choice(VOCAB) for _ in range(n))
def perturb(doc, rate):
    w = doc.split()
    for i in range(len(w)):
        if random.random() < rate: w[i] = random.choice(VOCAB)
    return " ".join(w)
originals = [make_doc() for _ in range(300)]
docs, src = list(originals), list(range(300))
for _ in range(100):
    j = random.randrange(300); docs.append(perturb(originals[j], random.uniform(.03, .10))); src.append(j)
for _ in range(50):
    j = random.randrange(300); docs.append("  " + originals[j].upper() + " "); src.append(j)
def norm(t): return re.sub(r"\s+", " ", t.strip().lower())
seen, keep = set(), []
for i, d in enumerate(docs):
    h = hashlib.sha1(norm(d).encode()).hexdigest()
    if h not in seen: seen.add(h); keep.append(i)
near = [i for i in keep if i >= 300]                     # 살아남은 근사 복제본(찾아야 할 정답)
P = (1 << 31) - 1
K, TH = 128, 0.3

def shingles(t, ng):
    w = norm(t).split()
    return {int(hashlib.md5(" ".join(w[i:i+ng]).encode()).hexdigest()[:8], 16) % P for i in range(len(w)-ng+1)}

def run(ng, bands, rows, seed=0):
    rs = np.random.RandomState(seed)
    a = rs.randint(1, P, K, dtype=np.int64).astype(np.uint64); b = rs.randint(0, P, K, dtype=np.int64).astype(np.uint64)
    sh = {i: shingles(docs[i], ng) for i in keep}
    sig = {i: ((np.outer(a, np.fromiter(s, dtype=np.uint64)) + b[:, None]) % P).min(axis=1) for i, s in sh.items()}
    buckets = {}
    for i, s in sig.items():
        for bd in range(bands):
            buckets.setdefault((bd, s[bd*rows:(bd+1)*rows].tobytes()), []).append(i)
    cands = {(min(x, y), max(x, y)) for v in buckets.values() if len(v) > 1 for x, y in itertools.combinations(v, 2)}
    pairs = sorted((i, j) for i, j in cands if (sig[i] == sig[j]).mean() >= TH)
    removed = set()
    for i, j in pairs:
        if i not in removed: removed.add(j)
    tp = sum(1 for i in removed if i >= 300)
    # 원본과 근사 복제본의 실제 자카드 평균 (셔글 길이의 효과)
    jac = np.mean([len(sh[i] & sh[src[i]]) / len(sh[i] | sh[src[i]]) for i in near if src[i] in sh])
    return len(cands), len(removed), tp, jac

print(f"정확 중복 제거 후 {len(keep)}개, 찾아야 할 근사 복제본 {len(near)}개, 판정 문턱 추정 자카드≥{TH}\n")
print(" NG  b×r    문턱(1/b)^(1/r)  복제본 평균 자카드  후보쌍  제거  정밀도  재현율")
for ng in (2, 3, 5, 8):
    for bands, rows in ((32, 4), (16, 8), (64, 2)):
        nc, nr, tp, jac = run(ng, bands, rows)
        prec = tp / nr if nr else float("nan")
        print(f" {ng:2d}  {bands:2d}×{rows}      {(1/bands)**(1/rows):.2f}            {jac:.2f}        "
              f"{nc:6d}  {nr:4d}   {prec:5.2f}   {tp/len(near):5.2f}")
