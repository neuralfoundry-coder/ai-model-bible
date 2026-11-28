"""28장 실습: MinHash + LSH 로 근사 중복 문서 찾기 (순수 numpy, CPU 수 초).

합성 말뭉치: 원본 문서 300개 + 일부 단어만 바꾼 '근사 복제본' 100개 + 정확 복제본 50개.
1) 정확 중복: 정규화 후 SHA-1 해시
2) 근사 중복: 5-gram 셔글 → MinHash(128) → LSH(밴드 16 × 행 8)
"""
import hashlib, random, re, time
import numpy as np

random.seed(0); np.random.seed(0)
VOCAB = ("모델 데이터 학습 토큰 웹 문서 품질 필터 중복 제거 언어 한국어 검색 뉴스 블로그 "
         "광고 클릭 무료 회원 가입 오늘 날씨 서울 경제 주식 시장 기술 반도체 연구 결과 발표 "
         "정부 정책 교육 학생 학교 수학 과학 역사 문화 영화 음악 스포츠 경기 선수 팀 승리").split()

def make_doc(n=120):
    return " ".join(random.choice(VOCAB) for _ in range(n))

def perturb(doc, rate):
    w = doc.split()
    for i in range(len(w)):
        if random.random() < rate:
            w[i] = random.choice(VOCAB)
    return " ".join(w)

originals = [make_doc() for _ in range(300)]
docs, src = list(originals), list(range(300))
for _ in range(100):                       # 근사 복제본 (단어 3~10% 변경)
    j = random.randrange(300); docs.append(perturb(originals[j], random.uniform(.03, .10))); src.append(j)
for _ in range(50):                        # 정확 복제본 (공백·대소문자만 다름)
    j = random.randrange(300); docs.append("  " + originals[j].upper() + " "); src.append(j)
print(f"문서 수: {len(docs)} (원본 300 + 근사복제 100 + 정확복제 50)")

# ---- 1) 정확 중복 ----
def norm(t): return re.sub(r"\s+", " ", t.strip().lower())
seen, exact_dup = {}, 0
keep = []
for i, d in enumerate(docs):
    h = hashlib.sha1(norm(d).encode()).hexdigest()
    if h in seen: exact_dup += 1
    else: seen[h] = i; keep.append(i)
print(f"[정확 중복] 제거 {exact_dup}개 → 남은 문서 {len(keep)}")

# ---- 2) MinHash ----
K, BANDS, ROWS, NG = 128, 32, 4, 5
P = (1 << 31) - 1          # 메르센 소수: a·x < 2^63 이라 uint64 오버플로 없음
a = np.random.randint(1, P, K, dtype=np.uint64)
b = np.random.randint(0, P, K, dtype=np.uint64)

def shingles(t):
    w = norm(t).split()
    return {int(hashlib.md5(" ".join(w[i:i+NG]).encode()).hexdigest()[:8], 16) % P for i in range(len(w)-NG+1)}

def minhash(sh):
    x = np.fromiter(sh, dtype=np.uint64)
    return ((np.outer(a, x) + b[:, None]) % P).min(axis=1)

t0 = time.time()
sigs = {i: minhash(shingles(docs[i])) for i in keep}
buckets = {}
for i, s in sigs.items():
    for bnd in range(BANDS):
        key = (bnd, s[bnd*ROWS:(bnd+1)*ROWS].tobytes())
        buckets.setdefault(key, []).append(i)
cands = {(min(x, y), max(x, y)) for v in buckets.values() if len(v) > 1 for x in v for y in v if x != y}

def jacc(i, j):
    A, B = shingles(docs[i]), shingles(docs[j]); return len(A & B) / len(A | B)

TH = 0.3
pairs = [(i, j, float((sigs[i] == sigs[j]).mean()), jacc(i, j)) for i, j in cands]
pairs = [p for p in pairs if p[2] >= TH]
removed = set()
for i, j, est, true in sorted(pairs):
    if i not in removed: removed.add(j)
print(f"[MinHash-LSH] 후보쌍 {len(cands)}, 추정 자카드≥{TH} 쌍 {len(pairs)}, 제거 {len(removed)}개 ({time.time()-t0:.1f}s)")
final = [i for i in keep if i not in removed]
print(f"최종 문서 {len(final)}개 (이상적 값 300)")
true_dups = sum(1 for i in removed if i >= 300 or src[i] != i)
print(f"제거된 문서 중 실제 복제본: {true_dups}/{len(removed)}")
err = np.mean([abs(e - t) for _, _, e, t in pairs])
print(f"MinHash 추정 자카드 vs 실제 자카드 평균 절대오차: {err:.3f}")
for i, j, e, t in sorted(pairs, key=lambda p: p[3])[:3]:
    print(f"  예: 문서 {i}~{j}  추정 {e:.2f}  실제 {t:.2f}")
# LSH S-곡선: 유사도 s 일 때 후보가 될 확률 1-(1-s^r)^b
for s in (0.3, 0.5, 0.7, 0.8, 0.9):
    print(f"  s={s:.1f} → 후보 확률 {1-(1-s**ROWS)**BANDS:.3f}")
