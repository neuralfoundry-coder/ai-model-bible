"""29장 실습: 바이트 수준 BPE 직접 구현 + 한국어 토큰화 비교 (CPU 수 초).

1) UTF-8 바이트 위에서 BPE 병합 규칙 학습 (GPT-2 방식, 정규식 사전 분할 포함)
2) 같은 문장을 (a) 바이트 (b) 학습한 BPE (c) 한글 자모 분해 후 BPE 로 비교
3) (선택) 허브의 실제 토크나이저로 영어·한국어 토큰 수 비교
"""
import re, unicodedata
from collections import Counter

KO = """언어 모델은 문장을 토큰이라는 작은 조각으로 나누어 읽는다. 토큰을 어떻게 나누느냐에 따라
같은 문장도 길어지거나 짧아진다. 한국어는 조사와 어미가 붙는 교착어라서 같은 단어도 모양이 많이 바뀐다.
학교에 갔다. 학교에서 공부했다. 학교로 돌아왔다. 학교까지 걸어갔다. 학생들은 학교를 좋아한다.
모델이 학습한다. 모델을 학습했다. 모델은 학습하고 있다. 데이터를 모으고 데이터를 정제한다.
오늘 서울의 날씨는 맑고 기온은 영상 십 도이다. 내일은 비가 올 것으로 예상된다.
인공지능 연구자들은 더 큰 모델과 더 많은 데이터로 성능을 높여 왔다. 그러나 비용도 함께 커졌다."""
EN = """Language models read text as small pieces called tokens. How we split the text changes
how long the same sentence becomes. English uses spaces between words, so splitting is easier.
The model learns. The models learned. The model is learning. We collect data and we clean data.
Today the weather in Seoul is clear and the temperature is ten degrees. Rain is expected tomorrow.
AI researchers have improved performance with bigger models and more data. But the cost also grew."""
CORPUS = (KO + "\n" + EN) * 3
PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""")

def train_bpe(text, n_merges):
    words = Counter(tuple(w.encode("utf-8")) for w in PAT.findall(text))
    merges = {}                       # (a, b) -> 새 토큰 id
    vocab = {i: bytes([i]) for i in range(256)}
    for k in range(n_merges):
        pairs = Counter()
        for w, c in words.items():
            for p in zip(w, w[1:]): pairs[p] += c
        if not pairs: break
        best = max(pairs, key=pairs.get)
        new = 256 + k; merges[best] = new; vocab[new] = vocab[best[0]] + vocab[best[1]]
        nw = Counter()
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i+1]) == best: out.append(new); i += 2
                else: out.append(w[i]); i += 1
            nw[tuple(out)] += c
        words = nw
    return merges, vocab

def encode(text, merges):
    ids = []
    for w in PAT.findall(text):
        t = list(w.encode("utf-8"))
        while len(t) > 1:             # 가장 먼저 배운(순위 높은) 병합부터 적용
            cand = [(merges.get(p, 1e9), i) for i, p in enumerate(zip(t, t[1:]))]
            r, i = min(cand)
            if r == 1e9: break
            t[i:i+2] = [r]
        ids += t
    return ids

def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

def to_jamo(s):  return unicodedata.normalize("NFD", s)
def from_jamo(s): return unicodedata.normalize("NFC", s)

ko_s = "학생들은 학교에서 모델을 학습했다."
en_s = "The students trained the model at school."
print(f"한국어 문장: {ko_s}  ({len(ko_s)}글자, UTF-8 {len(ko_s.encode())}바이트)")
print(f"영어 문장  : {en_s}  ({len(en_s)}글자, UTF-8 {len(en_s.encode())}바이트)")
print(f"  '학'의 UTF-8 = {list('학'.encode())}, NFD 자모 = {[hex(ord(c)) for c in to_jamo('학')]}\n")

for n in (50, 200, 500):
    merges, vocab = train_bpe(CORPUS, n)
    k, e = encode(ko_s, merges), encode(en_s, merges)
    mj, vj = train_bpe(to_jamo(CORPUS), n)
    kj = encode(to_jamo(ko_s), mj)
    print(f"[병합 {n:3d}회] 한국어 {len(k):2d}토큰 | 영어 {len(e):2d}토큰 | 자모분해 후 한국어 {len(kj):2d}토큰")
merges, vocab = train_bpe(CORPUS, 500)
ids = encode(ko_s, merges)
print("\n병합 500회 한국어 토큰:", [decode([i], vocab) for i in ids])
print("병합 500회 영어 토큰  :", [decode([i], vocab) for i in encode(en_s, merges)])
assert decode(ids, vocab) == ko_s; print("복원 검사: OK (바이트 BPE는 무손실)")
learned = [vocab[256+i] for i in range(500)]
ko_tok = [v for v in learned if any(0xAC00 <= ord(c) <= 0xD7A3 for c in v.decode('utf-8', 'ignore'))]
broken = [v for v in learned if v.decode('utf-8', 'replace').count('�')]
print(f"학습된 토큰 500개 중 한글 포함 {len(ko_tok)}개, UTF-8 경계가 잘린 '반쪽 글자' 토큰 {len(broken)}개")
print("처음 배운 병합 10개:", [vocab[256+i] for i in range(10)])

try:
    from transformers import AutoTokenizer
    print("\n[실제 토크나이저 비교: 같은 의미의 문장]")
    for name in ("gpt2", "Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-135M"):
        tok = AutoTokenizer.from_pretrained(name)
        a, b = len(tok.encode(ko_s)), len(tok.encode(en_s))
        print(f"  {name:28s} 어휘 {len(tok):6d} | 한국어 {a:2d} | 영어 {b:2d} | 비율 {a/b:.2f}")
except Exception as ex:
    print("허브 토크나이저 비교 생략:", type(ex).__name__)
