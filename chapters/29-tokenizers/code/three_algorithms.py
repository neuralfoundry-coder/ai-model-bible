"""29장 변형 실험: 같은 말뭉치로 BPE · WordPiece · Unigram 을 학습해 한국어 분할과 지표를 비교한다 (CPU 수 초).

- Hugging Face `tokenizers`(Rust) 라이브러리 사용. transformers 설치 시 함께 설치된다. 다운로드 없음.
- 말뭉치: bpe_from_scratch.py 와 같은 한국어·영어 문단(KO, EN)을 가져와 쓴다.
- 지표: 생산성(fertility, 토큰/어절), 압축률(글자/토큰), 어휘 크기별 변화
"""
import os, sys, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):          # bpe_from_scratch 의 출력은 숨긴다
    import bpe_from_scratch as base
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers

CORPUS = [l for l in (base.KO + "\n" + base.EN).split("\n") if l.strip()] * 3
TESTS = ["학생들은 학교에서 모델을 학습했다.", "학교까지 걸어갔다.", "데이터를 정제한다."]

def build(kind, vocab):
    if kind == "BPE":
        tok = Tokenizer(models.BPE(unk_token="[UNK]")); tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["[UNK]"], show_progress=False)
    elif kind == "WordPiece":
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]")); tr = trainers.WordPieceTrainer(vocab_size=vocab, special_tokens=["[UNK]"], show_progress=False)
    else:
        tok = Tokenizer(models.Unigram()); tr = trainers.UnigramTrainer(vocab_size=vocab, special_tokens=["[UNK]"], unk_token="[UNK]", show_progress=False)
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(CORPUS, tr)
    return tok

print(f"말뭉치 {len(CORPUS)}줄, {sum(len(l) for l in CORPUS):,}글자\n")
for vocab in (150, 300, 600):
    print(f"── 목표 어휘 {vocab} ──")
    for kind in ("BPE", "WordPiece", "Unigram"):
        tok = build(kind, vocab)
        segs = [tok.encode(s).tokens for s in TESTS]
        words = sum(len(s.split()) for s in TESTS); toks = sum(len(x) for x in segs)
        chars = sum(len(s.replace(" ", "")) for s in TESTS)
        print(f"  {kind:9s} 실제 어휘 {tok.get_vocab_size():4d} | 생산성 {toks/words:.2f} 토큰/어절 | "
              f"압축률 {chars/toks:.2f} 글자/토큰 | {' '.join(segs[0])}")
    print()

# 정규화 함정: NFD 로 들어온 같은 문장
tok = build("BPE", 300)
s = TESTS[0]; nfd = unicodedata.normalize("NFD", s)
print(f"NFC 문장 {len(s)}개 코드포인트, NFD 문장 {len(nfd)}개 코드포인트 (눈으로는 같다)")
raw = Tokenizer(tok.model); raw.pre_tokenizer = pre_tokenizers.Whitespace()   # 같은 어휘, 정규화기만 뺌
print(f"  NFC 정규화기 있음: NFD 입력 → {len(tok.encode(nfd).tokens)}토큰 (NFC 입력과 같음: {tok.encode(nfd).tokens == tok.encode(s).tokens})")
print(f"  정규화기 없음   : NFD 입력 → {raw.encode(nfd).tokens[:8]} ... ({raw.encode(nfd).tokens.count('[UNK]')}개 [UNK])")
