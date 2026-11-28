"""24장: 검증 텍스트를 일반 압축기로 압축했을 때 글자당 비트 (모델의 2.40비트와 비교)
실행: python -I compress_baseline.py   (inspect_ckpt.py 와 같은 폴더에서 말뭉치 함수를 가져온다)"""
import bz2, gzip, lzma, os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "inspect_ckpt.py"), encoding="utf-8").read()
ns = {}
exec(src[src.index("import importlib"):src.index("import torch")] + src[src.index("MODULES = "):src.index("# ── 모델")], ns)
text = ns["builtin_corpus"]()
val = text[int(0.9 * len(text)):].encode()
for name, f in [("gzip -9", lambda b: gzip.compress(b, 9)), ("bz2 -9", lambda b: bz2.compress(b, 9)),
                ("lzma -9", lambda b: lzma.compress(b, preset=9))]:
    c = len(f(val))
    print(f"{name:8s} {len(val):,}바이트 → {c:,}바이트, 글자당 {8 * c / len(val):.3f}비트")
