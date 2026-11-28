"""fit_scaling.py 가 남긴 결과 JSON으로 로그-로그 그림을 그린다. 외부 라이브러리 불필요.
실행: python plot_scaling_svg.py $BUILDSPACE/tmp/ch30/size.json ../figures/01-loglog-fit.svg
      python plot_scaling_svg.py $BUILDSPACE/tmp/ch30/data.json ../figures/03-data-scaling.svg
"""
import json, math, sys

r = json.load(open(sys.argv[1])); size = r["exp"] == "size"
xs, Ls, E, A, a, xe = r["x"], r["L"], r["E"], r["A"], r["a"], r["xe"]
f = lambda x: E + A * x ** (-a)
X0, X1, Y0, Y1 = 90, 720, 70, 340
lx0, lx1 = math.log10(min(xs)) - 0.15, math.log10(xe) + 0.1
ys = [L - E for L in Ls] + [f(xe) - E]
ly0, ly1 = math.log10(min(ys)) - 0.06, math.log10(max(ys)) + 0.06
sx = lambda x: X0 + (X1 - X0) * (math.log10(x) - lx0) / (lx1 - lx0)
sy = lambda y: Y1 - (Y1 - Y0) * (math.log10(y) - ly0) / (ly1 - ly0)
title = ("실습 결과: 손실의 줄일 수 있는 부분(L − E)은 N의 거듭제곱으로 준다" if size
         else "실습 결과: 모델을 고정하고 학습 토큰 D만 늘려도 직선이 나온다")
o = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420" font-family="Pretendard, sans-serif">',
     '<rect width="760" height="420" fill="#F8FAFC"/>',
     f'<text x="380" y="30" text-anchor="middle" font-size="19" font-weight="700">{title}</text>',
     f'<rect x="{X0}" y="{Y0}" width="{X1-X0}" height="{Y1-Y0}" fill="#fff" stroke="#64748B"/>']
for k in range(math.ceil(lx0), math.floor(lx1) + 1):
    x = sx(10 ** k)
    o.append(f'<line x1="{x:.1f}" y1="{Y0}" x2="{x:.1f}" y2="{Y1}" stroke="#E2E8F0"/>'
             f'<text x="{x:.1f}" y="360" font-size="13" text-anchor="middle">{10**k:,}</text>')
step = 0.2 if ly1 - ly0 < 0.6 else 0.5
v = math.ceil(10 ** ly0 / step) * step
while v <= 10 ** ly1:
    y = sy(v)
    o.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}" stroke="#E2E8F0"/>'
             f'<text x="{X0-8}" y="{y+4:.1f}" font-size="13" text-anchor="end">{v:.1f}</text>')
    v += step
pts = [10 ** (lx0 + (lx1 - lx0) * i / 40) for i in range(41)]
o.append('<polyline points="' + " ".join(f"{sx(x):.1f},{sy(f(x)-E):.1f}" for x in pts) +
         '" fill="none" stroke="#2563EB" stroke-width="2" stroke-dasharray="7 4"/>')
for x, L in zip(xs, Ls):
    o.append(f'<circle cx="{sx(x):.1f}" cy="{sy(L-E):.1f}" r="6" fill="#F59E0B" stroke="#B45309" stroke-width="2"/>')
ex, ey = sx(xe), sy(f(xe) - E)
lab = "외삽 N=10⁶" if size else f"외삽 D={xe/1e6:.1f}M"
o.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="6" fill="none" stroke="#7C3AED" stroke-width="2"/>'
         f'<text x="{ex-10:.1f}" y="{ey+24:.1f}" font-size="13" fill="#7C3AED" text-anchor="end">{lab}</text>')
xl = "비임베딩 파라미터 수 N (로그 축)" if size else "학습 토큰(바이트) 수 D (로그 축)"
o.append(f'<text x="{(X0+X1)/2}" y="382" font-size="14" text-anchor="middle">{xl}</text>')
o.append(f'<text x="24" y="205" font-size="14" text-anchor="middle" transform="rotate(-90 24 205)">L − E  (로그 축)</text>')
nm = "N" if size else "D"
cnt = f"실제 학습 {len(xs)}회 (검증 손실 − E)"
o.append(f'<g font-size="13"><circle cx="470" cy="96" r="6" fill="#F59E0B" stroke="#B45309" stroke-width="2"/>'
         f'<text x="482" y="101">{cnt}</text><line x1="462" y1="120" x2="480" y2="120" stroke="#2563EB" '
         f'stroke-width="2" stroke-dasharray="7 4"/><text x="486" y="125">피팅: {A:.2f} · {nm}^(−{a:.3f}),  E = {E:.3f}</text></g>')
foot = (f"파이썬 표준 라이브러리 docstring {r['nbytes']/1e4:.1f}만 바이트, 모델당 600스텝 × 2,048바이트." if size
        else f"같은 docstring 말뭉치, 폭 d=64(N≈11.7만) 고정, 150~2,400스텝.")
o.append(f'<text x="380" y="408" text-anchor="middle" font-size="12" fill="#475569">{foot} 로그-로그 축에서 직선 = 거듭제곱 법칙.</text></svg>')
open(sys.argv[2], "w").write("\n".join(o))
