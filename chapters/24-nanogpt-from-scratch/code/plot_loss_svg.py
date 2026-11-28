"""nanogpt.py 가 남긴 loss.csv 로 학습 곡선 SVG(그림 24-3)를 만든다. 외부 라이브러리 불필요.
실행: python plot_loss_svg.py $BUILDSPACE/tmp/nanogpt/loss.csv ../figures/04-loss-curve.svg
"""
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
steps = [int(r["step"]) for r in rows]
tr = [float(r["train"]) for r in rows]
va = [float(r["val"]) for r in rows]

W, H = 760, 400
X0, X1, Y0, Y1 = 80, 600, 70, 320          # 그림 영역
ymin, ymax = 0.5, 4.75
sx = lambda s: X0 + (X1 - X0) * s / max(steps)
sy = lambda v: Y1 - (Y1 - Y0) * (v - ymin) / (ymax - ymin)

o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Pretendard, sans-serif">',
     f'<rect width="{W}" height="{H}" fill="#F8FAFC"/>',
     f'<text x="{W / 2}" y="32" text-anchor="middle" font-size="20" font-weight="700" fill="#0F172A">'
     '실제 학습 곡선: 학습 손실 vs 검증 손실</text>']
for v in (1, 2, 3, 4):
    o.append(f'<line x1="{X0}" y1="{sy(v):.1f}" x2="{X1}" y2="{sy(v):.1f}" stroke="#E2E8F0" stroke-width="1"/>')
    o.append(f'<text x="{X0 - 10}" y="{sy(v) + 4:.1f}" text-anchor="end" font-size="12" fill="#475569">{v}.0</text>')
for s in steps[::2]:
    o.append(f'<text x="{sx(s):.1f}" y="{Y1 + 20}" text-anchor="middle" font-size="12" fill="#475569">{s}</text>')
o.append(f'<line x1="{X0}" y1="{Y1}" x2="{X1}" y2="{Y1}" stroke="#64748B" stroke-width="2"/>')
o.append(f'<line x1="{X0}" y1="{Y0}" x2="{X0}" y2="{Y1}" stroke="#64748B" stroke-width="2"/>')
o.append(f'<text x="{(X0 + X1) / 2}" y="{Y1 + 42}" text-anchor="middle" font-size="13" fill="#475569">학습 스텝</text>')
o.append(f'<text x="30" y="{(Y0 + Y1) / 2}" text-anchor="middle" font-size="13" fill="#475569" '
         f'transform="rotate(-90 30 {(Y0 + Y1) / 2})">교차 엔트로피 손실</text>')
# 과적합 구간 음영: 검증 손실 최소 이후
best = min(range(len(va)), key=lambda i: va[i])
o.append(f'<rect x="{sx(steps[best]):.1f}" y="{Y0}" width="{X1 - sx(steps[best]):.1f}" height="{Y1 - Y0}" '
         'fill="#DC2626" opacity="0.06"/>')
for ys, col in ((tr, "#2563EB"), (va, "#F59E0B")):
    pts = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in zip(steps, ys))
    o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3"/>')
    for s, v in zip(steps, ys):
        o.append(f'<circle cx="{sx(s):.1f}" cy="{sy(v):.1f}" r="4" fill="{col}"/>')
o.append(f'<circle cx="{sx(steps[best]):.1f}" cy="{sy(va[best]):.1f}" r="8" fill="none" stroke="#DC2626" stroke-width="2"/>')
# 범례·주석
o += [f'<rect x="620" y="80" width="14" height="14" rx="3" fill="#2563EB"/><text x="642" y="92" font-size="13">학습 손실</text>',
      f'<rect x="620" y="104" width="14" height="14" rx="3" fill="#F59E0B"/><text x="642" y="116" font-size="13">검증 손실</text>',
      f'<text x="620" y="160" font-size="13" fill="#DC2626">빨간 원: 검증 최저</text>',
      f'<text x="620" y="178" font-size="13" fill="#DC2626">({steps[best]} 스텝, {va[best]:.3f})</text>',
      f'<text x="620" y="210" font-size="13" fill="#475569">음영 구간:</text>',
      f'<text x="620" y="228" font-size="13" fill="#475569">학습 손실만 내려가는</text>',
      f'<text x="620" y="246" font-size="13" fill="#475569">과적합 구간</text>',
      f'<text x="620" y="290" font-size="12" fill="#64748B">시작 {va[0]:.2f} ≈ ln 96</text>',
      f'<text x="620" y="308" font-size="12" fill="#64748B">(무작위 추측)</text>',
      f'<text x="{W / 2}" y="388" text-anchor="middle" font-size="12" fill="#64748B">'
      f'nanogpt.py 기본 설정 실제 실행 기록 (3.2M 파라미터, {max(steps)} 스텝)</text>',
      '</svg>']
open(sys.argv[2], "w").write("\n".join(o))
print("저장:", sys.argv[2])
