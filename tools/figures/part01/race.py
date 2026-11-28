import json, math
P=json.load(open('tools/figures/data/paths.json'))
ox,oy,W,H=40,60,520,300
x0,x1,y0,y1=-2.0,2.0,-0.5,3.0
X=lambda x: ox+(x-x0)/(x1-x0)*W; Y=lambda y: oy+H-(y-y0)/(y1-y0)*H
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 400" font-family="Pretendard, sans-serif">','<rect width="760" height="400" fill="#F8FAFC"/>',
'<text x="380" y="32" text-anchor="middle" font-size="20" font-weight="700" fill="#0F172A">옵티마이저 레이스: 로젠브록 바나나 계곡 500스텝</text>',
f'<rect x="{ox}" y="{oy}" width="{W}" height="{H}" rx="10" fill="#fff" stroke="#CBD5E1" stroke-width="2"/>',
f'<clipPath id="cp"><rect x="{ox}" y="{oy}" width="{W}" height="{H}" rx="10"/></clipPath><g clip-path="url(#cp)">']
# contour of valley: draw curve y=x^2 dashed and level sets approximated by points
for lv in [0.5,3,15,60,200]:
    for sign in [1,-1]:
        pts=[]
        for i in range(401):
            x=x0+(x1-x0)*i/400; r=lv-(1-x)**2
            if r<0: pts=pts; continue
            y=x*x+sign*math.sqrt(r/100); pts.append((X(x),Y(y)))
        if pts: s.append('<path d="M'+" L".join(f"{a:.1f} {b:.1f}" for a,b in pts)+'" fill="none" stroke="#CBD5E1" stroke-width="1"/>')
col={"SGD":"#64748B","Momentum":"#2563EB","Adam":"#F59E0B","Lion":"#7C3AED"}
for k,c in col.items():
    s.append('<path d="M'+" L".join(f"{X(a):.1f} {Y(b):.1f}" for a,b in P[k])+f'" fill="none" stroke="{c}" stroke-width="2.5"/>')
    a,b=P[k][-1]; s.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="5" fill="{c}"/>')
s.append('</g>')
s.append(f'<circle cx="{X(-1.5):.1f}" cy="{Y(2.0):.1f}" r="7" fill="#0F172A"/><text x="{X(-1.5)+10:.1f}" y="{Y(2.0)-10:.1f}" font-size="13">출발 (−1.5, 2)</text>')
s.append(f'<path d="M{X(1)-8:.1f} {Y(1)-8:.1f} l16 16 m0 -16 l-16 16" stroke="#10B981" stroke-width="3"/><text x="{X(1)+10:.1f}" y="{Y(1)+20:.1f}" font-size="13" fill="#065F46">최솟값 (1, 1)</text>')
res={"SGD":"4.4704","Momentum":"0.0044","Adam":"0.1122","Lion":"0.0351"}
yy=90
s.append('<text x="590" y="78" font-size="15" font-weight="700">500스텝 후 손실</text>')
for k,c in col.items():
    yy+=34; s.append(f'<rect x="590" y="{yy-14}" width="22" height="6" rx="3" fill="{c}"/><text x="620" y="{yy-6}" font-size="15">{k}  {res[k]}</text>')
s.append('<text x="590" y="290" font-size="12" fill="#475569">SGD·Momentum η=1e-3</text><text x="590" y="308" font-size="12" fill="#475569">Adam η=0.05, Lion η=0.01</text>')
s.append('<text x="380" y="388" text-anchor="middle" font-size="14" fill="#475569">휘어진 좁은 계곡에서 SGD는 바닥에 닿은 뒤 거의 멈추고, 관성(모멘텀)과 적응형 보폭이 계곡을 따라 미끄러진다. 실제 실행 결과.</text>')
s.append('</svg>')
open('chapters/05-optimizers/figures/01-optimizer-race.svg','w').write("\n".join(s))
