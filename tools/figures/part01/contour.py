import math
# panel coords: x in [-2,2] -> width 330, y in [-2,2] -> height 260
def panel(ox, oy, lr, title, color, steps=30):
    W,H=330,260; sx=W/4; sy=H/4.4
    X=lambda x: ox+W/2+x*sx; Y=lambda y: oy+H/2-y*sy
    out=[f'<rect x="{ox}" y="{oy}" width="{W}" height="{H}" rx="10" fill="#fff" stroke="#CBD5E1" stroke-width="2"/>']
    out.append(f'<clipPath id="c{ox}"><rect x="{ox}" y="{oy}" width="{W}" height="{H}" rx="10"/></clipPath><g clip-path="url(#c{ox})">')
    for c in [0.1,0.4,1,2,4,7,11,16]:
        rx=math.sqrt(2*c)*sx; ry=math.sqrt(c/5)*sy
        out.append(f'<ellipse cx="{X(0):.1f}" cy="{Y(0):.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="none" stroke="#94A3B8" stroke-width="1"/>')
    p=[-1.8,1.0]; pts=[p[:]]
    for _ in range(steps):
        p=[p[0]-lr*p[0], p[1]-lr*10*p[1]]; pts.append(p[:])
    d="M"+" L".join(f"{X(a):.1f} {Y(b):.1f}" for a,b in pts if abs(b)<3)
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
    for a,b in pts[:20]:
        if abs(b)<3: out.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="3" fill="{color}"/>')
    out.append(f'<circle cx="{X(0):.1f}" cy="{Y(0):.1f}" r="5" fill="#10B981"/></g>')
    out.append(f'<text x="{ox+W/2}" y="{oy-10}" text-anchor="middle" font-size="16" font-weight="700" fill="{color}">{title}</text>')
    out.append(f'<circle cx="{X(-1.8):.1f}" cy="{Y(1.0):.1f}" r="6" fill="#0F172A"/>')
    return "\n".join(out)
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 400" font-family="Pretendard, sans-serif">','<rect width="760" height="400" fill="#F8FAFC"/>',
'<text x="380" y="30" text-anchor="middle" font-size="20" font-weight="700" fill="#0F172A">손실 지형 등고선 위의 경사하강법 L = ½x² + 5y²</text>']
s.append(panel(30,72,0.03,"η = 0.03 : 너무 조심스럽다","#2563EB",40))
s.append(panel(400,72,0.185,"η = 0.185 : 세로로 지그재그","#DC2626",30))
s.append('<text x="380" y="362" text-anchor="middle" font-size="14" fill="#475569">● 출발점  ● 최솟값(0,0).  세로(y) 방향 곡률이 가로의 10배라, 학습률은 가파른 방향에 묶이고 완만한 방향은 느리게 간다.</text>')
s.append('<text x="380" y="384" text-anchor="middle" font-size="14" fill="#475569">η가 0.2(= 2 / 가장 큰 곡률 10)를 넘으면 y 방향으로 발산한다.</text>')
s.append('</svg>')
open('chapters/04-gradient-descent/figures/01-loss-contour.svg','w').write("\n".join(s))
