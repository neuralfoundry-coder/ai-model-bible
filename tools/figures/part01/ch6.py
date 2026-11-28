import json, math
D=json.load(open('tools/figures/data/ch6.json'))
out='chapters/06-generalization/figures/'
# double descent
ox,oy,W,H=90,60,620,260
lx=lambda p: ox+(math.log10(p)-math.log10(4))/(math.log10(2000)-math.log10(4))*W
ly=lambda m: oy+H-(math.log10(m)+0.5)/(3.5)*H
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 390" font-family="Pretendard, sans-serif">','<rect width="760" height="390" fill="#F8FAFC"/>',
'<text x="380" y="32" text-anchor="middle" font-size="20" font-weight="700" fill="#0F172A">이중 하강: 모델이 커질수록 나빠졌다가 다시 좋아진다</text>',
f'<rect x="{ox}" y="{oy}" width="{W}" height="{H}" fill="#fff" stroke="#CBD5E1"/>']
for v,t in [(0.316,"0.3"),(1,"1"),(10,"10"),(100,"100"),(1000,"1000")]:
    s.append(f'<line x1="{ox}" x2="{ox+W}" y1="{ly(v):.1f}" y2="{ly(v):.1f}" stroke="#E2E8F0"/><text x="{ox-8}" y="{ly(v)+4:.1f}" text-anchor="end" font-size="12" fill="#64748B">{t}</text>')
for p in [5,10,40,100,400,1600]:
    s.append(f'<text x="{lx(p):.1f}" y="{oy+H+18}" text-anchor="middle" font-size="12" fill="#64748B">{p}</text>')
s.append(f'<rect x="{ox}" y="{oy}" width="{lx(40)-ox:.1f}" height="{H}" fill="#DBEAFE" opacity=".35"/><rect x="{lx(40):.1f}" y="{oy}" width="{ox+W-lx(40):.1f}" height="{H}" fill="#D1FAE5" opacity=".35"/>')
s.append(f'<line x1="{lx(40):.1f}" x2="{lx(40):.1f}" y1="{oy}" y2="{oy+H}" stroke="#DC2626" stroke-width="2" stroke-dasharray="6 4"/>')
pts=" L".join(f"{lx(p):.1f} {ly(m):.1f}" for p,m in D["dd"])
s.append(f'<path d="M{pts}" fill="none" stroke="#2563EB" stroke-width="3"/>')
for p,m in D["dd"]: s.append(f'<circle cx="{lx(p):.1f}" cy="{ly(m):.1f}" r="4" fill="#2563EB"/>')
s.append(f'<text x="{lx(40)+8:.1f}" y="{oy+20}" font-size="13" fill="#991B1B">보간 임계점 p = n = 40 (MSE 1110)</text>')
s.append(f'<text x="{ox+12}" y="{oy+20}" font-size="13" fill="#1E3A8A">고전 영역: U자</text><text x="{ox+W-12}" y="{oy+H-12}" text-anchor="end" font-size="13" fill="#065F46">과매개변수 영역: 다시 하강</text>')
s.append(f'<text x="{ox+W/2}" y="{oy+H+42}" text-anchor="middle" font-size="13" fill="#475569">랜덤 ReLU 특징 수 p (로그 축)</text>')
s.append(f'<text x="28" y="{oy+H/2}" font-size="13" fill="#475569" transform="rotate(-90 28 {oy+H/2})" text-anchor="middle">테스트 MSE (로그 축)</text>')
s.append('<text x="380" y="380" text-anchor="middle" font-size="13" fill="#475569">훈련 40개, 최소 노름 최소제곱, 10회 평균. 실제 실행 결과(code/generalization_lab.py).</text></svg>')
open(out+'01-double-descent.svg','w').write("\n".join(s))
# grokking
G=D["grok"]; ox,oy,W,H=80,60,620,250
gx=lambda e: ox+e/4000*W; gy=lambda a: oy+H-a*H
s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 380" font-family="Pretendard, sans-serif">','<rect width="760" height="380" fill="#F8FAFC"/>',
'<text x="380" y="32" text-anchor="middle" font-size="20" font-weight="700" fill="#0F172A">그로킹: 외운 지 한참 뒤에 갑자기 이해한다</text>',
f'<rect x="{ox}" y="{oy}" width="{W}" height="{H}" fill="#fff" stroke="#CBD5E1"/>']
for a in [0,0.25,0.5,0.75,1]:
    s.append(f'<line x1="{ox}" x2="{ox+W}" y1="{gy(a):.1f}" y2="{gy(a):.1f}" stroke="#E2E8F0"/><text x="{ox-8}" y="{gy(a)+4:.1f}" text-anchor="end" font-size="12" fill="#64748B">{int(a*100)}%</text>')
for e in [0,1000,2000,3000,4000]:
    s.append(f'<text x="{gx(e):.1f}" y="{oy+H+18}" text-anchor="middle" font-size="12" fill="#64748B">{e}</text>')
s.append('<path d="M'+" L".join(f"{gx(e):.1f} {gy(a):.1f}" for e,a,_ in G)+'" fill="none" stroke="#F59E0B" stroke-width="3"/>')
s.append('<path d="M'+" L".join(f"{gx(e):.1f} {gy(b):.1f}" for e,_,b in G)+'" fill="none" stroke="#2563EB" stroke-width="3"/>')
s.append(f'<rect x="{gx(100):.1f}" y="{gy(0.62):.1f}" width="{gx(900)-gx(100):.1f}" height="54" rx="10" fill="#FEF3C7" stroke="#F59E0B"/>')
s.append(f'<text x="{gx(500):.1f}" y="{gy(0.62)+22:.1f}" text-anchor="middle" font-size="13" fill="#92400E">100 에폭: 훈련 100%</text><text x="{gx(500):.1f}" y="{gy(0.62)+42:.1f}" text-anchor="middle" font-size="13" fill="#92400E">테스트 0% (암기)</text>')
s.append(f'<text x="{gx(3950):.1f}" y="{gy(0.42):.1f}" text-anchor="end" font-size="13" fill="#1E3A8A">4000 에폭: 테스트 95.6% (일반화)</text>')
s.append(f'<rect x="{ox+W-170}" y="{oy+H-62}" width="160" height="50" rx="8" fill="#fff" stroke="#CBD5E1"/><line x1="{ox+W-160}" x2="{ox+W-136}" y1="{oy+H-44}" y2="{oy+H-44}" stroke="#F59E0B" stroke-width="3"/><text x="{ox+W-128}" y="{oy+H-40}" font-size="13">훈련 정확도</text><line x1="{ox+W-160}" x2="{ox+W-136}" y1="{oy+H-24}" y2="{oy+H-24}" stroke="#2563EB" stroke-width="3"/><text x="{ox+W-128}" y="{oy+H-20}" font-size="13">테스트 정확도</text>')
s.append(f'<text x="{ox+W/2}" y="{oy+H+40}" text-anchor="middle" font-size="13" fill="#475569">에폭 (전배치 AdamW, 가중치 감쇠 1.0)</text>')
s.append('<text x="380" y="368" text-anchor="middle" font-size="13" fill="#475569">(a + b) mod 31, 전체 961쌍 중 절반으로 학습. 실제 실행 결과.</text></svg>')
open(out+'02-grokking.svg','w').write("\n".join(s))
