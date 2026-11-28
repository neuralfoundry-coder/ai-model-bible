import sys,os; sys.path.insert(0,os.path.dirname(__file__))
from svg import *
C="chapters/49-europe-others/figures/"
# 04 Mixtral parameter breakdown
s=head(330,"Mixtral 8x7B의 파라미터는 어디에 있나","실습 계산 결과(공개 구성값 기준) — 막대 길이는 파라미터 수에 비례")
rows=[("Mistral 7B",[(1.61,"공유 1.61B","#64748B"),(5.64,"FFN 5.64B","#2563EB")]),
("Mixtral 총 46.7B",[(1.61,"공유","#64748B")]+[(5.64,f"전문가 {i+1}","#2563EB" if i<2 else "#93C5FD") for i in range(8)]),
("토큰당 활성 12.9B",[(1.61,"공유","#64748B"),(5.64,"선택 1","#2563EB"),(5.64,"선택 2","#2563EB")])]
x0=150;sc=600/47
for i,(n,segs) in enumerate(rows):
    y=80+i*70;x=x0
    s+=f'<text x="{x0-8}" y="{y+24}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{E(n)}</text>'
    for v,l,c in segs:
        w=v*sc; s+=f'<rect x="{x:.1f}" y="{y}" width="{w-1.5:.1f}" height="38" rx="5" fill="{c}" fill-opacity="0.85"/>'
        if tw(l,10)<w-4: s+=f'<text x="{x+w/2:.1f}" y="{y+23}" text-anchor="middle" font-size="10" fill="#fff" font-weight="700">{E(l)}</text>'
        x+=w
    s+='\n'
s+='<text x="380" y="300" text-anchor="middle" font-size="11.5" fill="#334155">전문가는 FFN만 8벌 복제되고 어텐션·임베딩(약 1.6B)은 공유 → 8×7B=56B가 아니라 46.7B</text>'
s+='<text x="380" y="318" text-anchor="middle" font-size="11" fill="#64748B">top-2 라우팅: 층마다 8개 중 2개 전문가만 계산 → 활성 약 12.9B</text></svg>\n'
open(C+"04-mixtral-params.svg","w").write(s)
# 05 Command A post-training
pipeline(C+"05-command-a-merge.svg","Command A의 탈중앙 사후학습 — 전문가 학습과 병합",[
 ("1단계 중앙",[("기본 모델","μP 탐색|SWA:전역 3:1","#64748B"),("Instruct","공통 SFT","#2563EB")]),
 ("2단계 분산",[("SFT 전문가 ×6","영역별 데이터|혼합 최적화","#F59E0B"),("SFT Soup","가중 병합","#7C3AED")]),
 ("3단계 분산",[("RL 전문가 ×6","영역별 RL|쌍 비교·검증 보상","#DC2626"),("RL Soup","가중 병합","#7C3AED")]),
 ("4단계 중앙",[("다듬기(polish)","best-of-N·오프라인 선호|온라인 RL 교대","#10B981"),("최종 모델","SRPO 체크포인트","#2563EB")]),
],sub="Cohere 기술보고서(arXiv:2504.00698) 그림 3을 바탕으로 재구성",note="병합 가중치만 바꿔 재학습 없이 영역 간 균형을 사후 조정할 수 있다")
# 06 fully-open token budgets
data=[("OLMo 1 7B",2.46,"#10B981"),("OLMo 2 7B",4.05,"#10B981"),("OLMo 2 32B",6.6,"#10B981"),("Olmo 3 (사전학습 혼합)",5.9,"#10B981"),("Apertus 8B·70B",15,"#7C3AED"),("Falcon 180B",3.5,"#F59E0B"),("BLOOM 176B",0.366,"#2563EB")]
h=80+len(data)*42+50; s=head(h,"공개 모델들의 학습 토큰 규모","조 단위(T). OLMo 2는 중간 학습 포함 총량. 각 논문·보고서 기준")
x0=200;sc=500/16
for v in range(0,17,4):
    x=x0+v*sc;s+=f'<line x1="{x:.1f}" y1="66" x2="{x:.1f}" y2="{h-46}" stroke="#E2E8F0"/><text x="{x:.1f}" y="{h-30}" text-anchor="middle" font-size="11" fill="#64748B">{v}T</text>'
for i,(n,v,c) in enumerate(data):
    y=74+i*42
    s+=f'<text x="{x0-8}" y="{y+20}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{E(n)}</text><rect x="{x0}" y="{y+4}" width="{max(v*sc,3):.1f}" height="26" rx="6" fill="{LIGHT[c]}" stroke="{c}" stroke-width="2"/><text x="{x0+v*sc+6:.1f}" y="{y+22}" font-size="11.5" fill="#0F172A">{v:g}T</text>\n'
s+=f'<text x="380" y="{h-10}" text-anchor="middle" font-size="11" fill="#64748B">3년 사이 완전 공개 모델의 데이터 규모가 약 6배로 커졌다</text></svg>\n'
open(C+"06-open-tokens.svg","w").write(s)
