from svg import *
import math
C="chapters/50-korea/figures/"
lineage(C+"01-lineage.svg","국내 주요 모델 계보 (2021–2026)",2021,2027,[
 ("네이버","#10B981",[(2021.4,"HyperCLOVA","204B"),(2023.65,"HCX","비공개"),(2025.3,"SEED","0.5–3B"),(2025.5,"THINK"),(2025.98,"SEED 32B Think","독파모 1차")]),
 ("LG AI연구원","#DC2626",[(2021.95,"EXAONE 1.0"),(2023.55,"2.0"),(2024.6,"3.0","7.8B 오픈"),(2024.95,"3.5"),(2025.53,"4.0","32B"),(2025.99,"K-EXAONE","236B"),(2026.58,"K-EX 2.0","750B")]),
 ("업스테이지","#7C3AED",[(2023.95,"SOLAR","10.7B DUS"),(2024.7,"Solar Pro"),(2025.55,"Pro 2"),(2025.99,"Solar Open","102B/12B"),(2026.55,"Open 2","250B")]),
 ("SKT","#F59E0B",[(2025.53,"A.X 4.0","Qwen 기반"),(2025.6,"A.X 3.1"),(2025.99,"A.X K1","519B"),(2026.57,"A.X K2","688B")]),
 ("카카오","#2563EB",[(2021.85,"KoGPT","6B"),(2025.13,"Kanana"),(2025.38,"1.5"),(2025.97,"Kanana-2","MLA+MoE")]),
 ("KT·NC·기타","#64748B",[(2022.8,"믿:음 1"),(2023.6,"VARCO"),(2025.5,"믿:음 2.0","MIT"),(2026.15,"K 2.5 Pro"),(2026.58,"Motif 3β","314B")]),
],sub="2025.8 독파모 출범 이후 수백B MoE를 처음부터 학습·공개하는 흐름이 뚜렷하다")
# map scatter
s=head(470,"국내 모델 지도 — 규모와 개방도","가로: 총 파라미터(로그), 세로: 개발 주체. 원 크기 ∝ 활성 파라미터(MoE), 색: 라이선스")
orgs=["네이버","LG AI연구원","업스테이지","SKT","카카오","KT","모티프"]
lic={"apache":"#10B981","custom":"#F59E0B","nc":"#DC2626","unk":"#94A3B8"}
pts=[("네이버","SEED 0.5B",0.5,0.5,"custom"),("네이버","SEED Think 14B",14,14,"custom"),("네이버","32B Think",32,32,"custom"),
("LG AI연구원","EXAONE 4.0 1.2B",1.2,1.2,"nc"),("LG AI연구원","3.0 7.8B",7.8,7.8,"nc"),("LG AI연구원","4.0 32B",32,32,"nc"),("LG AI연구원","K-EXAONE",236,23,"custom"),("LG AI연구원","K-EX 2.0",750,37,"apache"),
("업스테이지","SOLAR 10.7B",10.7,10.7,"apache"),("업스테이지","Solar Open",102,12,"custom"),("업스테이지","Open 2",250,15,"unk"),
("SKT","A.X 4.0 72B",72,72,"apache"),("SKT","A.X K1",519,33,"unk"),("SKT","A.X K2",688,33,"unk"),
("카카오","Kanana 1.5 2.1B",2.1,2.1,"apache"),("카카오","8B",8,8,"apache"),("카카오","Kanana-2",32,3,"custom"),
("KT","믿:음 2.0 Mini",2.3,2.3,"apache"),("KT","Base 11.5B",11.5,11.5,"apache"),
("모티프","Motif 2.6B",2.6,2.6,"apache"),("모티프","Motif 3β",314,13,"unk")]
x0=130;x1=730;lo=math.log10(0.3);hi=math.log10(1000)
X=lambda p:x0+(math.log10(p)-lo)/(hi-lo)*(x1-x0)
for v in [1,10,100,1000]:
    x=X(v); s+=f'<line x1="{x:.1f}" y1="70" x2="{x:.1f}" y2="400" stroke="#E2E8F0"/><text x="{x:.1f}" y="418" text-anchor="middle" font-size="11" fill="#64748B">{v if v<1000 else "1T"}{"B" if v<1000 else ""}</text>\n'
for i,o in enumerate(orgs):
    y=95+i*46; s+=f'<text x="120" y="{y+4}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{o}</text><line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#CBD5E1" stroke-dasharray="3 3"/>\n'
from collections import defaultdict
cnt=defaultdict(int)
for o,n,t,a,l in pts:
    y=95+orgs.index(o)*46; x=X(t); r=4+2.2*math.sqrt(a)
    r=min(r,16)
    s+=f'<circle cx="{x:.1f}" cy="{y}" r="{r:.1f}" fill="{lic[l]}" fill-opacity="0.75" stroke="#fff" stroke-width="1.5"/>\n'
    k=cnt[o]; cnt[o]+=1
    side={'K-EXAONE':-1,'K-EX 2.0':-1,'Open 2':1,'Solar Open':-1,'A.X 4.0 72B':-1,'A.X K1':1,'A.X K2':-1,'4.0 32B':1,'32B Think':-1,'3.0 7.8B':1}.get(n,None)
    if side is not None: k=0 if side<0 else 1
    s+=f'<text x="{x:.1f}" y="{y+(-r-4 if k%2==0 else r+12):.1f}" text-anchor="middle" font-size="9.5" fill="#0F172A">{E(n)}</text>\n'
for i,(k,lab) in enumerate([("apache","Apache 2.0 / MIT"),("custom","자체 라이선스"),("nc","비상업 연구용"),("unk","모델 카드 확인 필요")]):
    x=110+i*165; s+=f'<circle cx="{x}" cy="445" r="7" fill="{lic[k]}"/><text x="{x+12}" y="449" font-size="11.5" fill="#334155">{lab}</text>\n'
s+='</svg>\n'; open(C+"02-korea-map.svg","w").write(s)
pipeline(C+"03-dokpamo-pipeline.svg","독자 AI 파운데이션 모델 프로젝트와 국내 모델 학습 파이프라인",[
 ("사업 경과 (과기정통부·NIPA)",[("2025.8 본선","5팀 선정|네이버·업스테이지·SKT|NC·LG","#2563EB"),("2026.1 1차","LG·SKT·업스테이지|통과 (+모티프 추가)","#F59E0B"),("2026.8 2차","LG·SKT·업스테이지|통과, 모티프 탈락","#F59E0B"),("2027 초 3차","최종 2팀|(예정)","#DC2626")]),
 ("2차 평가 배점",[("벤치마크 40","글로벌·한국어|독자성 지표","#2563EB"),("전문가 35","분야 전문가|정성 평가","#7C3AED"),("사용자 25","일반 국민|사용성","#10B981")]),
 ("국내 독자 모델의 전형적 학습 파이프라인",[("한국어 토크나이저","한·영·코드|어휘 재설계","#64748B"),("처음부터 사전학습","MoE 수백B|10~20T 토큰","#2563EB"),("확장·압축","DUS·가지치기|증류로 가족화","#0891B2"),("사후학습","SFT·DPO·RL|에이전트·추론","#7C3AED")]),
])
