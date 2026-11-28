import sys,os; sys.path.insert(0,os.path.dirname(__file__))
from svg import *
import math
C="chapters/50-korea/figures/"
# 04 total vs active params
data=[("EXAONE 4.0 32B",32,32,"#DC2626"),("Solar Open",102.6,12,"#7C3AED"),("K-EXAONE",236,23,"#DC2626"),("Solar Open 2",250,15,"#7C3AED"),
("Motif 3 beta",314,13,"#64748B"),("A.X K1",519,33,"#F59E0B"),("A.X K2",688,33,"#F59E0B"),("K-EXAONE 2.0",750,37,"#DC2626")]
h=90+len(data)*40+50; s=head(h,"총 파라미터와 활성 파라미터 (로그 눈금)","옅은 막대 = 총 파라미터, 진한 막대 = 토큰당 활성 파라미터 · 공개 수치만")
x0=170;x1=620;lo=0;hi=math.log10(1000)
X=lambda v:x0+(math.log10(v)-lo)/(hi-lo)*(x1-x0)
for v in [1,10,100,1000]:
    x=X(v);s+=f'<line x1="{x:.1f}" y1="66" x2="{x:.1f}" y2="{h-50}" stroke="#E2E8F0"/><text x="{x:.1f}" y="{h-32}" text-anchor="middle" font-size="11" fill="#64748B">{v}B</text>\n'
for i,(n,t,a,c) in enumerate(data):
    y=76+i*40
    s+=f'<text x="{x0-8}" y="{y+19}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{E(n)}</text>'
    s+=f'<rect x="{x0}" y="{y+4}" width="{X(t)-x0:.1f}" height="24" rx="6" fill="{LIGHT[c]}" stroke="{c}" stroke-width="1.5"/>'
    s+=f'<rect x="{x0}" y="{y+8}" width="{X(a)-x0:.1f}" height="16" rx="5" fill="{c}"/>'
    s+=f'<text x="{X(t)+6:.1f}" y="{y+21}" font-size="11" fill="#0F172A">{t:g}B / {a:g}B ({a/t:.0%})</text>\n'
s+=f'<text x="380" y="{h-12}" text-anchor="middle" font-size="11" fill="#64748B">MoE가 커질수록 활성 비율은 5% 안팎으로 떨어진다 — 메모리는 총량, 연산은 활성량이 좌우</text></svg>\n'
open(C+"04-total-active.svg","w").write(s)
# 05 pretraining curricula (stacked token bars)
cur=[("EXAONE 4.0 32B","총 14T",[(14,"사전학습 14T","#DC2626")]),
("K-EXAONE","총 11T",[(11,"3단계 커리큘럼 11T","#DC2626")]),
("A.X K1","약 10T",[(7,"1단계 일반 7T","#F59E0B"),(1.66,"2단계 1.66T","#0891B2"),(0.6,"장문","#7C3AED")]),
("Solar Open","약 19.7T",[(18.2,"Phase 1–2(필터 강화·합성 비율 10→64%)","#7C3AED"),(1.5,"P3","#10B981")]),
("HCX 32B Think","1단계 6T(이후 미기재)",[(6,"1단계 4K 6T","#10B981")]),
("Kanana 8B","3T",[(2.7,"1단계 2.7T","#2563EB"),(0.3,"2","#0891B2")])]
h=90+len(cur)*52+40; s=head(h,"사전학습 토큰 예산과 단계 구성","각 기술보고서에 적힌 단계별 토큰(조 단위). 막대 길이는 선형")
x0=150;x1=730;mx=20
for v in range(0,21,5):
    x=x0+v/mx*(x1-x0);s+=f'<line x1="{x:.1f}" y1="66" x2="{x:.1f}" y2="{h-46}" stroke="#E2E8F0"/><text x="{x:.1f}" y="{h-30}" text-anchor="middle" font-size="11" fill="#64748B">{v}T</text>\n'
for i,(n,tot,st) in enumerate(cur):
    y=76+i*52; xx=x0
    s+=f'<text x="{x0-8}" y="{y+16}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{E(n)}</text><text x="{x0-8}" y="{y+31}" text-anchor="end" font-size="10" fill="#64748B">{E(tot)}</text>'
    for (v,l,c) in st:
        w=v/mx*(x1-x0)
        s+=f'<rect x="{xx:.1f}" y="{y}" width="{w:.1f}" height="34" rx="6" fill="{LIGHT[c]}" stroke="{c}" stroke-width="1.5"/>'
        if tw(l,10)<w-6: s+=f'<text x="{xx+w/2:.1f}" y="{y+21}" text-anchor="middle" font-size="10" fill="#0F172A">{E(l)}</text>'
        xx+=w
    s+='\n'
s+=f'<text x="380" y="{h-10}" text-anchor="middle" font-size="11" fill="#64748B">공통 패턴: 넓고 거친 데이터 → 좁고 질 높은 데이터(추론·수학·코드·합성) → 문맥 확장</text></svg>\n'
open(C+"05-curricula.svg","w").write(s)
# 06 DUS
s=head(330,"깊이 확장(DUS) — 층을 복제해 모델을 깊게","SOLAR 10.7B: 32층 두 벌에서 겹치는 8층씩을 잘라 48층으로 잇고 계속 사전학습")
def stack(x,y,n,c,lab,cut=None):
    o=f'<text x="{x+60}" y="{y-8}" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">{E(lab)}</text>'
    for k in range(n):
        cc=c; op=1
        if cut and cut[0]<=k<cut[1]: cc="#DC2626"; op=0.35
        o+=f'<rect x="{x}" y="{y+k*6.5:.1f}" width="120" height="5" rx="1.5" fill="{cc}" fill-opacity="{op}"/>'
    return o+'\n'
s+=stack(40,90,32,"#2563EB","원본 32층",cut=(24,32))
s+=stack(210,90,32,"#F59E0B","복제본 32층",cut=(0,8))
s+='<text x="100" y="315" text-anchor="middle" font-size="11" fill="#DC2626">뒤 8층 제거</text><text x="270" y="315" text-anchor="middle" font-size="11" fill="#DC2626">앞 8층 제거</text>'
s+='<line x1="350" y1="190" x2="430" y2="190" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/>'
s+='<text x="390" y="180" text-anchor="middle" font-size="11" fill="#334155">이어 붙이기</text>'
for k in range(48):
    c="#2563EB" if k<24 else "#F59E0B"
    s+=f'<rect x="450" y="{78+k*4.7:.1f}" width="120" height="3.6" rx="1" fill="{c}"/>'
s+='<text x="510" y="70" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">48층 (10.7B)</text>'
s+='<text x="590" y="130" font-size="11" fill="#334155">· 원본 0–23층</text><text x="590" y="250" font-size="11" fill="#334155">· 복제 8–31층</text>'
s+='<text x="590" y="290" font-size="11" fill="#64748B">→ 계속 사전학습으로</text><text x="590" y="305" font-size="11" fill="#64748B">  이음매 성능 회복</text></svg>\n'
open(C+"06-dus.svg","w").write(s)
# 07 post-training pipelines
pipeline(C+"07-posttrain.svg","사후학습 파이프라인 비교 (기술보고서 기준)",[
 ("LG K-EXAONE",[("대규모 SFT","도구·웹검색|에이전트 데이터","#2563EB"),("RL(AGAPO)","검증 가능 보상|KL 없음·라우터 고정","#DC2626"),("선호 학습","GrouPER|루브릭 보상","#10B981")]),
 ("업스테이지 Solar Open",[("SFT","난이도 분류기|에이전트 시뮬레이션","#2563EB"),("RL A: GSPO","SnapPO 비동기|약 20만 프롬프트","#DC2626"),("RL B: 반복 DPO","안전·한국 문화|KL 정규화","#10B981")]),
 ("SKT A.X K1",[("SFT 두 갈래","지시 291만|추론 460만","#2563EB"),("선형 병합","0.8·think|+0.2·non-think","#F59E0B"),("Think-Fusion SFT","같은 질문|두 모드 응답","#7C3AED"),("RL","DAPO+GSPO|정답 ±1","#DC2626")]),
 ("네이버 HCX 32B Think",[("텍스트·멀티모달 SFT","통과 궤적만|4단계 MSFT","#2563EB"),("RLVR·Agent-RL","GRPO 변형|SWE 128K","#DC2626"),("RLHF","보상모델+PPO|형식·언어 벌점","#10B981")]),
 ("KT 믿:음 2.0",[("능력별 SFT","지시·RAG·도구|안전 7×56","#2563EB"),("가중치 병합","능력별 모델|합치기","#F59E0B"),("선호 최적화","온·오프라인|RL","#10B981")]),
],sub="공통: 추론(생각) 모드와 일반 모드를 한 모델에 통합, 검증 가능 보상 RL 뒤에 선호 정렬",note="세부 하이퍼파라미터는 보고서마다 공개 범위가 다르다")
# 08 KV cache
s=head(300,"K-EXAONE의 KV 캐시 — 하이브리드 어텐션의 효과","시퀀스 1개, 256K 토큰, BF16, KV 헤드 8 × 128차원 (실습 계산 결과)")
bars=[("48층 모두 전역",48.0,"#DC2626"),("전역 12 + SWA 36 (창 4,096)",12.56,"#F59E0B"),("전역 12 + SWA 36 (창 128)",12.02,"#10B981")]
for i,(l,v,c) in enumerate(bars):
    y=80+i*62; w=v/50*480
    s+=f'<text x="230" y="{y+24}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{E(l)}</text><rect x="240" y="{y}" width="{w:.1f}" height="36" rx="8" fill="{LIGHT[c]}" stroke="{c}" stroke-width="2"/><text x="{246+w:.1f}" y="{y+24}" font-size="12" fill="#0F172A">{v:.2f} GiB</text>\n'
s+='<text x="380" y="285" text-anchor="middle" font-size="11" fill="#64748B">전역 층 수를 1/4로 줄인 것이 대부분의 절감(75%)을 만들고, 창 축소는 남은 0.5GiB를 덜어 준다</text></svg>\n'
open(C+"08-kvcache.svg","w").write(s)
