import sys,os; sys.path.insert(0,os.path.dirname(__file__))
from svg import *
import math, random
C="chapters/51-papers-100/figures/"
# 03 papers per era
eras=[("2012–15",17),("2016–18",15),("2019–20",14),("2021–22",20),("2023",14),("2024",13),("2025–26",7)]
kr=[3,2,2,4,3,3,2]
s=head(330,"시기별 선정 논문 수","전체 100편, 진한 부분 = 국내·한국인 연구자 논문(★ 19편)")
for i,((e,n),k) in enumerate(zip(eras,kr)):
    x=70+i*96; hh=n*10; y=270-hh
    s+=f'<rect x="{x}" y="{y}" width="64" height="{hh}" rx="6" fill="#DBEAFE" stroke="#2563EB" stroke-width="2"/>'
    s+=f'<rect x="{x}" y="{270-k*10}" width="64" height="{k*10}" rx="4" fill="#7C3AED"/>'
    s+=f'<text x="{x+32}" y="{y-6}" text-anchor="middle" font-size="12" font-weight="700" fill="#0F172A">{n}편 (★{k})</text><text x="{x+32}" y="290" text-anchor="middle" font-size="12" fill="#334155">{e}</text>\n'
s+='<text x="380" y="318" text-anchor="middle" font-size="11" fill="#64748B">2021–22년이 가장 많다: 정렬·효율·멀티모달 기법이 한꺼번에 확립된 시기</text></svg>\n'
open(C+"03-per-era.svg","w").write(s)
# 04 tokens per parameter
d=[("GPT-3 (2020)",175,300),("Gopher (2021)",280,300),("Chinchilla (2022)",70,1400),("LLaMA 7B (2023)",7,1000),("Llama 2 7B (2023)",7,2000),("Llama 3 8B (2024)",8,15000)]
s=head(90+len(d)*42+40,"파라미터당 학습 토큰 수 (로그 눈금)","점선 = Chinchilla 계산 최적점 약 20토큰/파라미터")
x0=190;x1=690;lo=0;hi=math.log10(3000);X=lambda v:x0+(math.log10(v)-lo)/(hi-lo)*(x1-x0)
H=90+len(d)*42
for v in [1,10,100,1000]:
    s+=f'<line x1="{X(v):.1f}" y1="66" x2="{X(v):.1f}" y2="{H-10}" stroke="#E2E8F0"/><text x="{X(v):.1f}" y="{H+8}" text-anchor="middle" font-size="11" fill="#64748B">{v}</text>'
s+=f'<line x1="{X(20):.1f}" y1="66" x2="{X(20):.1f}" y2="{H-10}" stroke="#DC2626" stroke-width="2" stroke-dasharray="6 4"/>'
for i,(n,p,t) in enumerate(d):
    r=t/p; y=76+i*42; c="#F59E0B" if r<20 else "#10B981"
    s+=f'<text x="{x0-8}" y="{y+19}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{E(n)}</text><rect x="{x0}" y="{y+4}" width="{max(X(r)-x0,3):.1f}" height="24" rx="6" fill="{LIGHT[c]}" stroke="{c}" stroke-width="2"/><text x="{X(r)+6:.1f}" y="{y+21}" font-size="11" fill="#0F172A">{r:,.1f}</text>\n'
s+='</svg>\n'; open(C+"04-tokens-per-param.svg","w").write(s)
# 05 attention scaling: max softmax prob vs d (simulation)
random.seed(0)
def maxp(dim,scale,T=64,trials=200):
    tot=0
    for _ in range(trials):
        q=[random.gauss(0,1) for _ in range(dim)]
        sc=[]
        for _ in range(T):
            k=[random.gauss(0,1) for _ in range(dim)]
            v=sum(a*b for a,b in zip(q,k)); sc.append(v/math.sqrt(dim) if scale else v)
        m=max(sc); e=[math.exp(x-m) for x in sc]; tot+=max(e)/sum(e)
    return tot/trials
dims=[4,16,64,256]
res=[(dd,maxp(dd,False),maxp(dd,True)) for dd in dims]
open("/Volumes/BuildSpace/tmp/f51_attn.txt","w").write("\n".join(f"d={a} noscale={b:.3f} scale={c:.3f}" for a,b,c in res))
s=head(340,"√d 스케일링이 없으면 softmax가 한 토큰에 쏠린다","키 64개, 성분 N(0,1)인 무작위 q·k, 200회 평균 최대 확률(시뮬레이션)")
for i,(dd,a,b) in enumerate(res):
    x=90+i*165
    for j,(v,c,l) in enumerate([(a,"#DC2626","스케일 없음"),(b,"#2563EB","÷√d")]):
        hh=v*220; xx=x+j*56
        s+=f'<rect x="{xx}" y="{280-hh:.1f}" width="46" height="{hh:.1f}" rx="5" fill="{c}" fill-opacity="0.8"/><text x="{xx+23}" y="{274-hh:.1f}" text-anchor="middle" font-size="11" fill="#0F172A">{v:.2f}</text>'
    s+=f'<text x="{x+51}" y="300" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">d = {dd}</text>\n'
s+='<rect x="250" y="314" width="12" height="12" fill="#DC2626"/><text x="268" y="324" font-size="11.5" fill="#334155">스케일 없음</text><rect x="380" y="314" width="12" height="12" fill="#2563EB"/><text x="398" y="324" font-size="11.5" fill="#334155">QKᵀ/√d (논문 23)</text></svg>\n'
open(C+"05-attn-scaling.svg","w").write(s)
# 06 alignment lineage
pipeline(C+"06-alignment-lineage.svg","정렬 기법의 계보 — 보상을 어디서 얻는가",[
 ("사람 선호 + 보상 모델",[("선호 학습 (26)","2017|궤적 비교→보상","#64748B"),("요약 RLHF (45)","2020|첫 LM 대규모","#F59E0B"),("InstructGPT (58)","2022|SFT→RM→PPO","#DC2626")]),
 ("보상 모델 생략·대체",[("CAI (62)","2022|AI 피드백","#7C3AED"),("DPO (69)","2023|분류 손실 하나","#2563EB"),("PRM (73)","2023|단계별 보상","#0891B2")]),
 ("검증 가능한 보상",[("GRPO (83)","2024|가치망 없는 PPO","#10B981"),("RLVR·Tülu 3 (93)","2024|정답 채점","#10B981"),("R1 (94)","2025|순수 RL 추론","#DC2626")]),
],sub="괄호 안은 100선 번호",note="흐름: 비싼 사람 라벨 → 싸고 확장 가능한 신호(AI 판정·정답 검증)로")
# 07 Korean papers timeline
lineage(C+"07-korean-papers.svg","★ 국내·한국인 연구자 논문 19편",2014,2027,[
 ("NLP 기초","#2563EB",[(2014.2,"GRU (7)"),(2014.6,"어텐션 (8)"),(2014.9,"문장 CNN (11)"),(2016.9,"BiDAF (21)")]),
 ("비전·멀티모달","#F59E0B",[(2017.9,"StarGAN (28)"),(2019.4,"CutMix (36)"),(2021.2,"ViLT (55)"),(2022.6,"Donut (66)")]),
 ("도메인·시스템","#10B981",[(2019.1,"BioBERT (37)"),(2023.7,"vLLM (76)"),(2023.8,"Prometheus (79)")]),
 ("한국어 모델·평가","#7C3AED",[(2021.4,"HyperCLOVA (53)"),(2021.6,"KLUE (54)"),(2023.7,"SOLAR (77)"),(2024.2,"KMMLU (86)"),(2024.4,"HCX (90)"),(2024.6,"EXAONE 3.0 (91)"),(2025.5,"EXAONE 4.0 (99)"),(2026.3,"국가대표 (100)")]),
],sub="괄호 안은 100선 번호. 2021년 이후 '한국어 모델·평가' 갈래가 두꺼워진다")
# 08 LoRA params
d_=4096; rs=[4,8,16,64]
s=head(320,"LoRA의 학습 파라미터 수 (d = 4,096 정방 행렬 하나)","전체 미세조정 d² = 16.8M 대비 저랭크 2·d·r")
full=d_*d_
for i,r in enumerate(rs):
    p=2*d_*r; y=80+i*52; w=max(p/full*560,4)
    s+=f'<text x="140" y="{y+22}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">r = {r}</text><rect x="150" y="{y+6}" width="{w:.1f}" height="26" rx="6" fill="#D1FAE5" stroke="#10B981" stroke-width="2"/><text x="{156+w:.1f}" y="{y+24}" font-size="11.5" fill="#0F172A">{p:,} ({p/full:.2%})</text>\n'
s+='<text x="380" y="300" text-anchor="middle" font-size="11" fill="#64748B">r=8이면 전체의 0.39% — 논문 48이 "학습 파라미터 1만 분의 1"을 말할 수 있었던 이유</text></svg>\n'
open(C+"08-lora-params.svg","w").write(s)
