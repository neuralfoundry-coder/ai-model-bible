from svg import *
C="chapters/51-papers-100/figures/"
# influence network: nodes (id,label,year,track)
tracks=["구조","사전학습·스케일","정렬·RL","효율·시스템","국내"]
tc=["#2563EB","#F59E0B","#7C3AED","#10B981","#DC2626"]
N=[(8,"어텐션",2014.5,0),(14,"ResNet",2015.5,0),(23,"Transformer",2017.4,0),(24,"MoE",2016.9,3),(46,"SwiGLU",2020.1,0),(50,"RoPE",2021.3,0),(84,"MLA",2024.4,0),
(30,"GPT-1",2018.0,1),(31,"BERT",2019.0,1),(40,"GPT-3",2020.8,1),(39,"스케일링",2019.9,1),(59,"Chinchilla",2022.0,1),(67,"LLaMA",2023.15,1),(85,"Llama 3",2024.55,1),
(25,"PPO",2016.9,2),(26,"인간 선호",2018.0,2),(58,"InstructGPT",2021.9,2),(62,"CAI",2022.8,2),(69,"DPO",2023.6,2),(83,"GRPO",2024.4,2),(94,"R1",2025.3,2),
(27,"혼합정밀도",2018.0,3),(61,"FlashAttn",2022.3,3),(48,"LoRA",2021.3,3),(70,"QLoRA",2023.3,3),(92,"V3 FP8",2024.5,3),
(7,"GRU",2014.4,4),(53,"HyperCLOVA",2021.4,4),(77,"SOLAR",2023.5,4),(86,"KMMLU",2024.5,4),(100,"국가대표",2025.9,4)]
E_=[(8,23),(14,23),(23,30),(23,31),(30,40),(39,40),(40,59),(59,67),(67,85),(46,67),(50,67),(26,58),(25,58),(58,62),(58,69),(83,94),(92,94),(24,92),(84,92),(27,92),(48,70),(23,61),(7,8),(40,53),(67,77),(53,100),(77,100),(31,58),(40,58)]
x0=120;x1=740;y0,y1=2014,2026.4
X=lambda t:x0+(t-y0)/(y1-y0)*(x1-x0)
h=455;s=head(h,"핵심 논문 영향 관계도 (개념적 계승, 번호=표의 번호)","인용 수가 아니라 '직접 기반이 되었다'는 관계를 저자가 선별해 표시")
TY=lambda k:100+k*72
for yr in range(2014,2027,2):
    x=X(yr); s+=f'<line x1="{x:.1f}" y1="66" x2="{x:.1f}" y2="{h-36}" stroke="#E2E8F0"/><text x="{x:.1f}" y="{h-18}" text-anchor="middle" font-size="11" fill="#64748B">{yr}</text>\n'
for k,t in enumerate(tracks):
    s+=f'<rect x="8" y="{TY(k)-14}" width="100" height="28" rx="8" fill="{tc[k]}"/><text x="58" y="{TY(k)+5}" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">{t}</text>\n'
P={}
for i,l,yr,k in N:
    P[i]=(X(yr),TY(k))
for a,b in E_:
    xa,ya=P[a];xb,yb=P[b]
    if ya==yb and xb-xa>70:
        s+=f'<path d="M{xa:.1f},{ya-14:.1f} C{xa+20:.1f},{ya-40:.1f} {xb-20:.1f},{yb-40:.1f} {xb-4:.1f},{yb-16:.1f}" fill="none" stroke="#94A3B8" stroke-width="1.4" marker-end="url(#ar)" opacity="0.8"/>\n'
    else:
        s+=f'<path d="M{xa:.1f},{ya:.1f} C{(xa+xb)/2:.1f},{ya:.1f} {(xa+xb)/2:.1f},{yb:.1f} {xb-16:.1f},{yb:.1f}" fill="none" stroke="#94A3B8" stroke-width="1.4" marker-end="url(#ar)" opacity="0.8"/>\n'
for i,l,yr,k in N:
    x,y=P[i]
    s+=f'<circle cx="{x:.1f}" cy="{y}" r="14" fill="{LIGHT[tc[k]]}" stroke="{tc[k]}" stroke-width="2"/><text x="{x:.1f}" y="{y+4}" text-anchor="middle" font-size="10" font-weight="700" fill="#0F172A">{i}</text>\n'
    s+=f'<text x="{x:.1f}" y="{y+29}" text-anchor="middle" font-size="10" fill="#334155">{E(l)}</text>\n'
s+='</svg>\n'; open(C+"01-influence-network.svg","w").write(s)
pipeline(C+"02-pipeline-map.svg","100선이 기여한 현대 LLM 학습 파이프라인의 단계",[
 ("데이터·토큰화",[("토큰화","BPE(20)|SentencePiece(32)","#64748B"),("임베딩","word2vec(2)|GloVe(12)","#64748B"),("평가 데이터","KLUE(54)·KMMLU(86)|HumanEval(52)","#DC2626")]),
 ("구조",[("어텐션","어텐션(8)|Transformer(23)","#2563EB"),("위치·FFN","RoPE(50)|SwiGLU(46)","#2563EB"),("확장 구조","MoE(24)·MLA(84)|Mamba(72)","#2563EB"),("정규화·잔차","LN(18)·BN(13)|ResNet(14)","#2563EB")]),
 ("사전학습·시스템",[("스케일 법칙","Kaplan(39)|Chinchilla(59)","#F59E0B"),("병렬화","Megatron(35)|ZeRO(41)","#10B981"),("저정밀","혼합정밀(27)|FP8(92)","#10B981"),("확장 기법","DUS(77)|증류(15)","#10B981")]),
 ("사후학습·배포",[("SFT·지시","FLAN(56)|InstructGPT(58)","#7C3AED"),("선호 학습","PPO(25)·DPO(69)|CAI(62)","#7C3AED"),("추론 RL","PRM(73)·GRPO(83)|RLVR(93)·R1(94)","#7C3AED"),("효율 적응·서빙","LoRA(48)·QLoRA(70)|vLLM(76)","#10B981")]),
])
