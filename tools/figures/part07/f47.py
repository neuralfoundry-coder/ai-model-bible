from svg import *
C="chapters/"
lineage(C+"47-meta/figures/01-lineage.svg","Meta AI 모델 계보 (2022–2026)",2022,2027,[
 ("Llama 본류","#2563EB",[(2023.15,"LLaMA","7–65B"),(2023.55,"Llama 2","7–70B"),(2024.3,"Llama 3","8B·70B"),(2024.56,"3.1","405B"),(2024.73,"3.2","1B–90B"),(2024.95,"3.3"),(2025.27,"Llama 4","MoE")]),
 ("전사·연구","#64748B",[(2022.38,"OPT-175B","logbook"),(2022.87,"Galactica","120B"),(2023.65,"Code Llama")]),
 ("안전 도구","#7C3AED",[(2023.95,"Llama Guard"),(2024.56,"Prompt Guard"),(2024.2,"Purple Llama")]),
 ("비전·자기지도","#10B981",[(2023.3,"SAM"),(2023.6,"DINOv2"),(2024.56,"SAM 2"),(2025.45,"V-JEPA 2"),(2025.62,"DINOv3"),(2025.88,"SAM 3")]),
 ("MSL(비공개)","#DC2626",[(2025.45,"MSL 출범"),(2026.27,"Muse Spark","비공개")]),
],links=[("OPT-175B","LLaMA"),("Llama 2","Llama Guard"),("Llama 4","Muse Spark")],sub="Llama 1–3은 크기·토큰·절차 상세 공개, Llama 4는 블로그 수준, Muse는 비공개")
pipeline(C+"47-meta/figures/02-llama3-stages.svg","Llama 3 학습 단계 (The Llama 3 Herd of Models, 2024)",[
 ("사전학습 — 15.6T 토큰, 3.8×10²⁵ FLOPs, H100 최대 16K",[("① 초기 사전학습","8K 문맥|배치·길이 점진 증가","#2563EB"),("② 장문맥","8K→128K 6단계|약 0.8T 토큰","#0891B2"),("③ 어닐링","마지막 40M 토큰|LR→0, 고품질 데이터","#F59E0B"),("체크포인트 평균","Polyak averaging","#64748B")]),
 ("사후학습 — 6라운드 반복 (PPO 미사용)",[("보상 모델","사람 선호 데이터","#F59E0B"),("거부 샘플링","프롬프트당|10–30개 중 최고","#7C3AED"),("SFT","사람+합성|전문가 모델 데이터","#10B981"),("DPO","형식 토큰 마스킹|+NLL 정규화","#DC2626")]),
 ("안전·배포",[("안전 미세조정","거절·과잉거절 균형","#7C3AED"),("Llama Guard 3","입출력 분류기","#7C3AED"),("오픈웨이트 공개","Llama 3.1 License","#10B981")]),
],note="수치 출처: Grattafiori et al. 2024 (arXiv:2407.21783)")
pipeline(C+"47-meta/figures/03-llama2-rlhf.svg","Llama 2-Chat 사후학습 (Touvron et al. 2023b)",[
 ("지도 미세조정 (SFT)",[("사전학습 Llama 2","2T 토큰|문맥 4,096","#2563EB"),("SFT 데이터","고품질 주석|27,540건","#10B981"),("SFT 학습","LR 2e-5·배치 64|2 에폭","#10B981")]),
 ("보상 모델 — 선호 비교 141만 건 (Meta 수집)",[("도움 RM","순위 손실|+ 마진 m(r)","#F59E0B"),("안전 RM","순위 손실|+ 마진 m(r)","#7C3AED"),("결합 보상 Rc","안전 프롬프트 또는|Rs<0.15 → Rs 사용","#DC2626")]),
 ("반복 RLHF — V1 → V5",[("거부 샘플링","70B에서 K개 생성|최고 답으로 SFT","#7C3AED"),("작은 모델로 증류","7B·13B는|70B 샘플 사용","#64748B"),("PPO (V5)","LR 1e-6, clip 0.2|KL β 0.01/0.005","#DC2626"),("GAtt·문맥 증류","다회차 지시 유지|안전 프리프롬프트","#0891B2")]),
],note="수치 출처: arXiv:2307.09288 3장·4장")
# token budget bar chart (log scale)
import math
s=head(340,"Llama 세대별 사전학습 토큰 수 (공식 발표 기준, 로그 눈금)","65B→405B(약 6배)보다 토큰(약 21배)이 훨씬 빠르게 늘었다 — '작은 모델을 오래' 원칙")
bars=[("LLaMA 65B (2023.2)",1.4,"#64748B","A100 2,048개·약 21일"),("Llama 2 70B (2023.7)",2.0,"#2563EB","A100 시간 합계 3.3M(전 크기)"),("Llama 3.1 405B (2024.7)",15.6,"#F59E0B","H100 최대 16K·3.8×10²⁵ FLOPs"),("Llama 4 (2025.4)",30,"#DC2626","\"30T 이상\" · FP8 · 32K GPU(Behemoth)")]
x0=230; W=440; lo=math.log10(1); hi=math.log10(40)
for i,(n,v,c,d) in enumerate(bars):
    y=78+i*58; w=W*(math.log10(v)-lo)/(hi-lo)
    s+=f'<text x="{x0-12}" y="{y+22}" text-anchor="end" font-size="13" font-weight="700" fill="#0F172A">{E(n)}</text>\n<rect x="{x0}" y="{y}" width="{w:.1f}" height="32" rx="6" fill="{c}"/>\n<text x="{x0+w+8:.1f}" y="{y+22}" font-size="13" font-weight="700" fill="#0F172A">{v}T{"+" if v==30 else ""}</text>\n<text x="{x0}" y="{y+46}" font-size="10.5" fill="#475569">{E(d)}</text>\n'
for t in [1,2,5,10,20,40]:
    x=x0+W*(math.log10(t)-lo)/(hi-lo); s+=f'<line x1="{x:.1f}" y1="70" x2="{x:.1f}" y2="306" stroke="#E2E8F0"/><text x="{x:.1f}" y="320" text-anchor="middle" font-size="10" fill="#64748B">{t}T</text>\n'
s+='</svg>\n'; open(C+"47-meta/figures/04-token-budget.svg","w").write(s)
# 4D parallelism
s=head(330,"Llama 3 405B의 4D 병렬화와 단계별 MFU","GPU 그룹 순서 [TP, CP, PP, DP] — 안쪽일수록 통신이 잦아 같은 서버·가까운 스위치에 배치")
dims=[("TP 텐서 병렬","행렬을 쪼갬|8 (서버 내 NVLink)","#2563EB"),("CP 문맥 병렬","긴 시퀀스를 쪼갬|1 → 16 (128K 단계)","#0891B2"),("PP 파이프라인 병렬","층을 나눔|16","#F59E0B"),("DP 데이터 병렬","FSDP 샤딩|64 · 128 · 8","#10B981")]
for j,(a,b,c) in enumerate(dims):
    x=16+j*186
    s+=f'<rect x="{x}" y="70" width="172" height="78" rx="10" fill="{LIGHT[c]}" stroke="{c}" stroke-width="2"/><text x="{x+86}" y="94" text-anchor="middle" font-size="13" font-weight="700" fill="#0F172A">{E(a)}</text>\n'
    for k,l in enumerate(b.split("|")): s+=f'<text x="{x+86}" y="{116+k*16}" text-anchor="middle" font-size="11" fill="#334155">{E(l)}</text>\n'
rows=[("GPU 8,192 · 문맥 8K","TP8·CP1·PP16·DP64","430 TFLOPs","43%"),("GPU 16,384 · 문맥 8K","TP8·CP1·PP16·DP128","400 TFLOPs","41%"),("GPU 16,384 · 문맥 128K","TP8·CP16·PP16·DP8","380 TFLOPs","38%")]
s+='<text x="40" y="184" font-size="12" font-weight="700" fill="#334155">구성</text><text x="300" y="184" font-size="12" font-weight="700" fill="#334155">병렬 크기</text><text x="520" y="184" font-size="12" font-weight="700" fill="#334155">GPU당</text><text x="660" y="184" font-size="12" font-weight="700" fill="#334155">BF16 MFU</text>\n'
for i,(a,b,c,d) in enumerate(rows):
    y=196+i*36
    s+=f'<rect x="24" y="{y}" width="712" height="30" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/><text x="40" y="{y+20}" font-size="12" fill="#0F172A">{E(a)}</text><text x="300" y="{y+20}" font-size="12" fill="#0F172A">{E(b)}</text><text x="520" y="{y+20}" font-size="12" fill="#0F172A">{c}</text><text x="660" y="{y+20}" font-size="12" font-weight="700" fill="#DC2626">{d}</text>\n'
s+='<text x="380" y="318" text-anchor="middle" font-size="11" fill="#64748B">출처: The Llama 3 Herd of Models 표 4 (토큰/배치 16M, 모든 구성 공통)</text>\n</svg>\n'
open(C+"47-meta/figures/05-4d-parallel.svg","w").write(s)
pipeline(C+"47-meta/figures/06-sam-data-engine.svg","SAM 데이터 엔진 — 모델이 데이터를 만들고, 데이터가 모델을 키운다 (Kirillov et al. 2023)",[
 ("Segment Anything (2023) — SA-1B: 이미지 1,100만 장, 마스크 11억 개",[("① 보조 수동","주석자가 클릭|SAM이 마스크 제안","#2563EB"),("② 반자동","SAM이 확실한 것 채움|사람은 나머지","#F59E0B"),("③ 완전 자동","격자 점 프롬프트|IoU 예측으로 선별","#10B981"),("재학습","커진 데이터로|모델 갱신","#7C3AED")]),
 ("SAM 2 (2024) — 영상으로 확장",[("이미지 인코더","계층형 ViT|프레임별 특징","#2563EB"),("메모리 어텐션","과거 프레임|기억에 조건화","#0891B2"),("메모리 뱅크","첫 프레임 +|최근 N 프레임","#F59E0B"),("SA-V 데이터","영상 5.09만 개|마스크 3,550만 개","#10B981")]),
],note="SA-1B는 기존 최대 분할 데이터셋보다 마스크가 400배 많다(논문 서술). SA-V는 CC BY 4.0으로 공개")
