from svg import *
B="chapters/44-openai/figures/"
lineage(B+"01-lineage.svg","OpenAI 모델 계보 (2018–2026)",2018,2027,[
 ("GPT 본류","#2563EB",[(2018.4,"GPT-1","117M"),(2019.1,"GPT-2","1.5B"),(2020.4,"GPT-3","175B"),(2023.2,"GPT-4","비공개"),(2024.4,"GPT-4o","옴니"),(2025.15,"GPT-4.5",""),(2025.6,"GPT-5","라우터"),(2026.3,"GPT-5.5",""),(2026.68,"GPT-6","Astra")]),
 ("정렬·대화","#7C3AED",[(2021.0,"Codex","12B"),(2022.2,"InstructGPT","RLHF"),(2022.9,"ChatGPT","GPT-3.5")]),
 ("추론 o-시리즈","#DC2626",[(2024.7,"o1",""),(2025.05,"o3-mini",""),(2025.4,"o3·o4-mini","도구")]),
 ("오픈웨이트","#10B981",[(2019.85,"GPT-2 공개","단계적"),(2025.6,"gpt-oss","117B/21B")]),
 ("멀티모달","#F59E0B",[(2021.1,"CLIP·DALL·E",""),(2022.7,"Whisper",""),(2024.1,"Sora","")]),
],links=[("GPT-3","Codex"),("GPT-3","InstructGPT"),("ChatGPT","GPT-4"),("GPT-4o","o1"),("o3·o4-mini","GPT-5"),("o3·o4-mini","gpt-oss")],sub="실선 레인=같은 계열, 점선 화살표=기법 전파. 파라미터는 공식 공개분만 표기")
pipeline(B+"02-pipeline.svg","OpenAI 학습 파이프라인의 세 세대",[
 ("① GPT-3 (2020)",[("사전학습","다음 토큰 예측|약 300B 토큰","#2563EB"),("프롬프트","퓨샷 예시만|가중치 갱신 없음","#64748B")]),
 ("② InstructGPT·ChatGPT (2022)",[("사전학습","GPT-3 계열","#2563EB"),("SFT","라벨러 시연|약 1.3만 개","#10B981"),("보상 모델","답변 순위 비교","#F59E0B"),("PPO","RM 보상 −|β·KL(π‖SFT)","#7C3AED")]),
 ("③ o-시리즈·GPT-5 (2024–)",[("사전학습","세부 비공개","#2563EB"),("SFT","추론 형식·도구","#10B981"),("추론 RL","검증 가능한 보상|긴 사고 사슬","#DC2626"),("안전 학습","safe completions|라우터","#7C3AED")]),
],note="③의 구체 알고리즘·데이터는 공개되지 않음. 단계 구성은 시스템 카드·블로그의 서술 수준")
# 03: GPT-3 family sizes (log scale)
import math
s=head(330,"GPT-3 논문의 8개 모델 크기 (로그 축)","같은 아키텍처·같은 300B 토큰으로 125M부터 175B까지 학습해 퓨샷 능력의 스케일 추세를 측정 [Brown 2020]")
ms=[("Small",0.125),("Medium",0.35),("Large",0.76),("XL",1.3),("2.7B",2.7),("6.7B",6.7),("13B",13),("175B",175)]
x0=150;W=560
def X(v): return x0+W*(math.log10(v)-math.log10(0.1))/(math.log10(300)-math.log10(0.1))
for i,(n,v) in enumerate(ms):
    y=72+i*28; c="#DC2626" if n=="175B" else "#2563EB"
    s+=f'<text x="{x0-10}" y="{y+15}" text-anchor="end" font-size="12" fill="#0F172A">GPT-3 {E(n)}</text>\n'
    s+=f'<rect x="{x0}" y="{y+2}" width="{X(v)-x0:.1f}" height="18" rx="4" fill="{c}"/>\n'
    s+=f'<text x="{X(v)+6:.1f}" y="{y+15}" font-size="11.5" fill="#334155">{v:g}B</text>\n'
for t in [0.1,1,10,100]:
    s+=f'<line x1="{X(t):.1f}" y1="68" x2="{X(t):.1f}" y2="298" stroke="#CBD5E1" stroke-dasharray="3 3"/><text x="{X(t):.1f}" y="314" text-anchor="middle" font-size="11" fill="#64748B">{t:g}B</text>\n'
s+='</svg>\n'; open(B+"03-gpt3-family.svg","w").write(s)
pipeline(B+"04-instructgpt-data.svg","InstructGPT 3단계와 각 단계의 데이터 규모 [Ouyang 2022]",[
 ("① 시연 수집 → SFT",[("프롬프트","API 사용자·라벨러|작성 프롬프트","#64748B"),("라벨러 시연","약 1.3만 개 프롬프트","#10B981"),("SFT 모델","16 에폭|코사인 학습률","#2563EB")]),
 ("② 비교 수집 → 보상 모델",[("SFT 샘플","프롬프트당|K=4~9개 답변","#64748B"),("순위 라벨","약 3.3만 개 프롬프트|K(K−1)/2 쌍","#F59E0B"),("RM 6B","스칼라 보상|쌍별 로지스틱 손실","#F59E0B")]),
 ("③ 강화학습 → PPO(-ptx)",[("새 프롬프트","약 3.1만 개|(라벨 없음)","#64748B"),("PPO","r_θ − β·KL|+ γ·사전학습 손실","#7C3AED"),("InstructGPT","1.3B·6B·175B","#DC2626")]),
],note="데이터 수치는 논문 부록 표 6(학습 분할 기준). ptx = 사전학습 분포 혼합으로 '정렬 세금' 완화")
pipeline(B+"05-o-series-safety.svg","o-시리즈·GPT-5의 안전 학습: 숙의 정렬과 안전한 완성",[
 ("숙의 정렬 [Guan 2024]",[("명세 제공","안전 정책 원문을|프롬프트에 넣어 생성","#7C3AED"),("CoT 데이터","정책 인용·추론|사람 작성 없음","#10B981"),("SFT","명세 없이도|정책 회상하도록","#2563EB"),("RL","판정 모델(명세 열람)|이 보상","#DC2626")]),
 ("안전한 완성 [Yuan 2025]",[("이중 용도 요청","의도 불명확|(생물·사이버)","#64748B"),("기존: 이진 거절","전부 응답 or|전부 거절","#DC2626"),("출력 중심 보상","정책 안에서|도움 최대화","#10B981"),("GPT-5 적용","실패 심각도 감소|도움 증가","#2563EB")]),
],note="숙의 정렬은 o-시리즈에, 안전한 완성은 GPT-5에 적용되었다고 각 논문이 밝힘")
pipeline(B+"06-gpt5-router.svg","GPT-5 시스템 구성 (GPT-5 System Card 서술 수준)",[
 ("요청 처리",[("사용자 메시지","대화 유형·복잡도|도구 필요·명시 요청","#64748B"),("실시간 라우터","신호로 지속 학습|(전환·선호·정답률)","#F59E0B"),("gpt-5-main","빠른 응답|(GPT-4o 후속)","#2563EB"),("gpt-5-thinking","깊은 추론|(o3 후속)","#DC2626")]),
 ("한도·보호",[("사용 한도 도달","mini 모델로|대체","#64748B"),("안전 학습","safe completions|아첨 감소","#10B981"),("대비 프레임워크","생물·화학 High|예방적 판정","#7C3AED"),("모니터링","분류기·계정 단위|집행","#7C3AED")]),
],note="세부 파라미터·데이터는 비공개. 괄호 안 계승 관계는 시스템 카드 표의 대응 관계")
# 07: disclosure heatmap
rows=[("GPT-1 2018",[2,2,2,2,0]),("GPT-2 2019",[2,2,1,0,1]),("GPT-3 2020",[2,2,2,0,1]),("Codex 2021",[2,2,1,2,1]),("InstructGPT 2022",[2,2,2,2,1]),("GPT-4 2023",[0,1,0,1,2]),("GPT-4o 2024",[1,1,0,1,2]),("o1 2024",[0,1,0,1,2]),("gpt-oss 2025",[2,1,1,1,2]),("GPT-5 2025",[1,1,0,1,2])]
cols=["아키텍처","데이터","하이퍼파라미터","사후학습","안전 평가"]
col={0:("#E2E8F0","없음/비공개"),1:("#FEF3C7","일부·범주만"),2:("#D1FAE5","상세 공개")}
s=head(450,"OpenAI 문서의 공개 수준 변화 (2018–2025)","44.8절 표를 색으로 옮김. 2023년을 경계로 아키텍처·하이퍼파라미터 공개가 사라지고 안전 평가가 늘어난다")
x0=190;cw=108;y0=80;rh=32
for j,c in enumerate(cols):
    s+=f'<text x="{x0+j*cw+cw/2}" y="{y0-8}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F172A">{E(c)}</text>\n'
for i,(n,v) in enumerate(rows):
    y=y0+i*rh
    s+=f'<text x="{x0-10}" y="{y+21}" text-anchor="end" font-size="12" fill="#0F172A">{E(n)}</text>\n'
    for j,k in enumerate(v):
        s+=f'<rect x="{x0+j*cw+2}" y="{y+2}" width="{cw-4}" height="{rh-4}" rx="6" fill="{col[k][0]}" stroke="#94A3B8"/>\n<text x="{x0+j*cw+cw/2}" y="{y+21}" text-anchor="middle" font-size="11" fill="#334155">{E(col[k][1])}</text>\n'
s+=f'<line x1="40" y1="{y0+5*rh}" x2="740" y2="{y0+5*rh}" stroke="#DC2626" stroke-width="2" stroke-dasharray="6 4"/><text x="380" y="{y0+10*rh+22}" text-anchor="middle" font-size="11.5" fill="#DC2626">빨간 점선 = GPT-4 기술보고서(2023.3): 이후 아키텍처·학습 세부 비공개가 기본값</text>\n'
s+='</svg>\n'; open(B+"07-disclosure.svg","w").write(s)
