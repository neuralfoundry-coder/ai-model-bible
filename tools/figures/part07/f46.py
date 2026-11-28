from svg import *
C="chapters/"
lineage(C+"46-anthropic/figures/01-lineage.svg","Claude 모델 계보 (2023–2026)",2023,2027,[
 ("Opus(대형)","#7C3AED",[(2024.17,"3 Opus"),(2025.39,"Opus 4","ASL-3"),(2025.6,"4.1"),(2025.9,"4.5"),(2026.1,"4.6","1M"),(2026.29,"4.7"),(2026.41,"4.8"),(2026.56,"Opus 5"),(2026.72,"5.5")]),
 ("Sonnet(중형)","#2563EB",[(2023.2,"Claude 1"),(2023.53,"Claude 2"),(2023.87,"2.1","200K"),(2024.17,"3 Sonnet"),(2024.47,"3.5"),(2024.8,"3.5 new","컴퓨터 사용"),(2025.15,"3.7","확장 사고"),(2025.39,"Sonnet 4"),(2025.74,"4.5"),(2026.13,"4.6"),(2026.5,"Sonnet 5"),(2026.74,"5.5")]),
 ("Haiku(소형)","#10B981",[(2024.17,"3 Haiku"),(2024.8,"3.5 Haiku"),(2025.78,"Haiku 4.5"),(2026.77,"Haiku 5.5")]),
 ("Mythos급","#DC2626",[(2026.26,"Mythos Preview","Glasswing"),(2026.44,"Fable 5","일반 공개"),(2026.67,"5.1"),(2026.86,"5.2")]),
 ("안전·연구","#F59E0B",[(2023.0,"Const. AI"),(2023.7,"RSP v1"),(2023.8,"SAE"),(2024.8,"RSP v2"),(2025.1,"헌법 분류기"),(2026.15,"RSP v3")]),
],links=[("Opus 4.8","Fable 5")],sub="출처: Anthropic 공식 뉴스·릴리스 노트. 파라미터·학습 토큰은 모두 비공개")
pipeline(C+"46-anthropic/figures/02-pipeline.svg","Claude 학습·배포 파이프라인 (공개 서술 수준)",[
 ("모델 학습",[("사전학습","공개 웹(robots.txt 준수)|라이선스·합성 데이터","#2563EB"),("SFT","시연·성격 학습","#10B981"),("RLHF","사람 선호|HH 데이터","#F59E0B"),("RLAIF","헌법 원칙으로|AI가 선호 라벨","#7C3AED")]),
 ("헌법 기반 AI의 SL 단계",[("초기 답변","해로운 요청에|대한 응답","#64748B"),("자기 비판","원칙 c_k 기준|문제점 지적","#7C3AED"),("자기 수정","비판 반영|재작성","#10B981"),("미세조정","수정본으로|SFT","#2563EB")]),
 ("출시 게이트 (RSP)",[("역량 평가","CBRN·사이버|자율성","#DC2626"),("ASL 판정","임계치 도달?","#F59E0B"),("보호 조치","헌법 분류기|가중치 보안","#7C3AED"),("배포","공개 or 제한|(Glasswing)","#10B981")]),
])
# ASL ladder custom
s=head(400,"AI 안전 수준(ASL) 사다리 — RSP의 조건부 약속","역량이 임계치를 넘으면 → 해당 수준 보호 조치 확보 전에는 배포·확장하지 않는다")
lv=[("ASL-1","재앙 위험 없음","예: 체스 AI, 소형 모델","#64748B"),("ASL-2","위험 역량의 초기 징후","기본 보안·사용 정책·레드팀","#10B981"),("ASL-3","CBRN에 의미 있는 도움 / 낮은 자율성","분류기 차단·탈옥 대응·가중치 보안 강화","#F59E0B"),("ASL-4+","국가급 역량 증폭 / 자율 AI 연구","정의·조치 구체화 진행 중","#DC2626")]
for i,(n,a,b,c) in enumerate(lv):
    y=320-i*70; x=60+i*40
    s+=f'<rect x="{x}" y="{y}" width="{430}" height="56" rx="10" fill="{LIGHT[c]}" stroke="{c}" stroke-width="2"/>\n<rect x="{x}" y="{y}" width="80" height="56" rx="10" fill="{c}"/><text x="{x+40}" y="{y+34}" text-anchor="middle" font-size="15" font-weight="700" fill="#fff">{n}</text>\n<text x="{x+92}" y="{y+24}" font-size="13" font-weight="700" fill="#0F172A">{E(a)}</text><text x="{x+92}" y="{y+44}" font-size="11.5" fill="#334155">{E(b)}</text>\n'
s+='<line x1="680" y1="370" x2="680" y2="90" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/><text x="694" y="230" font-size="12" fill="#475569" transform="rotate(-90 694 230)" text-anchor="middle">위험 역량 ↑ · 보호 조치 ↑</text>\n'
s+='<rect x="560" y="300" width="100" height="48" rx="10" fill="#EDE9FE" stroke="#7C3AED" stroke-width="2"/><text x="610" y="320" text-anchor="middle" font-size="11" font-weight="700">Opus 4 (2025.5)</text><text x="610" y="336" text-anchor="middle" font-size="10">ASL-3 첫 적용</text>\n<path d="M560,324 C540,324 560,184 530,184" fill="none" stroke="#7C3AED" stroke-width="1.6" stroke-dasharray="5 4" marker-end="url(#ar)"/>\n</svg>\n'
open(C+"46-anthropic/figures/03-asl-ladder.svg","w").write(s)
# 04 HH-RLHF data composition (Bai et al. 2022a)
s=head(330,"HH-RLHF 선호 비교 데이터 구성 (Bai et al. 2022a)","대화 하나에 비교가 보통 4개쯤 들어 있다. 모델이 좋아질수록 새 데이터를 더 좋은 모델로 수집")
rows=[("기본(base)","문맥 증류 52B 모델로 수집",44,42),("거부 샘플링(RS)","기본 데이터 PM으로 고른 답",52,2),("반복 온라인","약 5주, 매주 RLHF 갱신",22,0)]
x0=250; W=440; mx=60
s+=f'<rect x="250" y="62" width="14" height="14" rx="3" fill="#2563EB"/><text x="270" y="74" font-size="12" fill="#334155">도움(helpfulness)</text><rect x="400" y="62" width="14" height="14" rx="3" fill="#DC2626"/><text x="420" y="74" font-size="12" fill="#334155">무해(레드팀)</text>\n'
for i,(a,b,h,r) in enumerate(rows):
    y=96+i*70
    s+=f'<text x="{x0-12}" y="{y+16}" text-anchor="end" font-size="13" font-weight="700" fill="#0F172A">{E(a)}</text><text x="{x0-12}" y="{y+34}" text-anchor="end" font-size="10.5" fill="#475569">{E(b)}</text>\n'
    for k,(v,c) in enumerate([(h,"#2563EB"),(r,"#DC2626")]):
        w=max(W*v/mx,2); yy=y+k*24
        s+=f'<rect x="{x0}" y="{yy}" width="{w:.1f}" height="20" rx="5" fill="{c}"/><text x="{x0+w+8:.1f}" y="{yy+15}" font-size="12" font-weight="700" fill="#0F172A">{v}k</text>\n'
s+='<text x="380" y="318" text-anchor="middle" font-size="11" fill="#64748B">단위: 천 건(비교 쌍). 출처: arXiv:2204.05862 2.4절. 무해 데이터는 기본 단계에 몰려 있다</text>\n</svg>\n'
open(C+"46-anthropic/figures/04-hh-data.svg","w").write(s)
pipeline(C+"46-anthropic/figures/05-cai-numbers.svg","헌법 기반 AI의 실제 데이터 규모 (Bai et al. 2022b)",[
 ("SL-CAI — 비판·수정 데이터로 SFT",[("레드팀 프롬프트","사람 42,496 + 모델 생성|140,335 = 182,831","#DC2626"),("비판→수정 ×4","도움 RLHF 모델이|원칙 무작위 선택","#7C3AED"),("도움 프롬프트","사람 작성 135,296|프롬프트당 2개 샘플","#2563EB"),("SFT 1에폭","LR = 사전학습의 0.5배|배치 1,024","#10B981")]),
 ("RL-CAI — AI 피드백으로 선호 모델",[("답 쌍 생성","SL-CAI 모델|(RL 초기값과 동일)","#64748B"),("AI 비교 라벨","16개 원칙 중 무작위|다지선다 (A)/(B)","#7C3AED"),("CoT 라벨 보정","확률 0.4~0.6으로|클램프","#F59E0B"),("PM + RL","도움=사람 라벨|무해=AI 라벨","#10B981")]),
],note="수치 출처: Constitutional AI 논문 3.2절·4.1–4.2절")
# 06 SAE scaling
s=head(320,"Scaling Monosemanticity: SAE 크기별 특징 수와 '죽은 특징' 비율","Claude 3 Sonnet 중간층 잔차 스트림에 학습 (Templeton et al. 2024)")
bars=[("1M SAE",1.048576,0.02),("4M SAE",4.194304,0.35),("34M SAE",33.554432,0.65)]
import math
x0=150; W=520; lo=0; hi=math.log10(40)
for i,(n,v,d) in enumerate(bars):
    y=82+i*66; w=W*(math.log10(v*10)-1+0.0)/(hi) if False else W*math.log10(v+1)/math.log10(41)
    alive=w*(1-d)
    s+=f'<text x="{x0-12}" y="{y+24}" text-anchor="end" font-size="13" font-weight="700" fill="#0F172A">{n}</text><rect x="{x0}" y="{y}" width="{alive:.1f}" height="36" rx="6" fill="#2563EB"/><rect x="{x0+alive:.1f}" y="{y}" width="{w-alive:.1f}" height="36" fill="#CBD5E1"/><text x="{x0+w+8:.1f}" y="{y+16}" font-size="12" font-weight="700" fill="#0F172A">{v:,.1f}M개</text><text x="{x0+w+8:.1f}" y="{y+32}" font-size="11" fill="#DC2626">죽은 특징 약 {int(d*100)}%</text>\n'
s+='<rect x="150" y="286" width="14" height="14" rx="3" fill="#2563EB"/><text x="170" y="298" font-size="11.5" fill="#334155">살아 있는 특징(활성)</text><rect x="320" y="286" width="14" height="14" rx="3" fill="#CBD5E1"/><text x="340" y="298" font-size="11.5" fill="#334155">10⁷ 토큰 동안 한 번도 켜지지 않은 특징</text><text x="740" y="298" text-anchor="end" font-size="10.5" fill="#64748B">막대 길이: 로그 눈금</text>\n</svg>\n'
open(C+"46-anthropic/figures/06-sae-scaling.svg","w").write(s)
# 07 RSP version timeline
s=head(300,"책임 있는 확장 정책(RSP) 개정 이력 (2023–2026)","Anthropic 공식 RSP 업데이트 페이지의 시행일 기준")
vs=[(2023.72,"v1.0","2023.9.19","ASL 체계 도입"),(2024.79,"v2.0","2024.10.15","임계치·보호조치 분리"),(2025.25,"v2.1","2025.3.31","CBRN 임계치 추가"),(2025.37,"v2.2","2025.5.14","내부자 각주 수정"),(2026.15,"v3.0","2026.2.24","전면 개정·위험 보고서"),(2026.25,"v3.1","4.2",""),(2026.33,"v3.2","4.29","외부 검토"),(2026.40,"v3.3","5.26","화학·생물 임계치"),(2026.52,"v3.4","7.8","자동 R&D 임계치")]
X=lambda t:40+(t-2023.5)*680/3.3
s+='<line x1="40" y1="150" x2="720" y2="150" stroke="#475569" stroke-width="2"/>\n'
for yr in [2024,2025,2026]:
    s+=f'<line x1="{X(yr):.1f}" y1="144" x2="{X(yr):.1f}" y2="156" stroke="#475569" stroke-width="2"/><text x="{X(yr):.1f}" y="172" text-anchor="middle" font-size="11" fill="#64748B">{yr}</text>\n'
old=[x for x in vs if not x[1].startswith("v3")]
for i,(t,v,d,txt) in enumerate(old):
    x=X(t); up=(i%2==0); c="#F59E0B" if v.startswith("v2") else "#10B981"
    y=80 if up else 196
    s+=f'<circle cx="{x:.1f}" cy="150" r="6" fill="{c}"/><line x1="{x:.1f}" y1="{150-6 if up else 156}" x2="{x:.1f}" y2="{y+(34 if up else 0)}" stroke="{c}" stroke-width="1.5"/>\n'
    s+=f'<text x="{x:.1f}" y="{y+(-2 if up else 14)}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F172A">{v}</text><text x="{x:.1f}" y="{y+(13 if up else 29)}" text-anchor="middle" font-size="10.5" fill="#334155">{d}</text><text x="{x:.1f}" y="{y+(27 if up else 43)}" text-anchor="middle" font-size="10.5" fill="#475569">{E(txt)}</text>\n'
v3=[x for x in vs if x[1].startswith("v3")]
for (t,v,d,txt) in v3: s+=f'<circle cx="{X(t):.1f}" cy="150" r="5" fill="#7C3AED"/>\n'
s+='<rect x="470" y="186" width="270" height="82" rx="10" fill="#EDE9FE" stroke="#7C3AED" stroke-width="2"/>\n'
s+='<line x1="{:.1f}" y1="156" x2="600" y2="186" stroke="#7C3AED" stroke-width="1.5"/>\n'.format(X(2026.3))
lines=["v3.0 (2026.2.24) 전면 개정 — 로드맵·위험 보고서","v3.1 (4.2) AI R&D 임계치 명확화","v3.2 (4.29) LTBT 외부 검토 요청권","v3.3 (5.26) 신규 화학·생물 무기 임계치","v3.4 (7.8) 자동화 R&D 임계치 개정"]
for k,l in enumerate(lines): s+=f'<text x="482" y="{204+k*14}" font-size="10.5" fill="#1E1B4B">{E(l)}</text>\n'
s+='<text x="380" y="285" text-anchor="middle" font-size="11" fill="#64748B">출처: anthropic.com/rsp-updates. 2026년 날짜는 연도 생략</text>\n</svg>\n'
open(C+"46-anthropic/figures/07-rsp-versions.svg","w").write(s)
