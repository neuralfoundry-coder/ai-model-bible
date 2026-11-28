from svg import *
C="chapters/"
lineage(C+"45-google-deepmind/figures/01-lineage.svg","Google·DeepMind 모델 계보 (2016–2026)",2016,2027,[
 ("Google 언어","#2563EB",[(2017.45,"Transformer"),(2018.8,"BERT","340M"),(2019.8,"T5","11B"),(2021.4,"LaMDA","137B"),(2022.3,"PaLM","540B"),(2023.4,"PaLM 2")]),
 ("DeepMind 언어","#7C3AED",[(2021.9,"Gopher","280B"),(2022.25,"Chinchilla","70B·1.4T"),(2022.9,"Flamingo")]),
 ("Gemini","#DC2626",[(2023.93,"Gemini 1.0","Ultra/Pro/Nano"),(2024.15,"1.5","MoE·1M"),(2024.95,"2.0"),(2025.25,"2.5","사고 모델"),(2025.88,"Gemini 3"),(2026.38,"3.5 Flash"),(2026.78,"Gemini 4","Argon")]),
 ("Gemma(오픈)","#10B981",[(2024.13,"Gemma 1","2B·7B"),(2024.5,"Gemma 2","증류"),(2025.2,"Gemma 3","~27B"),(2026.25,"Gemma 4","Apache 2.0")]),
 ("과학·게임","#F59E0B",[(2016.2,"AlphaGo"),(2017.8,"AlphaZero"),(2020.9,"AlphaFold 2"),(2024.37,"AlphaFold 3"),(2025.6,"Genie 3")]),
],links=[("Transformer","BERT"),("PaLM 2","Gemini 1.0"),("Gemini 1.0","Gemma 1")],sub="2023.4 Google Brain + DeepMind 통합 → Google DeepMind. Gemini 크기는 Nano 외 비공개")
pipeline(C+"45-google-deepmind/figures/02-pipeline.svg","Gemini 계열 학습 파이프라인 (공개 서술 수준)",[
 ("사전학습 (TPU v4→v5p→Trillium, JAX·Pathways)",[("멀티모달 데이터","웹·코드·도서|이미지·오디오·비디오","#2563EB"),("네이티브 사전학습","텍스트·영상 토큰|교차 시퀀스","#2563EB"),("희소 MoE","1.5부터|전문가 수 비공개","#64748B")]),
 ("사후학습",[("SFT","지시·멀티모달|시연 데이터","#10B981"),("보상 모델·RLHF","사람·AI 피드백","#F59E0B"),("사고 RL","검증 가능 보상|사고 예산","#DC2626"),("FSF 평가","CCL 임계치|모델 카드","#7C3AED")]),
 ("Gemma로의 전이",[("교사 Gemini 계열","로짓 분포","#2563EB"),("지식 증류","소형 Gemma|2T~14T 토큰","#10B981"),("오픈웨이트 공개","ShieldGemma|Gemma Scope","#7C3AED")]),
],note="근거: Gemini 1.0/1.5/2.5 기술보고서, Gemma 1–3 보고서. 데이터 비율·RL 알고리즘은 공개되지 않음")
pipeline(C+"45-google-deepmind/figures/03-objectives.svg","Google 계열 세 가지 사전학습 목적 함수",[
 ("BERT (2018) — 인코더 전용, 마스크 언어 모델",[("입력","나는 [M] 를|먹었다","#2563EB"),("15% 선택","80% [MASK]|10% 무작위 · 10% 그대로","#F59E0B"),("양방향 인코더","좌우 문맥 모두 봄","#7C3AED"),("예측","가린 자리: 사과","#10B981")]),
 ("T5 (2019) — 인코더-디코더, 스팬 손상",[("입력","Thank you <X> me to|your party <Y> week","#2563EB"),("손상","15% 토큰, 평균 길이 3|스팬마다 센티널","#F59E0B"),("인코더→디코더","텍스트 입력|→ 텍스트 출력","#7C3AED"),("목표","<X> for inviting|<Y> last <Z>","#10B981")]),
 ("PaLM·Gemini — 디코더 전용, 다음 토큰 예측",[("입력","나는 사과를","#2563EB"),("인과 마스크","앞 토큰만 봄","#F59E0B"),("디코더","540B (PaLM)|Gemini 크기 비공개","#7C3AED"),("예측","다음: 먹었다","#10B981")]),
],note="BERT·T5 수치: Devlin et al. 2019, Raffel et al. 2020. T5 예시는 원 논문 그림 2를 옮긴 것")
# Chinchilla comparison
s=head(350,"같은 연산, 다른 배분 — Gopher vs Chinchilla","Hoffmann et al. 2022: 연산 최적이라면 파라미터와 토큰을 거의 같은 비율로 늘려야 한다")
rows=[("Gopher",280,300,"#64748B","5.0×10²³ FLOPs · 토큰/파라미터 ≈ 1.1"),("Chinchilla",70,1400,"#2563EB","5.9×10²³ FLOPs · 토큰/파라미터 = 20")]
for i,(n,p,t,c,d) in enumerate(rows):
    y=92+i*110
    s+=f'<text x="110" y="{y+30}" text-anchor="end" font-size="15" font-weight="700" fill="#0F172A">{n}</text>\n'
    wp=p/1400*280; wt=t/1400*280
    s+=f'<rect x="130" y="{y}" width="{wp:.1f}" height="26" rx="6" fill="{c}"/><text x="{136+wp:.1f}" y="{y+18}" font-size="12" fill="#0F172A">파라미터 {p}B</text>\n'
    s+=f'<rect x="130" y="{y+34}" width="{wt:.1f}" height="26" rx="6" fill="{LIGHT[c]}" stroke="{c}" stroke-width="2"/><text x="{136+wt:.1f}" y="{y+52}" font-size="12" fill="#0F172A">토큰 {t:,}B</text>\n'
    s+=f'<text x="130" y="{y+80}" font-size="11" fill="#475569">{E(d)}</text>\n'
s+='<rect x="560" y="82" width="184" height="200" rx="10" fill="#FFFFFF" stroke="#CBD5E1"/><text x="652" y="106" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F172A">적합식으로 본 손실</text>\n'
for k,l in enumerate(["L = E + A/N^α + B/D^β","E 1.69 · A 406.4 · B 410.7","α 0.34 · β 0.28","","Gopher: 1.69+0.052+0.251","≈ 1.993","Chinchilla: 1.69+0.083+0.163","≈ 1.937 (더 낮음)"]):
    s+=f'<text x="652" y="{130+k*19}" text-anchor="middle" font-size="11.5" fill="#334155">{E(l)}</text>\n'
s+='<text x="380" y="330" text-anchor="middle" font-size="11" fill="#64748B">FLOPs는 C≈6ND 근사. 손실 값은 논문 식 (10)에 대입한 필자 계산</text>\n</svg>\n'
open(C+"45-google-deepmind/figures/04-chinchilla.svg","w").write(s)
pipeline(C+"45-google-deepmind/figures/05-gemini-infra.svg","Gemini 학습 인프라의 진화 — 고장을 견디는 법",[
 ("Gemini 1.0 (2023) — TPU v4 SuperPod 4,096칩, 여러 데이터센터",[("단일 컨트롤러","JAX·Pathways|파이썬 1개가 전체 지휘","#2563EB"),("인메모리 복제","체크포인트 대신|살아 있는 복제본에서 복구","#10B981"),("굿풋","85% → 97%","#F59E0B"),("SDC 대응","1–2주마다 발생 예상|결정적 재실행으로 격리","#DC2626")]),
 ("Gemini 2.5 (2025) — TPU v5p 8,960칩 포드 여러 개",[("슬라이스 탄력성","고장 슬라이스 빼고 계속|약 97% 처리량 유지","#2563EB"),("분할 SDC 탐지","의심 스텝 즉시 재실행|체크섬 비교","#DC2626"),("재실행 통계","스텝의 0.25% 재실행|그중 6%가 진짜 고장","#F59E0B"),("시간 배분","93.4% TPU 연산|시간당 여러 차례 고장","#10B981")]),
],note="출처: Gemini Team 2023 §3, Gemini Team 2025 §2.3")
s=head(330,"국소·전역 어텐션 비율과 KV 캐시 (문맥 32K, 층 6개 묶음 기준)","전역층만 문맥 전체를 저장, 국소층은 창 크기만큼만 저장한다")
cfg=[("전역만 (표준 밀집)",6*32768,"#DC2626"),("1:1, 창 4,096 (Gemma 2식)",3*4096+3*32768,"#F59E0B"),("5:1, 창 1,024 (Gemma 3)",5*1024+32768,"#10B981")]
mx=6*32768; x0=250; W=420
for i,(n,v,c) in enumerate(cfg):
    y=80+i*70; w=W*v/mx
    s+=f'<text x="{x0-12}" y="{y+24}" text-anchor="end" font-size="13" font-weight="700" fill="#0F172A">{E(n)}</text>\n<rect x="{x0}" y="{y}" width="{w:.1f}" height="36" rx="6" fill="{c}"/>\n<text x="{x0+w+8:.1f}" y="{y+24}" font-size="12.5" font-weight="700" fill="#0F172A">{v/mx*100:.0f}%</text>\n<text x="{x0}" y="{y+52}" font-size="10.5" fill="#475569">저장 위치 합 {v:,}</text>\n'
s+='<text x="380" y="300" text-anchor="middle" font-size="11" fill="#64748B">필자 계산(헤드 수·차원은 같다고 가정). 보고서 그림 5: 추론 메모리 중 KV 부담 60% → 15% 미만</text>\n</svg>\n'
open(C+"45-google-deepmind/figures/06-local-global-kv.svg","w").write(s)
pipeline(C+"45-google-deepmind/figures/07-alphafold.svg","AlphaFold 2 → AlphaFold 3 구조 비교",[
 ("AlphaFold 2 (2021) — 단백질 단일 사슬",[("입력","서열 + MSA|+ 주형 구조","#2563EB"),("Evoformer","48블록|MSA·쌍 표현 갱신","#7C3AED"),("구조 모듈","잔기별 강체 프레임|불변 점 어텐션","#F59E0B"),("재순환","출력을 다시 입력|PDB + 자기증류 35만","#10B981")]),
 ("AlphaFold 3 (2024) — 단백질·핵산·리간드 복합체",[("입력","서열·SMILES|작은 MSA 모듈(4블록)","#2563EB"),("Pairformer","48블록|쌍 표현 중심","#7C3AED"),("확산 모듈","원자 좌표 직접 생성|프레임·등변성 없음","#DC2626"),("교차 증류","AF-Multimer 예측으로|환각 억제","#10B981")]),
],note="출처: Jumper et al. 2021; Abramson et al. 2024 (Nature)")
