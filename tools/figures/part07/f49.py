from svg import *
C="chapters/49-europe-others/figures/"
lineage(C+"01-lineage.svg","유럽·기타 주요 모델 계보 (2022–2026)",2022,2027,[
 ("Mistral","#F59E0B",[(2023.72,"Mistral 7B","SWA"),(2023.95,"Mixtral","8x7B"),(2024.3,"8x22B"),(2024.55,"Large 2","123B"),(2025.05,"Small 3"),(2025.45,"Magistral","RL"),(2025.92,"Mistral 3","675B/41B"),(2026.2,"Small 4"),(2026.33,"Med 3.5")]),
 ("xAI","#0F172A",[(2023.85,"Grok-1","314B MoE"),(2024.6,"Grok-2"),(2025.13,"Grok 3"),(2025.52,"Grok 4"),(2025.88,"4.1")]),
 ("Cohere","#7C3AED",[(2024.2,"Command R"),(2024.5,"Aya 23"),(2025.2,"Command A","111B")]),
 ("AI2 OLMo","#10B981",[(2024.1,"OLMo 1"),(2024.88,"OLMo 2","Tülu 3"),(2025.88,"OLMo 3","완전 공개")]),
 ("국가·공공","#2563EB",[(2022.55,"BLOOM","176B"),(2023.4,"Falcon 40B"),(2023.7,"Falcon 180B"),(2025.4,"Falcon-H1","하이브리드"),(2025.67,"Apertus","스위스")]),
],links=[("Mistral 7B","Falcon-H1")][:0],sub="xAI 레인 색은 구분용. 수치는 공식 발표·보고서 기준")
s=head(400,"'오픈'의 스펙트럼 — 무엇을 공개하는가","●=공개  ◐=부분/제한  ○=비공개 (2026년 11월 기준 대표 모델)")
cols=["가중치","상업 이용","학습 코드","학습 데이터","중간 체크포인트","기술보고서"]
rows=[("OLMo 3 (AI2)",["●","●","●","●","●","●"],"#10B981"),("Apertus (스위스)",["●","●","●","◐","◐","●"],"#10B981"),("Qwen3 / DeepSeek",["●","●","○","○","○","●"],"#F59E0B"),("Mistral Large 3",["●","●","○","○","○","◐"],"#F59E0B"),("Llama 3.1",["●","◐","○","○","○","●"],"#2563EB"),("Command A",["●","○","○","○","○","●"],"#7C3AED"),("Grok 4 / GPT-5",["○","—","○","○","○","◐"],"#DC2626")]
x0=200; cw=88
for j,c in enumerate(cols): s+=f'<text x="{x0+cw*j+cw/2}" y="82" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">{c}</text>\n'
for i,(n,v,c) in enumerate(rows):
    y=98+i*40
    s+=f'<rect x="16" y="{y}" width="728" height="34" rx="8" fill="{LIGHT[c]}" stroke="{c}" stroke-width="1.5"/>\n<text x="28" y="{y+22}" font-size="12.5" font-weight="700" fill="#0F172A">{E(n)}</text>\n'
    for j,m in enumerate(v): s+=f'<text x="{x0+cw*j+cw/2}" y="{y+23}" text-anchor="middle" font-size="16" fill="{c if m!="○" else "#94A3B8"}">{m}</text>\n'
s+='<text x="380" y="388" text-anchor="middle" font-size="11" fill="#64748B">Llama 상업 이용 ◐: MAU 7억 초과 시 별도 허가. Command A ○: CC-BY-NC. Apertus 데이터 ◐: 처리 파이프라인·출처 공개</text>\n</svg>\n'
open(C+"02-openness.svg","w").write(s)
pipeline(C+"03-olmo-pipeline.svg","완전 공개 학습 파이프라인 예: OLMo 2·3 + Tülu 3",[
 ("기반 학습 (데이터·코드·체크포인트 공개)",[("사전학습","Dolma 계열 웹·코드·논문|OLMo 3: 약 5.9T 혼합","#2563EB"),("중기 학습","Dolmino: 고품질|수학·지시 데이터","#0891B2"),("장문맥 확장","OLMo 3: 65K","#64748B")]),
 ("사후학습 Tülu 3 레시피",[("SFT","공개 지시 데이터|+ 합성 페르소나","#10B981"),("DPO","온정책 선호쌍|(LLM 판정)","#F59E0B"),("RLVR","검증 가능한 보상|수학·지시 준수","#DC2626")]),
 ("검증 도구",[("중간 체크포인트","능력 형성 시점 추적","#7C3AED"),("OlmoTrace","출력 ↔ 학습 데이터|역추적","#7C3AED"),("OLMES","재현 가능 평가","#7C3AED")]),
],note="근거: Groeneveld 2024, OLMo 2025, Lambert 2024, Olmo 3 보고서(arXiv:2512.13961)")
