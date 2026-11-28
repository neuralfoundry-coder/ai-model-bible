from svg import *
C="chapters/"
lineage(C+"48-china-ecosystem/figures/01-lineage.svg","중국 주요 모델 계보 (2023–2026)",2023,2027,[
 ("DeepSeek","#2563EB",[(2023.85,"LLM 67B"),(2024.05,"MoE"),(2024.15,"Math","GRPO"),(2024.37,"V2","MLA"),(2024.98,"V3","671B·FP8"),(2025.06,"R1","RL 추론"),(2025.65,"V3.1"),(2025.95,"V3.2","DSA"),(2026.31,"V4","1.6T")]),
 ("Qwen","#F59E0B",[(2023.7,"Qwen"),(2024.45,"Qwen2"),(2024.72,"Qwen2.5","18T"),(2025.2,"QwQ"),(2025.33,"Qwen3","36T"),(2025.7,"3-Next"),(2026.13,"Qwen3.5","397B"),(2026.28,"3.6")]),
 ("Kimi","#7C3AED",[(2025.05,"k1.5"),(2025.53,"K2","1T·Muon"),(2025.85,"K2 Thinking"),(2026.55,"K3")]),
 ("GLM·MiniMax","#10B981",[(2024.4,"GLM-4"),(2025.04,"MiniMax-01","선형 어텐션"),(2025.45,"M1"),(2025.57,"GLM-4.5"),(2026.12,"GLM-5","744B")]),
],links=[("Math","R1"),("R1","QwQ"),("V2","K2")],sub="점선: 기법 전파(GRPO, MLA 등). 수치는 각 기술보고서·공식 발표 기준")
# cost bar chart
s=head(330,"공개된 학습 GPU 시간 비교 (단위: 백만 GPU 시간)","DeepSeek-V3는 '최종 학습 실행'만 포함 — 사전 연구·소거 실험 비용 제외 (보고서 명시)")
bars=[("DeepSeek-V3 (H800)",2.788,"#2563EB","사전학습 2.664 + 장문맥 0.119 + 사후학습 0.005"),("Llama 3.1 405B (H100)",30.84,"#F59E0B","모델 카드 기준, 학습 전체")]
mx=32; x0=200; W=500
for i,(n,v,c,d) in enumerate(bars):
    y=90+i*95
    s+=f'<text x="{x0-12}" y="{y+26}" text-anchor="end" font-size="13" font-weight="700" fill="#0F172A">{E(n)}</text>\n'
    s+=f'<rect x="{x0}" y="{y}" width="{W*v/mx:.1f}" height="40" rx="6" fill="{c}"/>\n<text x="{x0+W*v/mx+8:.1f}" y="{y+26}" font-size="14" font-weight="700" fill="#0F172A">{v}M</text>\n<text x="{x0}" y="{y+60}" font-size="11" fill="#475569">{E(d)}</text>\n'
for t in range(0,33,5):
    x=x0+W*t/mx; s+=f'<line x1="{x:.1f}" y1="80" x2="{x:.1f}" y2="270" stroke="#E2E8F0"/><text x="{x:.1f}" y="288" text-anchor="middle" font-size="10" fill="#64748B">{t}</text>\n'
s+='<text x="380" y="315" text-anchor="middle" font-size="11.5" fill="#334155">V3: 2.788M × $2/시간 ≈ $5.576M (보고서 환산). R1 단계 RL은 Nature 보충자료 기준 약 $0.29M 추가</text>\n</svg>\n'
open(C+"48-china-ecosystem/figures/02-cost-compare.svg","w").write(s)
pipeline(C+"48-china-ecosystem/figures/03-r1-pipeline.svg","DeepSeek-R1 학습 파이프라인 (DeepSeek-AI 2025)",[
 ("R1-Zero: SFT 없이 순수 RL",[("V3-Base","671B/37B MoE","#2563EB"),("GRPO","그룹 G개 샘플|표준화 이점","#DC2626"),("규칙 보상","정답 검증 + 형식|(<think> 태그)","#F59E0B"),("R1-Zero","자기 검증 출현|가독성·언어혼합 문제","#64748B")]),
 ("R1: 4단계 정제",[("콜드스타트 SFT","수천 개|긴 CoT 예시","#10B981"),("추론 RL","GRPO +|언어 일관성 보상","#DC2626"),("거부 샘플링 SFT","추론 60만|+ 일반 20만","#10B981"),("전 영역 RL","규칙 보상 +|도움·무해 RM","#7C3AED")]),
 ("증류",[("R1 생성 데이터","80만 개","#7C3AED"),("SFT만 수행","Qwen2.5·Llama 3|1.5B–70B","#10B981"),("R1-Distill 공개","MIT 라이선스","#2563EB")]),
])
# --- expansion figures ---
import math
s=head(330,"토큰 1개·층 1개당 KV 캐시 원소 수 (DeepSeek-V3 설정, 로그 눈금)","n_h=128, d_h=128, d_c=512, d_h^R=64 — 같은 헤드 구성에서 방식만 바꿔 비교")
bars=[("MHA",32768,"#DC2626","2·n_h·d_h"),("GQA (KV 헤드 8)",2048,"#F59E0B","2·n_g·d_h"),("MLA",576,"#10B981","d_c + d_h^R"),("MQA",256,"#64748B","2·d_h (품질 손실 큼)")]
x0=200; W=470; lo=2; hi=math.log10(60000)
for i,(n,v,c,d) in enumerate(bars):
    y=76+i*56; w=W*(math.log10(v)-lo)/(hi-lo)
    s+=f'<text x="{x0-12}" y="{y+21}" text-anchor="end" font-size="13" font-weight="700" fill="#0F172A">{E(n)}</text>\n<rect x="{x0}" y="{y}" width="{w:.1f}" height="30" rx="6" fill="{c}"/>\n<text x="{x0+w+8:.1f}" y="{y+21}" font-size="13" font-weight="700" fill="#0F172A">{v:,}</text>\n<text x="{x0}" y="{y+44}" font-size="10.5" fill="#475569">{E(d)}</text>\n'
for t in [100,1000,10000]:
    x=x0+W*(math.log10(t)-lo)/(hi-lo); s+=f'<line x1="{x:.1f}" y1="68" x2="{x:.1f}" y2="296" stroke="#E2E8F0"/><text x="{x:.1f}" y="310" text-anchor="middle" font-size="10" fill="#64748B">{t:,}</text>\n'
s+='<text x="380" y="326" text-anchor="middle" font-size="11" fill="#64748B">61층·128K 문맥·BF16: MHA ≈ 524GB, MLA ≈ 9.2GB (요청 1개) — 48.7절 계산</text>\n</svg>\n'
open(C+"48-china-ecosystem/figures/04-kv-cache.svg","w").write(s)
pipeline(C+"48-china-ecosystem/figures/05-v3-stages.svg","DeepSeek-V3 학습 단계 (DeepSeek-AI 2024c)",[
 ("사전학습 — 14.8T 토큰, 시퀀스 4K, H800 2,048개",[("워밍업 → 상수 LR","2K 스텝 → 2.2e-4|10T 토큰까지 유지","#2563EB"),("코사인 감소","4.3T 토큰 동안|2.2e-4 → 2.2e-5","#0891B2"),("마지막 500B","2.2e-5 (333B)|→ 7.3e-6 (167B)","#F59E0B"),("동시 적용","MTP λ 0.3→0.1|편향 γ 0.001→0","#64748B")]),
 ("문맥 확장 — YaRN, 각 1,000 스텝",[("4K → 32K","1단계","#7C3AED"),("32K → 128K","2단계, 배치 480","#7C3AED"),("NIAH 확인","128K까지 통과","#10B981")]),
 ("사후학습 — 약 5천 GPU 시간",[("SFT 1.5M 건","추론 데이터는|R1 계열에서 생성","#10B981"),("규칙 기반 RM","수학 답·코드 테스트","#F59E0B"),("모델 기반 RM","자유 형식 답","#F59E0B"),("GRPO","가치 모델 없음","#DC2626")]),
],note="수치 출처: arXiv:2412.19437 4.2·4.3·5장")
pipeline(C+"48-china-ecosystem/figures/06-qwen3-stages.svg","Qwen3 학습 단계 (Yang et al. 2025)",[
 ("사전학습 — 약 36T 토큰, 119개 언어",[("S1 일반","30T+ 토큰|길이 4,096","#2563EB"),("S2 추론","STEM·코드·합성|약 5T, LR 빠르게 감소","#F59E0B"),("S3 장문맥","수천억 토큰, 32K|RoPE 기저 1e4→1e6","#7C3AED")]),
 ("플래그십 사후학습 4단계",[("① 긴 CoT 콜드스타트","검증된 문제·풀이","#10B981"),("② 추론 RL","GRPO|질의-검증기 3,995쌍","#DC2626"),("③ 사고 모드 융합","/think · /no_think|혼합 SFT","#0891B2"),("④ 일반 RL","20+ 과제|형식·선호·에이전트","#F59E0B")]),
 ("경량 모델",[("강→약 증류","플래그십 교사의|오프·온 정책 로짓","#7C3AED"),("결과","0.6B~30B-A3B|RL보다 적은 GPU 시간","#10B981")]),
],note="수치 출처: arXiv:2505.09388 3·4장")
pipeline(C+"48-china-ecosystem/figures/07-other-recipes.svg","Kimi K2 · GLM-4.5 · MiniMax-M1 학습 레시피 비교",[
 ("Kimi K2 (1T/32B, 384 전문가 중 8개)",[("MuonClip 사전학습","15.5T, WSD 스케줄|손실 스파이크 0","#2563EB"),("어닐링·장문맥","400B@4K + 60B@32K|YaRN으로 128K","#0891B2"),("에이전트 SFT","2만+ 합성 도구|궤적 합성","#10B981"),("RL","검증 보상 +|자기 비평 루브릭","#DC2626")]),
 ("GLM-4.5 (355B/32B)",[("사전학습","일반 15T → 코드·추론 7T|길이 4K","#2563EB"),("미드트레이닝","저장소 코드 500B·추론 500B|장문맥·에이전트 100B","#F59E0B"),("전문가 학습","추론·에이전트·일반|각각 SFT+RL","#7C3AED"),("통합 자기 증류","하이브리드|사고/즉답","#10B981")]),
 ("MiniMax-M1 (456B/45.9B)",[("Text-01 기반","번개 어텐션 7 :|소프트맥스 1","#64748B"),("계속 사전학습","7.5T 토큰|추론 중심","#2563EB"),("긴 CoT SFT","콜드스타트","#10B981"),("CISPO RL","H800 512개·3주|약 53.47만 달러","#DC2626")]),
],note="출처: arXiv:2507.20534, 2508.06471, 2506.13585")
pipeline(C+"48-china-ecosystem/figures/08-dsa.svg","DeepSeek 희소 어텐션(DSA)의 적응 학습 (V3.2, 2025.12)",[
 ("구조 — MLA 위에 얹은 2단계 선택",[("번개 인덱서","적은 헤드·FP8|ReLU 점수 I(t,s)","#F59E0B"),("Top-k 선택","쿼리마다|KV 2,048개","#7C3AED"),("주 어텐션","선택된 KV에만|MLA 어텐션","#2563EB")]),
 ("계속 사전학습 — V3.1-Terminus(128K)에서 출발",[("밀집 워밍업","인덱서만 학습, KL로|주 어텐션 분포 모방","#0891B2"),("규모","1,000 스텝|2.1B 토큰, LR 1e-3","#64748B"),("희소 학습","전체 파라미터|15,000 스텝","#DC2626"),("규모","943.7B 토큰|LR 7.3e-6","#64748B")]),
],note="인덱서는 KL 손실로만, 본 모델은 언어 모델 손실로만 갱신(입력 분리). 출처: arXiv:2512.02556")
