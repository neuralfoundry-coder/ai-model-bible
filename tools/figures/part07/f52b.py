import sys,os; sys.path.insert(0,os.path.dirname(__file__))
from svg import *
C="chapters/52-open-source/figures/"
# 03 quant memory for Qwen3-8B
vals=[("BF16",15.26,"#64748B"),("Q8_0",8.10,"#2563EB"),("Q6_K",6.26,"#0891B2"),("Q4_K_M",4.62,"#10B981"),("Q4_0",4.29,"#F59E0B")]
s=head(360,"Qwen3-8B 가중치 메모리 — 양자화 형식별","safetensors 헤더로 센 8,190,735,360개 파라미터 × 형식별 근사 bpw (실습 2 결과)")
x0=110;sc=520/16
for i,(n,v,c) in enumerate(vals):
    y=74+i*46
    s+=f'<text x="{x0-10}" y="{y+22}" text-anchor="end" font-size="13" font-weight="700" fill="#334155">{n}</text><rect x="{x0}" y="{y+4}" width="{v*sc:.1f}" height="30" rx="7" fill="{LIGHT[c]}" stroke="{c}" stroke-width="2"/><text x="{x0+v*sc+8:.1f}" y="{y+24}" font-size="12" fill="#0F172A">{v:.2f} GiB</text>\n'
for g,lab in [(8,"8GB 노트북/GPU"),(16,"16GB")]:
    x=x0+g*sc; s+=f'<line x1="{x:.1f}" y1="70" x2="{x:.1f}" y2="306" stroke="#DC2626" stroke-width="1.5" stroke-dasharray="5 4"/><text x="{x:.1f}" y="322" text-anchor="middle" font-size="11" fill="#DC2626">{lab}</text>'
s+='<text x="380" y="346" text-anchor="middle" font-size="11" fill="#64748B">여기에 KV 캐시(32K 문맥이면 약 4.5GiB)와 실행 오버헤드가 더해진다</text></svg>\n'
open(C+"03-quant-memory.svg","w").write(s)
# 04 license decision flow
s=head(470,"오픈 모델 라이선스 점검 흐름","일반적 안내이며 법률 자문이 아님 — 최종 판단은 라이선스 원문과 법무 검토로")
def box(x,y,w,h,t,c,sub=None):
    o=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{LIGHT[c]}" stroke="{c}" stroke-width="2"/><text x="{x+w/2}" y="{y+(h/2-2 if sub else h/2+5)}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F172A">{E(t)}</text>'
    if sub: o+=f'<text x="{x+w/2}" y="{y+h/2+14}" text-anchor="middle" font-size="10.5" fill="#475569">{E(sub)}</text>'
    return o+'\n'
def ar(x1,y1,x2,y2,lab=None):
    o=f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/>'
    if lab: o+=f'<text x="{(x1+x2)/2+6}" y="{(y1+y2)/2-4}" font-size="11" fill="#334155">{E(lab)}</text>'
    return o
s+=box(260,66,240,48,"① 가중치 라이선스 확인","#2563EB","모델 카드 license 필드 + 원문")
s+=box(20,160,200,56,"비상업(CC-BY-NC 등)","#DC2626","상업 서비스 불가 → API·계약")
s+=box(280,160,200,56,"허용형(Apache·MIT)","#10B981","고지·특허 조항 준수")
s+=box(540,160,200,56,"커스텀(Llama·Gemma 등)","#F59E0B","조건 목록 확인")
s+=ar(330,114,140,158)+ar(380,114,380,158)+ar(430,114,620,158)
s+=box(540,256,200,64,"② 조건 점검","#F59E0B","사용자 수·용도(AUP)·명칭 표기")
s+=ar(640,216,640,254)
s+=box(260,256,240,64,"③ 파생·출력 이용","#7C3AED","미세조정본 승계? 출력으로 학습?")
s+=ar(380,216,380,254)+ar(540,288,502,288)
s+=box(260,356,240,56,"④ 코드·데이터 라이선스","#64748B","가중치와 다를 수 있음")
s+=ar(380,320,380,354)
s+=box(540,356,200,56,"⑤ 모델 카드에 기록","#2563EB","base_model·license·제한")
s+=ar(500,384,538,384)
s+='<text x="380" y="450" text-anchor="middle" font-size="11" fill="#64748B">"오픈"이라는 단어보다 원문의 조건 목록이 중요하다</text></svg>\n'
open(C+"04-license-flow.svg","w").write(s)
# 05 local inference stack
pipeline(C+"05-inference-stack.svg","오픈 모델 실행 경로 — 학습 형식에서 서빙까지",[
 ("데이터센터 GPU",[("허브 safetensors","BF16 원본|커밋 해시 고정","#2563EB"),("vLLM·SGLang","PagedAttention|연속 배칭","#10B981"),("OpenAI 호환 API","다중 사용자|높은 처리량","#7C3AED")]),
 ("노트북·데스크톱",[("GGUF 변환","convert 스크립트|+ 양자화","#F59E0B"),("llama.cpp","CPU·Metal·CUDA|단일 파일","#10B981"),("Ollama·LM Studio","Modelfile|로컬 API","#7C3AED")]),
 ("애플 실리콘",[("MLX 변환","4/8비트|통합 메모리","#0891B2"),("mlx-lm","생성·LoRA","#10B981"),("앱 통합","온디바이스","#7C3AED")]),
],sub="같은 가중치라도 실행 환경에 따라 형식과 도구가 달라진다",note="형식을 바꿀 때마다 평가를 다시 돌려 품질 저하를 확인한다")
