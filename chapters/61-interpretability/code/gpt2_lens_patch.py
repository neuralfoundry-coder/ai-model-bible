"""61장 실습: 실제 소형 모델(GPT-2 small, 1.24억 파라미터)에서 세 가지 해석 도구 체험.

1) 로짓 렌즈: 각 층의 잔차 스트림을 마지막 LayerNorm + 언임베딩으로 바로 읽어 본다
2) 유도 헤드 찾기: 무작위 토큰열을 두 번 반복했을 때 '앞 반복의 다음 자리'에 주의하는 헤드
3) 활성 패칭: 'Eiffel Tower' vs 'Colosseum' 프롬프트에서 층별 잔차 스트림 패칭의 회복률
CPU 수십 초. 실행: python gpt2_lens_patch.py  (처음 실행 시 gpt2 가중치 약 500MB 다운로드)
"""
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

torch.manual_seed(0)
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
L = model.config.n_layer

def lens(hidden):                     # 잔차 스트림 → 어휘 로짓
    return model.lm_head(model.transformer.ln_f(hidden))

# 1) 로짓 렌즈
prompt = "The Eiffel Tower is located in the city of"
ids = tok(prompt, return_tensors="pt").input_ids
with torch.no_grad():
    out = model(ids, output_hidden_states=True)
paris = tok(" Paris").input_ids[0]
print(f"[1] 로짓 렌즈: '{prompt}' 다음 토큰")
for l in [0, 2, 4, 6, 8, 10, 12]:
    h = out.hidden_states[l][0, -1]
    logits = lens(h) if l < L else out.logits[0, -1]   # 마지막 hidden_states는 ln_f 적용 전이므로 실제 로짓 사용
    top = logits.topk(3).indices
    rank = (logits > logits[paris]).sum().item() + 1
    print(f"  층 {l:>2}: 상위3 {[tok.decode(t) for t in top]}  ' Paris' 순위 {rank}")

# 2) 유도 헤드: 길이 T 무작위 토큰열을 두 번 반복
T = 50
seq = torch.randint(1000, 20000, (1, T))
rep = torch.cat([seq, seq], dim=1)
with torch.no_grad():
    o = model(rep, labels=rep, output_attentions=True)
    logp = torch.log_softmax(o.logits[0, :-1], -1).gather(1, rep[0, 1:, None]).squeeze()
print(f"\n[2] 반복 토큰열 손실: 첫 반복 {-logp[:T-1].mean():.2f}  두 번째 반복 {-logp[T:].mean():.2f}")
scores = []
for l, att in enumerate(o.attentions):          # [1, H, 2T, 2T]
    for h in range(att.shape[1]):
        # 두 번째 반복의 위치 i 가 (i - T + 1), 즉 '앞 반복에서 같은 토큰의 다음 자리'에 주는 주의
        s = torch.stack([att[0, h, i, i - T + 1] for i in range(T, 2 * T)]).mean().item()
        scores.append((s, l, h))
scores.sort(reverse=True)
print("  유도 점수 상위 5개 헤드:", ", ".join(f"L{l}H{h}={s:.2f}" for s, l, h in scores[:5]))

# 3) 활성 패칭: 층별 잔차 스트림(마지막 위치)을 깨끗한 실행 값으로 교체
clean = tok("The Eiffel Tower is in the city of", return_tensors="pt").input_ids
corr = tok("The Colosseum is in the city of", return_tensors="pt").input_ids
print(f"\n[3] 토큰 수: 깨끗 {clean.shape[1]}, 오염 {corr.shape[1]}")
rome = tok(" Rome").input_ids[0]
def ld(logits): return (logits[0, -1, paris] - logits[0, -1, rome]).item()
# 깨끗한 실행에서 각 블록의 출력(잔차 스트림)을 훅으로 저장한다.
# (hidden_states[-1]은 ln_f가 적용된 값이라 마지막 블록 출력과 다르므로 훅을 쓴다)
saved = {}
hs_ = [model.transformer.h[l].register_forward_hook(
        lambda m, i, o, l=l: saved.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1].clone()))
       for l in range(L)]
with torch.no_grad():
    co = model(clean)
for h_ in hs_: h_.remove()
with torch.no_grad():
    d_clean = ld(co.logits); d_corr = ld(model(corr).logits)
print(f"  로짓 차(Paris−Rome): 깨끗 {d_clean:+.2f}, 오염 {d_corr:+.2f}")
for l in range(L):
    def hook(mod, inp, outp, l=l):
        hs = outp[0] if isinstance(outp, tuple) else outp
        hs = hs.clone(); hs[0, -1] = saved[l]
        return (hs,) + tuple(outp[1:]) if isinstance(outp, tuple) else hs
    hd = model.transformer.h[l].register_forward_hook(hook)
    with torch.no_grad():
        d = ld(model(corr).logits)
    hd.remove()
    print(f"  층 {l:>2} 출력 패칭: 로짓 차 {d:+.2f}  회복률 {(d - d_corr) / (d_clean - d_corr):.2f}")
