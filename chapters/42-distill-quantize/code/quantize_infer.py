"""42장 실습: 가중치 양자화를 직접 구현해 SmolLM2-135M-Instruct의 크기·품질 변화를 잰다.
 (1) 라운드-투-니어리스트(RTN) 대칭 양자화: 텐서 단위 vs 그룹(128) 단위, 8/4/3비트
 (2) 품질 지표: 내장 영어 문단의 퍼플렉서티 + 같은 프롬프트의 greedy 생성
 (3) (선택) 투기적 디코딩: --spec 이면 SmolLM2-360M-Instruct(목표) + 135M(초안)으로 속도 비교
bitsandbytes는 CUDA 전용이라 Mac에서는 '가짜 양자화'(양자화→즉시 복원)로 품질만 재고, 크기는 이론값으로 계산한다.
실행: python quantize_infer.py [--spec]
"""
import sys, time, copy, math, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)

TEXT = """The history of computing is a story of steadily shrinking machines and growing ambitions. Early
electronic computers filled entire rooms, consumed enormous amounts of power, and could perform only a few
thousand operations per second. Engineers replaced vacuum tubes with transistors, and later packed millions of
transistors onto a single chip. Each step made computers cheaper, faster, and more reliable. Today a phone in
your pocket is far more powerful than the machines that guided the first missions to the Moon. Yet the basic
idea has not changed: a computer stores numbers in memory and follows simple instructions to transform them.
Language models are a recent chapter in this story. They store billions of numbers, called weights, and use
them to predict the next word in a sentence. Because memory is often the bottleneck when running these models,
researchers have looked for ways to store each weight with fewer bits without losing much accuracy. This idea,
called quantization, has made it possible to run capable models on laptops and even on phones."""

tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok(TEXT, return_tensors="pt").input_ids.to(dev)

@torch.no_grad()
def ppl(model):
    return math.exp(model(ids, labels=ids).loss.item())

@torch.no_grad()
def gen(model, q="What is the capital of France? Answer in one sentence."):
    enc = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(dev)
    out = model.generate(**enc, max_new_tokens=24, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def fake_quant(w, bits, group):
    """대칭 RTN: q = round(w/s), s = max|w| / (2^(b-1)-1). group=None이면 출력 채널(행) 단위."""
    qmax = 2 ** (bits - 1) - 1
    shape = w.shape
    g = w.reshape(-1, group) if group else w.reshape(shape[0], -1)
    s = g.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    q = (g / s).round().clamp(-qmax - 1, qmax)
    return (q * s).reshape(shape)

@torch.no_grad()
def quantize(base, bits, group):
    m = copy.deepcopy(base)
    n = 0
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
            mod.weight.copy_(fake_quant(mod.weight, bits, group)); n += mod.weight.numel()
    return m, n

base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
total = sum(p.numel() for p in base.parameters())
lin = sum(mod.weight.numel() for nme, mod in base.named_modules() if isinstance(mod, torch.nn.Linear) and "lm_head" not in nme)
print(f"전체 파라미터 {total/1e6:.1f}M, 그중 양자화 대상 선형층 {lin/1e6:.1f}M (임베딩은 lm_head와 공유되어 제외)")
print(f"\n{'설정':22s} {'선형층 크기(MB)':>14s} {'PPL':>8s}  생성")
print(f"{'원본 (FP16 크기 기준)':22s} {lin*2/1e6:14.1f} {ppl(base):8.2f}  {gen(base)!r}")
for bits, group in [(8, None), (4, None), (4, 128), (3, None), (3, 128)]:
    m, n = quantize(base, bits, group)
    scale_bytes = (n / group if group else sum(mod.weight.shape[0] for nme, mod in m.named_modules()
                   if isinstance(mod, torch.nn.Linear) and "lm_head" not in nme)) * 2   # FP16 스케일
    size = n * bits / 8 + scale_bytes
    tag = f"INT{bits} " + (f"그룹{group}" if group else "채널별")
    print(f"{tag:22s} {size/1e6:14.1f} {ppl(m):8.2f}  {gen(m)!r}")
    del m

# 이상치 하나가 텐서 단위 양자화를 어떻게 망치는지
w = torch.randn(4096) * 0.02
for out in (None, 1.0):
    x = w.clone()
    if out: x[0] = out
    err_t = (fake_quant(x.view(1, -1), 4, None) - x.view(1, -1)).abs().mean().item()
    err_g = (fake_quant(x.view(1, -1), 4, 128) - x.view(1, -1)).abs().mean().item()
    print(f"\n이상치 {'있음(1.0)' if out else '없음':8s}: 4비트 평균 오차  행 전체 스케일 {err_t:.5f} / 그룹128 {err_g:.5f}", end="")
print()

if "--spec" in sys.argv:
    print("\n=== 투기적 디코딩 (assisted generation) ===")
    tgt = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct", dtype=torch.float32).to(dev).eval()
    enc = tok.apply_chat_template([{"role": "user", "content": "Explain why the sky is blue in a short paragraph."}],
                                  add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
    for name, kw in [("목표 모델 단독 (360M)", {}), ("+ 초안 135M", {"assistant_model": base})]:
        tgt.generate(**enc, max_new_tokens=8, do_sample=False, **kw)  # 워밍업
        t = time.time()
        out = tgt.generate(**enc, max_new_tokens=128, do_sample=False, **kw)
        dt = time.time() - t
        n = out.shape[1] - enc["input_ids"].shape[1]
        print(f"  {name:22s} {n}토큰 {dt:.2f}s ({n/dt:.1f} tok/s)  앞부분: {tok.decode(out[0, enc['input_ids'].shape[1]:][:20])!r}")
