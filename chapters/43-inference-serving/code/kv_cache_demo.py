"""43장 보조 실습: KV 캐시가 있을 때와 없을 때의 생성 속도, 그리고 KV 캐시 메모리 계산.
실행: python kv_cache_demo.py
"""
import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
c = m.config
kv_per_tok = 2 * c.num_hidden_layers * c.num_key_value_heads * (c.hidden_size // c.num_attention_heads) * 2  # K,V × FP16
print(f"층 {c.num_hidden_layers}, 쿼리 헤드 {c.num_attention_heads}, KV 헤드 {c.num_key_value_heads}, 헤드 차원 {c.hidden_size // c.num_attention_heads}")
print(f"토큰당 KV 캐시(FP16) = 2 × 층 × KV헤드 × 헤드차원 × 2바이트 = {kv_per_tok:,} 바이트 ≈ {kv_per_tok/1024:.1f} KB")
print(f"  → 컨텍스트 8,192 토큰 × 동시 요청 32개 = {kv_per_tok*8192*32/2**30:.2f} GiB (가중치 FP16 {sum(p.numel() for p in m.parameters())*2/2**30:.2f} GiB)")

enc = tok.apply_chat_template([{"role": "user", "content": "Write a short story about a robot learning to paint."}],
                              add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
for n in (64, 256):
    for use_cache in (True, False):
        m.generate(**enc, max_new_tokens=4, do_sample=False, use_cache=use_cache)
        if dev == "mps": torch.mps.synchronize()
        t = time.time()
        out = m.generate(**enc, max_new_tokens=n, min_new_tokens=n, do_sample=False, use_cache=use_cache)
        if dev == "mps": torch.mps.synchronize()
        dt = time.time() - t
        print(f"  새 토큰 {n:3d}개, KV 캐시 {'켬' if use_cache else '끔'}: {dt:6.2f}s ({n/dt:6.1f} tok/s)")
