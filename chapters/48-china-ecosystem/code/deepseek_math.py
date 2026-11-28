"""48장 실습: DeepSeek-V3 공개 설정으로 파라미터 수·KV 캐시·GRPO 이점을 직접 계산한다.
설정값 출처: DeepSeek-V3 기술보고서 4.2절, Hugging Face deepseek-ai/DeepSeek-V3 config.json.
표준 라이브러리만 사용. 노름·편향 등 작은 항은 무시한 근사."""
import math, statistics

cfg = dict(layers=61, dense_layers=3, d=7168, vocab=129280, heads=128,
           d_nope=128, d_rope=64, d_v=128, q_rank=1536, kv_rank=512,
           dense_ffn=18432, expert_ffn=2048, routed=256, shared=1, topk=8, mtp=1)

def attn_params(c):
    h = c["heads"]
    wdq = c["d"] * c["q_rank"]                                  # 쿼리 압축
    wuq = c["q_rank"] * h * (c["d_nope"] + c["d_rope"])         # 쿼리 복원(+RoPE 부분)
    wdkv = c["d"] * (c["kv_rank"] + c["d_rope"])                # KV 압축 + 분리 RoPE 키
    wukv = c["kv_rank"] * h * (c["d_nope"] + c["d_v"])          # 키·값 복원
    wo = h * c["d_v"] * c["d"]                                  # 출력 투영
    return wdq + wuq + wdkv + wukv + wo

def ffn(d, inter):  # SwiGLU: gate, up, down
    return 3 * d * inter

c = cfg
A = attn_params(c)
E1 = ffn(c["d"], c["expert_ffn"])
moe_layers = c["layers"] - c["dense_layers"]
emb = 2 * c["vocab"] * c["d"]                                   # 입력 임베딩 + 출력 헤드(묶지 않음)
total = c["layers"] * A + c["dense_layers"] * ffn(c["d"], c["dense_ffn"]) \
        + moe_layers * (c["routed"] + c["shared"]) * E1 + emb
active = c["layers"] * A + c["dense_layers"] * ffn(c["d"], c["dense_ffn"]) \
        + moe_layers * (c["topk"] + c["shared"]) * E1 + emb
print(f"층당 어텐션(MLA) 파라미터: {A/1e6:.1f}M, 전문가 1개: {E1/1e6:.2f}M")
print(f"총 파라미터(주 모델, MTP 제외) ≈ {total/1e9:.1f}B   (보고서 671B)")
print(f"토큰당 활성 파라미터        ≈ {active/1e9:.1f}B   (보고서 37B)")
print(f"같은 토큰을 총 파라미터만큼 밀집으로 계산하면 연산 배수 ≈ {total/active:.1f}배")

# KV 캐시: 128K 문맥, BF16, 요청 1개
T, B = 131072, 2
for name, per in [("MHA", 2 * c["heads"] * 128), ("GQA(KV 8)", 2 * 8 * 128),
                  ("MLA", c["kv_rank"] + c["d_rope"])]:
    print(f"KV 캐시 {name:10s}: 토큰·층당 {per:6d} 원소 → {per*c['layers']*T*B/1e9:7.1f} GB")
q = 2 * 4 * 128 * 94 * T * B
print(f"Qwen3-235B-A22B(GQA KV 4, 94층): {q/1e9:.1f} GB")

# GRPO 그룹 상대 이점 (모집단 표준편차, 분모 0 방지 eps)
def grpo_adv(r, eps=1e-6):
    m, s = statistics.fmean(r), statistics.pstdev(r)
    return [round((x - m) / (s + eps), 3) for x in r]
for r in ([1, 0, 0, 1], [1, 0, 0, 0], [1, 1, 1, 1], [0.9, 0.2, 0.5, 0.0]):
    print("보상", r, "→ 이점", grpo_adv(r))
