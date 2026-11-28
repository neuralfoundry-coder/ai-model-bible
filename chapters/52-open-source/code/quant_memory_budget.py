"""52장 실습 2: 가중치를 내려받지 않고 safetensors 헤더만 원격으로 읽어
파라미터 수를 세고, 양자화 형식별 메모리 예산을 계산한다.
bpw(가중치당 비트)는 llama.cpp 양자화 형식의 근사값(블록 스케일 포함).
실행: python -I -u quant_memory_budget.py
"""
from huggingface_hub import get_safetensors_metadata

REPOS = ["HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen3-0.6B",
         "LGAI-EXAONE/EXAONE-4.0-1.2B", "kakaocorp/kanana-1.5-2.1b-instruct-2505",
         "Qwen/Qwen3-8B"]
BPW = {"BF16": 16.0, "Q8_0": 8.5, "Q6_K": 6.56, "Q4_K_M": 4.85, "Q4_0": 4.5}

print(f"{'모델':<42}{'파라미터':>14}" + "".join(f"{k:>9}" for k in BPW))
for repo in REPOS:
    try:
        meta = get_safetensors_metadata(repo)
        n = sum(meta.parameter_count.values())
        dtypes = ",".join(sorted(meta.parameter_count))
        row = "".join(f"{n*b/8/2**30:>8.2f}G" for b in BPW.values())
        print(f"{repo:<42}{n:>14,}{row}   [{dtypes}, 파일 {len(meta.files_metadata)}개]")
    except Exception as e:
        print(f"{repo:<42} 조회 실패: {type(e).__name__}")

# KV 캐시 예산: Qwen3-8B 공개 config 기준(36층, KV 헤드 8, 헤드 차원 128)
L, kv, hd = 36, 8, 128
per_tok = 2 * L * kv * hd * 2  # BF16
print(f"\nQwen3-8B KV 캐시: 토큰당 {per_tok/1024:.0f} KiB")
for ctx in (4096, 32768):
    print(f"  문맥 {ctx:>6,} 토큰 1개 시퀀스 = {per_tok*ctx/2**30:.2f} GiB")
