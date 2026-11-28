"""50장 실습: 국내외 오픈웨이트 모델 토크나이저의 한국어 효율 비교 + 소형 국산 모델 생성.
토크나이저 파일만 내려받으므로 가볍다(모델당 수 MB). 마지막 생성 예시는 약 1GB.
실행: python -I -u korean_tokenizers.py
"""
import os, time
from transformers import AutoTokenizer

TEXT = ("대한민국의 인공지능 기본법은 2026년 1월에 시행되었다. "
        "고영향 인공지능과 생성형 인공지능에 대한 투명성 의무를 규정하며, "
        "사업자는 이용자에게 인공지능 사용 사실을 미리 알려야 한다. "
        "한편 독자 AI 파운데이션 모델 프로젝트는 국내 기업이 처음부터 학습한 모델을 평가한다.")

MODELS = [
    ("GPT-2 (영어 중심 BPE)", "openai-community/gpt2"),
    ("Llama 계열(TinyLlama, 32K)", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
    ("Qwen2.5 (151K)", "Qwen/Qwen2.5-0.5B-Instruct"),
    ("Gemma 3 (262K)", "unsloth/gemma-3-270m-it"),
    ("EXAONE 4.0 (LG)", "LGAI-EXAONE/EXAONE-4.0-1.2B"),
    ("Kanana 1.5 (카카오)", "kakaocorp/kanana-1.5-2.1b-instruct-2505"),
    ("HyperCLOVA X SEED (네이버)", "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B"),
    ("Mi:dm 2.0 Mini (KT)", "K-intelligence/Midm-2.0-Mini-Instruct"),
]

n_chars = len(TEXT.replace(" ", ""))
print(f"문장 길이: {len(TEXT)}자 (공백 제외 {n_chars}자)\n")
print(f"{'토크나이저':<30}{'어휘 수':>10}{'토큰 수':>8}{'글자/토큰':>10}")
rows = []
for name, repo in MODELS:
    try:
        try:
            tok = AutoTokenizer.from_pretrained(repo)
        except Exception:
            # 일부 저장소는 최신 transformers의 config 검증에 걸린다 → tokenizer.json만 직접 읽기
            from huggingface_hub import hf_hub_download
            from transformers import PreTrainedTokenizerFast
            tok = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(repo, "tokenizer.json"))
        ids = tok(TEXT, add_special_tokens=False)["input_ids"]
        rows.append((name, len(tok), len(ids)))
        print(f"{name:<30}{len(tok):>10,}{len(ids):>8}{n_chars/len(ids):>10.2f}")
    except Exception as e:
        print(f"{name:<30}  불러오기 실패: {type(e).__name__}: {str(e)[:80]}")

if rows:
    base = max(r[2] for r in rows)
    print("\n가장 비효율적인 토크나이저 대비 토큰 수 비율:")
    for name, v, n in rows:
        print(f"  {name:<30}{n/base:6.2f}")

# 소형 국산 모델로 실제 생성 (CPU/MPS 수 초~수십 초)
import torch
from transformers import AutoModelForCausalLM
repo = "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B"
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).to(dev)
msgs = [{"role": "user", "content": "한국어 언어 모델을 만들 때 토크나이저가 중요한 이유를 두 문장으로 설명해 줘."}]
inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
t0 = time.time()
with torch.no_grad():
    out = model.generate(**inp, max_new_tokens=120, do_sample=False)
print(f"\n[{repo} 생성, {dev}, {time.time()-t0:.1f}s]")
print(tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip())
