"""29장 변형 실험: 공개 토크나이저들의 한국어·영어 효율 비교 (토크나이저 파일만 내려받음, 수십 MB 이하).

같은 뜻의 한국어·영어 문단(직접 작성)을 각 토크나이저로 인코딩해
 - 토큰 수, 한국어/영어 토큰 비율, 한국어 생산성(토큰/어절), 바이트당 토큰 수를 비교하고
 - 숫자 '1234567' 이 어떻게 잘리는지 본다.
인터넷이 없거나 접근이 막힌 모델은 건너뛴다.
"""
from transformers import AutoTokenizer
import transformers; transformers.logging.set_verbosity_error()

KO = ("인공지능 모델은 문장을 토큰이라는 작은 조각으로 나누어 처리한다. 같은 내용이라도 언어에 따라 "
      "토큰 수가 크게 달라지며, 토큰이 많을수록 비용이 늘고 한 번에 넣을 수 있는 내용은 줄어든다. "
      "그래서 한국어 사용자에게 토크나이저의 효율은 중요한 문제다.")
EN = ("AI models process sentences by splitting them into small pieces called tokens. Even for the same content, "
      "the number of tokens varies greatly by language, and more tokens mean higher cost and less content "
      "that fits at once. That is why tokenizer efficiency matters to Korean users.")
MODELS = ["gpt2", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen3-0.6B",
          "deepseek-ai/DeepSeek-V3", "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct", "kakaocorp/kanana-nano-2.1b-base"]
words = len(KO.split())
print(f"한국어 {len(KO)}글자·{words}어절·{len(KO.encode())}바이트 | 영어 {len(EN)}글자·{len(EN.split())}단어\n")
print(f"{'토크나이저':38s} {'어휘':>7s} {'한국어':>5s} {'영어':>4s} {'비율':>5s} {'토큰/어절':>8s}  숫자 1234567")
for name in MODELS:
    try:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
    except Exception as ex:
        print(f"{name:38s} 생략 ({type(ex).__name__})"); continue
    k = tok.encode(KO, add_special_tokens=False); e = tok.encode(EN, add_special_tokens=False)
    num = [tok.decode([i]) for i in tok.encode("1234567", add_special_tokens=False)]
    print(f"{name:38s} {len(tok):7d} {len(k):5d} {len(e):4d} {len(k)/len(e):5.2f} {len(k)/words:8.2f}  {num}")
