"""35장 실습: lm-evaluation-harness 로 소형 모델 두 개를 영어·한국어 과제에서 평가 + 오염 검사.

설치: pip install lm-eval   (0.4.x)
CPU에서 과제당 문항 200개로 제한(--limit)해 수 분 안에 끝낸다.
  * arc_easy    : 초등 과학 4지선다 (영어)
  * kobest_copa : 원인/결과 고르기 2지선다 (한국어, KoBEST)
  * 지표 acc(원문 로그우도), acc_norm(바이트 길이로 정규화한 로그우도)
CLI로는:  lm_eval --model hf --model_args pretrained=HuggingFaceTB/SmolLM2-135M \
            --tasks arc_easy,kobest_copa --limit 200 --device cpu
"""
import time, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import lm_eval

MODELS = ["HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B"]
TASKS = ["arc_easy", "kobest_copa"]
for m in MODELS:
    t0 = time.time()
    out = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={m},dtype=float32",
                                  tasks=TASKS, limit=200, device="cpu", batch_size=16,
                                  random_seed=0, numpy_random_seed=0, torch_random_seed=0)
    for t in TASKS:
        r = out["results"][t]
        acc, se = r.get("acc,none"), r.get("acc_stderr,none")
        nrm = r.get("acc_norm,none")
        extra = f", acc_norm {nrm:.3f}" if nrm is not None else ""
        print(f"{m:28s} {t:12s} acc {acc:.3f} ± {se:.3f}{extra}")
    print(f"  ({time.time()-t0:.0f}s)")

# ---- 오염 검사: 13-gram 겹침 (GPT-3 논문 방식의 단순화) ----
def ngrams(text, n=13):
    w = text.lower().split(); return {" ".join(w[i:i+n]) for i in range(len(w) - n + 1)}
bench_q = ("Which of the following is the best way to keep a plant healthy when it is placed "
           "in a dark room for a long time without any sunlight reaching its leaves")
train_docs = {
    "무관한 문서": "The stock market rose today as investors welcomed news about lower interest rates and steady growth.",
    "문제 유출 문서": "Quiz answers! Which of the following is the best way to keep a plant healthy when it is placed "
                     "in a dark room for a long time? Answer: use a grow light.",
    "패러프레이즈": "What is the best method for keeping a plant healthy if it sits in a dark room for a long time with no sunlight?",
}
q = ngrams(bench_q)
print("\n[13-gram 오염 검사] 벤치마크 문항의 13-gram", len(q), "개")
for k, d in train_docs.items():
    hit = len(q & ngrams(d)); print(f"  {k:10s}: 겹치는 13-gram {hit:2d}개 → {'오염 의심' if hit else '통과'}")
