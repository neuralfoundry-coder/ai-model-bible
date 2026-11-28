"""35장 실습 확장: 한국어 과제(KoBEST-BoolQ, KMMLU 한국사)를 소형 모델 두 개로 평가하고 우연 수준과 비교.
lm-eval 0.4.x. 과제당 100문항 제한(CPU 수 분)."""
import time, warnings, logging, math
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import lm_eval
TASKS = {"kobest_boolq": 0.5, "kmmlu_korean_history": 0.25}
for m in ["HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B"]:
    t0 = time.time()
    out = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={m},dtype=float32", tasks=list(TASKS),
                                  limit=100, device="cpu", batch_size=8,
                                  random_seed=0, numpy_random_seed=0, torch_random_seed=0)
    for t, chance in TASKS.items():
        r = out["results"][t]; acc, se = r["acc,none"], r["acc_stderr,none"]
        z = (acc - chance) / se if se else float("nan")
        print(f"{m:28s} {t:22s} acc {acc:.3f} ± {se:.3f} (우연 {chance:.2f}, z={z:+.1f})")
    print(f"  ({time.time()-t0:.0f}s)")
