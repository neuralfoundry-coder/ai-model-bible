"""부록 A: 실습 환경 점검 스크립트. 사용법: python check_env.py"""
import importlib, platform, sys, time

print(f"Python      : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
for name in ["torch", "transformers", "peft", "datasets", "accelerate", "trl", "bitsandbytes"]:
    try:
        m = importlib.import_module(name)
        print(f"{name:12s}: {getattr(m, '__version__', '?')}")
    except Exception:
        print(f"{name:12s}: (미설치)")

import torch
if torch.cuda.is_available():
    dev = "cuda"; print("장치        : CUDA -", torch.cuda.get_device_name(0))
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    dev = "mps"; print("장치        : Apple MPS")
else:
    dev = "cpu"; print("장치        : CPU")

x = torch.randn(1024, 1024, device=dev)
y = x @ x  # 워밍업
if dev == "cuda": torch.cuda.synchronize()
if dev == "mps": torch.mps.synchronize()
t = time.perf_counter()
for _ in range(10):
    y = x @ x
if dev == "cuda": torch.cuda.synchronize()
if dev == "mps": torch.mps.synchronize()
dt = (time.perf_counter() - t) / 10
print(f"1024x1024 행렬곱: {dt*1e3:.2f} ms  (약 {2*1024**3/dt/1e9:.1f} GFLOP/s)")
print("BF16 지원   :", dev != "cuda" or torch.cuda.is_bf16_supported())
print("점검 완료")
