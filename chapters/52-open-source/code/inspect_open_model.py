"""52장 실습: 오픈웨이트 모델을 '받기 전에' 점검하고, 안전한 형식으로 불러오기.
1) Hub 메타데이터로 라이선스·파일 형식·게이트 여부 확인
2) 모델 카드(README) 구조 확인
3) safetensors 헤더만 읽어 텐서 목록·dtype·파라미터 수 검사 (가중치 전체를 메모리에 올리지 않음)
4) 소형 모델(SmolLM2-135M-Instruct, 약 270MB)로 생성
실행: python -I -u inspect_open_model.py
"""
import json, struct, time
from huggingface_hub import HfApi, ModelCard, hf_hub_download

api = HfApi()
REPOS = ["HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen3-0.6B",
         "allenai/OLMo-2-0425-1B", "meta-llama/Llama-3.2-1B"]

print("=== 1) Hub 메타데이터 점검 ===")
for repo in REPOS:
    try:
        info = api.model_info(repo, files_metadata=False)
        files = [s.rfilename for s in (info.siblings or [])]
        lic = (info.card_data or {}).get("license") if info.card_data else None
        st = sum(f.endswith(".safetensors") for f in files)
        pk = sum(f.endswith((".bin", ".pt", ".pkl", ".pth")) for f in files)
        print(f"- {repo}\n    license={lic}  gated={info.gated}  safetensors={st}  pickle계열={pk}")
    except Exception as e:
        print(f"- {repo}: 조회 실패 {type(e).__name__}")

repo = REPOS[0]
print(f"\n=== 2) 모델 카드 구조: {repo} ===")
card = ModelCard.load(repo)
print("메타데이터 키:", sorted(card.data.to_dict().keys()))
heads = [l.strip() for l in card.text.splitlines() if l.startswith("#")]
print("본문 제목들:", heads[:10])

print("\n=== 3) safetensors 헤더 검사 (가중치 미적재) ===")
path = hf_hub_download(repo, "model.safetensors")
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]          # 첫 8바이트 = 헤더 길이(리틀엔디언 u64)
    header = json.loads(f.read(n))                 # JSON 헤더: 이름→{dtype, shape, offsets}
meta = header.pop("__metadata__", {})
total = 0; dtypes = {}
for name, t in header.items():
    k = 1
    for d in t["shape"]: k *= d
    total += k; dtypes[t["dtype"]] = dtypes.get(t["dtype"], 0) + 1
print(f"텐서 {len(header)}개, 총 파라미터 {total:,}, dtype 분포 {dtypes}, 메타데이터 {meta}")
for name in list(header)[:3]:
    print("  예:", name, header[name]["dtype"], header[name]["shape"])

print("\n=== 4) 소형 모델 생성 ===")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32, use_safetensors=True).to(dev)
msgs = [{"role": "user", "content": "In one sentence, what is a model card?"}]
inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
t0 = time.time()
with torch.no_grad():
    out = model.generate(**inp, max_new_tokens=60, do_sample=False)
print(f"[{dev}, {time.time()-t0:.1f}s]", tok.decode(out[0, inp['input_ids'].shape[1]:], skip_special_tokens=True).strip())
