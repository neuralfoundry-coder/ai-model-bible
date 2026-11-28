# 부록 A. 실습 환경 구축 {#appA}

> **한 줄 요약**: 이 책의 실습 코드는 노트북 CPU 한 대로도 돌아가게 짰습니다. 이 부록은 무료 Colab부터 로컬 GPU, Apple 실리콘, 클라우드 GPU까지 환경 하나를 골라 몇 분 안에 첫 코드를 돌리는 방법을 정리합니다.
>
> 난이도: 🟢 A.1–A.3 · 🟡 A.4–A.7

## A.1 어떤 환경을 고를까 🟢

요리를 배울 때 처음부터 업소용 주방을 빌릴 필요는 없습니다. 집 부엌(노트북 CPU)에서 시작하고, 손님이 많아지면 공유 주방(Colab), 그다음 전문 주방(클라우드 GPU)으로 옮기면 됩니다. 이 책의 💻 실습도 대부분 **CPU에서 몇 분 안에** 끝나는 크기로 맞췄고, 더 큰 설정은 코드 주석에 따로 적었습니다.

![그림 A-1. 실습 환경 선택 흐름도. 목적과 보유 장비에 따라 네 경로 중 하나를 고른다.](figures/01-env-decision.svg)

| 환경 | 비용 | 장점 | 단점 | 이 책에서 권장하는 용도 |
|---|---|---|---|---|
| 노트북 CPU | 0원 | 설치 즉시, 오프라인 | 느림, 대형 모델 불가 | 1~35장 대부분, 보안 실습 |
| Apple 실리콘(MPS) | 0원(보유 시) | 통합 메모리 16~128GB | CUDA 전용 라이브러리 미지원 | 소형 LLM 미세조정·추론 |
| Google Colab | 무료/유료 | GPU 즉시 사용, 설치 불필요 | 세션 시간 제한, 저장 휘발 | 37장 QLoRA, 54장 확산 |
| 로컬 NVIDIA GPU | 장비 구입비 | 무제한 실험, 데이터 외부 반출 없음 | 드라이버 관리 | 장시간 실험 전반 |
| 클라우드 GPU | 시간당 과금 | A100/H100급, 다중 GPU | 비용 관리 필요 | 31장 분산 학습 |

선택 기준은 세 가지입니다. ① **메모리**: 모델 파라미터 수 × 바이트 수(FP16이면 2바이트)가 가용 메모리에 들어가야 합니다. 1B 모델 추론은 약 2GB, 전체 미세조정은 옵티마이저 상태까지 포함해 대략 16바이트/파라미터, 즉 16GB가 필요합니다. ② **시간**: 실습 하나에 몇 시간이 걸린다면 GPU로 옮길 때입니다. ③ **데이터 민감도**: 개인정보나 사내 데이터라면 로컬 환경이 기본입니다.

## A.2 공통 준비: Python과 저장소 🟢

이 책은 **Python 3.10 이상**(권장 3.11~3.12)과 PyTorch 2.4 이상을 기준으로 합니다.

```bash
git clone https://github.com/neuralfoundry-coder/ai-model-bible
cd ai-model-bible
python3 --version        # 3.10 이상인지 확인
```

저장소 루트의 `requirements.txt` 는 책 전체에 공통으로 필요한 패키지만 담고 있습니다.

```text
torch>=2.4
transformers>=4.45
peft>=0.13
datasets
accelerate
trl          # 37장 SFTTrainer 예시
# bitsandbytes  # GPU에서 --qlora 사용 시
```

장별로 더 필요한 패키지(scikit-learn, PyMC, Opacus, lm-eval 등)는 해당 장 첫머리와 코드 파일 상단 주석에 적어 두었습니다. 이 부록의 `code/check_env.py` 는 지금 환경에서 어떤 장치를 쓸 수 있는지 알려 줍니다.

## A.3 가상환경: venv와 uv 🟢

프로젝트마다 패키지 버전이 다르기 때문에 **가상환경**을 만들어 서로 섞이지 않게 합니다. 서랍장을 프로젝트별로 하나씩 마련한다고 생각하면 됩니다.

### 표준 venv

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

### uv (권장)

uv는 Rust로 작성된 Python 패키지·환경 관리자로 pip보다 훨씬 빠르게 의존성을 풀어 줍니다.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # 또는 brew install uv
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

uv 캐시가 프로젝트와 다른 디스크에 있으면 하드링크가 실패할 수 있습니다. 이럴 때는 `UV_LINK_MODE=copy` 를 설정합니다. 프로젝트 단위로 관리하려면 `uv init` → `uv add torch transformers` → `uv run python code/xxx.py` 흐름을 쓰면 `pyproject.toml` 과 잠금 파일(`uv.lock`)이 생겨 재현성이 좋아집니다.

### conda를 쓰는 경우

CUDA 툴킷이나 시스템 라이브러리까지 함께 관리해야 하면 conda(miniforge)도 좋은 선택입니다. 다만 conda와 pip를 한 환경에서 섞을 때는 conda로 기반 패키지를 먼저 설치하고 pip는 나중에 씁니다.

## A.4 Google Colab 🟢

1. https://colab.research.google.com 에서 새 노트북을 엽니다.
2. 메뉴 **런타임 → 런타임 유형 변경 → 하드웨어 가속기**에서 GPU를 고릅니다. 무료 등급에서는 보통 T4(16GB)가 배정되며, 배정되는 GPU와 사용 시간 한도는 시기와 요금제에 따라 바뀝니다.
3. 첫 셀에서 저장소를 받고 패키지를 설치합니다.

```python
!git clone https://github.com/neuralfoundry-coder/ai-model-bible
%cd ai-model-bible
!pip install -q -r requirements.txt bitsandbytes
!nvidia-smi
```

Colab 사용 요령은 다음과 같습니다.

- **세션은 휘발성입니다.** 런타임이 끊기면 디스크 내용이 사라지므로 체크포인트는 Google Drive(`from google.colab import drive; drive.mount('/content/drive')`)나 Hugging Face Hub에 저장합니다.
- PyTorch는 기본으로 설치돼 있으므로 버전을 바꾸지 않는 편이 안전합니다. `requirements.txt` 의 `torch` 줄을 빼고 설치해도 됩니다.
- T4는 BF16을 하드웨어로 지원하지 않으므로 혼합 정밀도는 FP16(`fp16=True`)을 씁니다(32장 참조).
- 비밀 토큰(HF 토큰 등)은 셀에 직접 쓰지 말고 왼쪽 🔑 **보안 비밀** 메뉴에 등록한 뒤 `google.colab.userdata.get('HF_TOKEN')` 으로 읽습니다.

## A.5 로컬 GPU 🟡

### NVIDIA GPU (Linux/Windows)

1. **드라이버**: `nvidia-smi` 가 동작하는지 확인합니다. 출력 오른쪽 위의 "CUDA Version"은 드라이버가 지원하는 **최대** CUDA 버전입니다.
2. **PyTorch**: CUDA 툴킷을 따로 설치할 필요가 없습니다. PyTorch 휠에 CUDA 런타임이 들어 있으므로 https://pytorch.org 의 설치 선택기에서 나온 명령을 그대로 씁니다. 예:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```
3. **확인**: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
4. **Windows**는 WSL2(Ubuntu)를 권장합니다. bitsandbytes, FlashAttention, DeepSpeed 같은 라이브러리가 Linux를 우선 지원하기 때문입니다.

VRAM별로 할 수 있는 일을 대략 정리하면 다음과 같습니다(배치 크기, 시퀀스 길이에 따라 달라짐).

| VRAM | 추론(FP16) | QLoRA 미세조정 | 전체 미세조정 |
|---|---|---|---|
| 8GB | ~3B | ~7B | ~0.5B |
| 16GB | ~7B | ~13B | ~1B |
| 24GB | ~11B | ~30B | ~1.5B |
| 80GB | ~35B | ~70B | ~7B(메모리 절약 기법 병용) |

### Apple 실리콘 (M1~M4 계열)

PyTorch는 Metal Performance Shaders(MPS) 백엔드로 Apple GPU를 씁니다.

```python
import torch
device = "mps" if torch.backends.mps.is_available() else "cpu"
```

- 통합 메모리라서 CPU와 GPU가 같은 메모리를 나눠 씁니다. 32GB 맥이면 7B 모델 FP16 추론이 가능합니다.
- 지원되지 않는 연산이 있으면 오류가 납니다. `PYTORCH_ENABLE_MPS_FALLBACK=1` 을 설정하면 그 연산만 CPU로 넘깁니다.
- bitsandbytes 4비트 양자화와 CUDA 전용 커널(FlashAttention 등)은 쓸 수 없습니다. 이 책의 QLoRA 실습은 Apple 실리콘에서 자동으로 일반 LoRA로 전환됩니다.
- Apple의 MLX 프레임워크(`pip install mlx mlx-lm`)를 쓰면 맥에서 LLM 추론·LoRA 미세조정을 더 빠르게 할 수 있습니다. 이 책의 코드는 PyTorch 기준이지만, 42장 양자화 추론에서는 MLX와 llama.cpp(GGUF)도 소개합니다.

## A.6 클라우드 GPU 🟡

| 유형 | 예시 | 특징 |
|---|---|---|
| 대형 클라우드 | AWS(EC2 P/G 인스턴스, SageMaker), Google Cloud(Compute Engine, Vertex AI), Azure(ND/NC 시리즈), 국내 NCP·KT Cloud 등 | 기업 보안·네트워크 통합, 쿼터 신청 필요 |
| GPU 전문 클라우드 | Lambda, RunPod, CoreWeave, Vast.ai 등 | 시간당 단가가 낮고 빨리 시작 |
| 노트북형 서비스 | Colab Pro, Kaggle Notebooks, Hugging Face Spaces | 설정 없이 바로 사용 |

GPU 종류와 가격은 자주 바뀌므로 이 책에는 단가를 싣지 않습니다. 클라우드를 쓸 때 지킬 점은 다음과 같습니다.

1. **비용 상한 알림**을 먼저 걸어 둡니다. 꺼 두는 것을 잊은 H100 인스턴스 하나가 주말 동안 수십만 원을 씁니다.
2. 컨테이너 이미지(예: NVIDIA NGC의 PyTorch 이미지)를 쓰면 드라이버·CUDA·NCCL 버전이 맞춰져 있어 편합니다.
3. 데이터와 체크포인트는 인스턴스 로컬 디스크가 아닌 **객체 스토리지(S3/GCS)** 에 둡니다. 스팟(선점형) 인스턴스는 언제든 회수되므로 주기적 체크포인팅이 필수입니다(33장).
4. 다중 GPU 실습(31장)은 `torchrun --nproc_per_node=<GPU 수> train.py` 로 시작합니다.

## A.7 재현성과 문제 해결 🟡

### 재현성 체크리스트

```python
import random, numpy as np, torch
def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
# 완전 결정론이 필요할 때(느려짐):
# torch.use_deterministic_algorithms(True)
```

- `pip freeze > requirements.lock` 또는 `uv.lock` 으로 정확한 버전을 기록합니다.
- GPU 종류, 드라이버 버전, PyTorch 버전을 실험 로그에 함께 남깁니다. 같은 시드라도 하드웨어가 다르면 부동소수점 결과가 조금씩 달라집니다.

### Hugging Face 설정

```bash
huggingface-cli login            # 게이트 모델(Llama 등) 다운로드 시
export HF_HOME=/큰/디스크/hf     # 모델 캐시 위치 변경
```

### 자주 만나는 오류

| 증상 | 원인 | 해결 |
|---|---|---|
| `CUDA out of memory` | 배치·시퀀스가 큼 | 배치 줄이기, 그래디언트 누적, 그래디언트 체크포인팅, QLoRA |
| `torch.cuda.is_available()` 가 False | CPU용 휠 설치, 드라이버 불일치 | pytorch.org 명령으로 재설치 |
| MPS `NotImplementedError` | 미지원 연산 | `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| bitsandbytes import 오류 | CUDA 없는 환경 | GPU 환경에서만 설치·사용 |
| 손실이 `nan` | FP16 오버플로, 너무 큰 학습률 | BF16 사용, 학습률 낮추기, 그래디언트 클리핑 |
| 다운로드가 매우 느림 | 네트워크·미러 | `HF_HUB_ENABLE_HF_TRANSFER=1`, 미리 받아 두기 |

![그림 A-2. 메모리 어림 계산. 학습 시 파라미터 외에 그래디언트·옵티마이저 상태·활성값이 함께 메모리를 차지한다.](figures/02-memory-budget.svg)

### 🛡 안전·보안 박스: 실습 환경 위생

- 출처를 모르는 `.bin`/`.pt`/`.pkl` 파일은 pickle 역직렬화로 임의 코드를 실행할 수 있습니다. 가능하면 **safetensors** 형식을 쓰고, `torch.load(..., weights_only=True)` 를 기본으로 합니다(72장).
- `trust_remote_code=True` 는 모델 저장소의 Python 코드를 그대로 실행합니다. 코드를 읽어 본 저장소에만 씁니다.
- API 키·토큰은 `.env` 파일이나 비밀 관리 도구에 두고 git에 커밋하지 않습니다.
- 공용 노트북(Colab 공유 링크 등)에 출력된 토큰은 즉시 폐기·재발급합니다.

## A.8 환경 점검 스크립트

`code/check_env.py` 는 Python·PyTorch 버전, 사용 가능한 장치(CUDA/MPS/CPU), 주요 패키지 설치 여부를 출력하고 작은 행렬 곱으로 장치가 실제로 동작하는지 확인합니다. 저자 환경(Apple 실리콘 맥)에서 실행한 결과는 아래와 같습니다(분산 모듈의 macOS 경고 한 줄은 생략). 행렬곱 속도는 실행할 때마다 조금씩 달라집니다.

```text
Python      : 3.14.7 (Darwin arm64)
torch       : 2.15.0
transformers: 5.24.1
peft        : 0.22.0
datasets    : 5.2.0
accelerate  : 1.16.0
trl         : 1.19.0
bitsandbytes: (미설치)
장치        : Apple MPS
1024x1024 행렬곱: 0.36 ms  (약 6038.6 GFLOP/s)
BF16 지원   : True
점검 완료
```

## 정리

- 처음에는 노트북 CPU와 가상환경(venv 또는 uv)으로 시작하고, 필요할 때 Colab → 로컬 GPU → 클라우드 순으로 옮긴다.
- 메모리 어림: 추론 FP16은 파라미터당 2바이트, Adam 전체 학습은 파라미터당 약 16바이트에 활성값이 더해진다.
- Apple 실리콘은 MPS로 PyTorch를 쓸 수 있지만 CUDA 전용 라이브러리는 빠진다.
- 재현성을 위해 시드·패키지 버전·하드웨어 정보를 기록하고, 모델 파일은 safetensors를 우선한다.

## 확인 문제

1. (🟢) 가상환경을 쓰는 이유를 서랍장 비유로 설명해 보라.
2. (🟡) 3B 모델을 BF16으로 추론할 때 가중치만으로 필요한 메모리는? AdamW로 전체 미세조정하면?
3. (🟡) T4 GPU에서 `bf16=True` 대신 `fp16=True` 를 쓰는 이유는?
4. (🔴) 스팟 인스턴스에서 72시간 학습을 계획할 때 체크포인트 주기를 정하는 기준을 세워 보라.

## 참고 자료

- PyTorch 설치 안내: https://pytorch.org/get-started/locally/
- PyTorch MPS 백엔드: https://pytorch.org/docs/stable/notes/mps.html
- uv 문서: https://docs.astral.sh/uv/
- Hugging Face Hub 문서: https://huggingface.co/docs/hub
- safetensors: https://huggingface.co/docs/safetensors
- [Rajbhandari 2020] Rajbhandari et al. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.* SC20. (메모리 어림 계산의 근거)
