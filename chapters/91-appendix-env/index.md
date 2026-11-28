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

## A.9 컨테이너로 환경 고정하기 🟡

가상환경은 Python 패키지만 고정합니다. CUDA 툴킷, 시스템 라이브러리, 운영체제 버전까지 함께 고정하고 싶다면 **컨테이너(container)**를 씁니다. 비유하자면 가상환경이 '서랍 하나'라면 컨테이너는 '책상과 의자와 조명까지 포함한 작은 방 하나'를 통째로 포장해 옮기는 것입니다.

```dockerfile
# Dockerfile 예시: NVIDIA가 배포하는 PyTorch 이미지 위에 책의 의존성만 추가
FROM nvcr.io/nvidia/pytorch:<연-월>-py3      # 태그는 NGC 카탈로그에서 확인
WORKDIR /work
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "chapters/37-lora-qlora/code/lora_demo.py"]
```

```bash
docker build -t aibook .
docker run --rm --gpus all -v $PWD:/work -v $HOME/.cache/huggingface:/root/.cache/huggingface aibook
```

- `--gpus all`은 NVIDIA Container Toolkit이 설치된 Linux 호스트에서 GPU를 컨테이너에 넘겨줍니다. macOS의 Docker는 리눅스 가상 머신 위에서 돌기 때문에 Apple GPU(MPS)를 쓸 수 없습니다. 맥에서는 컨테이너 없이 uv 환경을 권합니다.
- 모델 캐시(`~/.cache/huggingface`)를 볼륨으로 연결하지 않으면 컨테이너를 실행할 때마다 수 GB를 다시 내려받습니다.
- 빌드 컨텍스트 밖을 가리키는 심볼릭 링크는 `COPY`로 따라가지 않습니다. 필요한 파일은 컨텍스트 안으로 복사해 두세요.
- 큰 데이터·체크포인트를 이미지 안에 넣지 마세요. 이미지는 코드와 환경만, 데이터는 볼륨이나 객체 스토리지로 분리하는 것이 원칙입니다.

## A.10 원격 GPU 서버에서 일하는 법 🟡

클라우드나 연구실 서버의 GPU를 쓸 때는 대개 SSH로 접속합니다. 처음 쓰는 독자가 가장 많이 겪는 사고는 "노트북을 덮었더니 학습이 죽었다"입니다.

![그림 A-3. 원격 GPU 서버 작업 흐름. 학습은 tmux 세션 안에서 돌리고, 텐서보드·주피터는 SSH 포트 포워딩으로 내 브라우저에서 본다. 결과물은 객체 스토리지에 남긴다.](figures/03-remote-workflow.svg)

```bash
ssh -L 6006:localhost:6006 user@gpu-server   # 서버의 6006 포트를 내 컴퓨터로 연결
tmux new -s train                            # 끊겨도 살아남는 터미널 세션
python train.py 2>&1 | tee logs/run1.txt     # 출력은 화면과 파일에 동시에
# Ctrl-b d 로 세션에서 빠져나옴(학습은 계속) / 다시 붙기: tmux attach -t train
tensorboard --logdir runs --port 6006        # 내 브라우저에서 http://localhost:6006
nvidia-smi -l 5                              # 5초마다 GPU 사용률·메모리 확인
```

- **세션 유지**: `tmux`(또는 `screen`) 안에서 실행하면 SSH가 끊겨도 프로세스가 계속됩니다. `nohup python train.py &`도 되지만 다시 붙어서 상황을 보기 어렵습니다.
- **포트 포워딩**: 주피터나 텐서보드를 서버의 공용 포트로 열어 두면 누구나 접속할 수 있습니다. 반드시 SSH 터널(`-L`)로만 접근하세요.
- **편집기 연결**: VS Code의 Remote-SSH 같은 확장을 쓰면 로컬 편집기로 서버 파일을 직접 편집하고 터미널을 열 수 있습니다.
- **GPU 사용률 읽기**: `nvidia-smi`의 GPU-Util이 낮게(예: 30% 미만) 오래 머문다면 데이터 로딩이 병목일 가능성이 큽니다. `DataLoader(num_workers=…)`를 늘리거나 데이터를 미리 토큰화해 두세요.

## A.11 실험 기록 관리 🟢

몇 번 실험을 돌리다 보면 "어제 잘 나온 그 설정이 뭐였지?"라는 질문에 답하지 못하게 됩니다. 최소한 다음 네 가지는 실험마다 자동으로 남기세요.

1. **설정**: 학습률·배치·시드 등 모든 하이퍼파라미터(설정 파일을 통째로 저장).
2. **코드 버전**: git 커밋 해시. 커밋하지 않은 변경이 있었다면 그 사실도 기록.
3. **환경**: A.8의 점검 스크립트 출력(파이썬·라이브러리 버전, 장치).
4. **결과**: 손실 곡선과 최종 지표, 그리고 체크포인트 위치.

텐서보드(TensorBoard)는 로컬에서 설치 없이 쓰기 좋고, Weights & Biases·MLflow 같은 실험 추적 도구는 여러 실험의 비교와 팀 공유에 편리합니다. 어떤 도구든 핵심은 '사람의 기억 대신 기록'입니다. 이 책의 실습 출력을 본문에 실을 때도 같은 원칙으로 실제 실행 로그만 옮겼습니다.

## A.12 풀이 예제: 메모리·시간·체크포인트 어림 🟡

### 풀이 예제 1: 7B 모델, 무엇이 내 GPU에 들어가는가

파라미터 $N = 7\times10^9$인 모델을 생각합니다(1GB = $10^9$바이트로 어림).

| 용도 | 파라미터당 바이트 | 계산 | 메모리 |
|---|---|---|---|
| BF16 추론(가중치만) | 2 | $7\times10^9 \times 2$ | 14 GB |
| 4비트 양자화 추론 | 0.5 | $7\times10^9 \times 0.5$ | 3.5 GB |
| AdamW 전체 미세조정(혼합 정밀도) | 약 16 | $7\times10^9 \times 16$ | 112 GB + 활성값 |
| LoRA(본체 BF16 고정, 어댑터 0.5%) | 2 + 어댑터 16×0.005 | $14 + 7\times10^9\times0.005\times16/10^9$ | 약 14.6 GB + 활성값 |
| QLoRA(본체 4비트) | 0.5 + 어댑터 | $3.5 + 0.56$ | 약 4.1 GB + 활성값 |

16바이트의 내역은 BF16 가중치 2 + BF16 그래디언트 2 + FP32 주 가중치 4 + Adam 1차·2차 모멘트 4+4입니다(그림 A-2). 결론: 24GB 소비자용 GPU에서 7B 모델의 전체 미세조정은 불가능하지만, LoRA는 빠듯하게, QLoRA는 여유 있게 들어갑니다. 활성값은 배치·시퀀스 길이에 비례하므로 그래디언트 체크포인팅으로 줄입니다.

### 풀이 예제 2: 학습에 며칠이 걸릴까

트랜스포머 학습 계산량은 대략 $C \approx 6ND$ FLOP입니다($D$: 학습 토큰 수, 30장). 파라미터 1.24억 개(GPT-2 small 규모) 모델을 100억 토큰으로 학습하면

$$C = 6 \times 1.24\times10^8 \times 10^{10} = 7.44\times10^{18}\ \text{FLOP}$$

입니다. BF16 이론 성능 312 TFLOP/s(A100의 공개 사양)인 GPU 하나를 활용률(MFU) 40%로 쓴다면 실효 성능은 $1.248\times10^{14}$ FLOP/s이고,

$$t = \frac{7.44\times10^{18}}{1.248\times10^{14}} \approx 59{,}600\ \text{초} \approx 16.6\ \text{시간}$$

입니다. 같은 계산을 GPU 8개로 나누면(통신 손실 무시) 약 2시간입니다. 클라우드 비용은 '시간 × GPU 수 × 시간당 단가'로 바로 어림됩니다. 활용률 가정이 결과를 두세 배 바꾸므로, 실제 계획 전에는 짧게 돌려 초당 토큰 수를 측정하는 것이 가장 정확합니다.

### 풀이 예제 3: 체크포인트는 얼마나 자주

체크포인트 저장에 $\delta$분이 걸리고, 평균 $M$분마다 장애(스팟 회수 등)가 난다면, 낭비를 최소로 하는 저장 간격은 영의 근사식 $\tau \approx \sqrt{2\delta M}$로 어림합니다[Young 1974]. 저장 2분, 평균 장애 간격 12시간(720분)이면 $\tau \approx \sqrt{2\times2\times720} = \sqrt{2880} \approx 54$분입니다. 너무 자주 저장하면 저장 시간이, 너무 드물게 저장하면 장애 때 다시 하는 계산이 낭비됩니다. 이것이 확인 문제 4의 정량적 답입니다.

## A.13 자주 묻는 질문 🟢

- *Q. 이 책의 실습을 다 돌리려면 GPU가 꼭 필요한가요?* — 아닙니다. 대부분의 실습은 노트북 CPU나 Apple 실리콘에서 수 분 안에 끝나도록 작게 설계했습니다. GPU가 필요한 설정은 코드 주석에 따로 적었습니다.
- *Q. conda와 uv 중 무엇을 써야 하나요?* — 순수 Python 패키지 위주라면 uv가 빠르고 간단합니다. CUDA 툴킷이나 C/C++ 과학 라이브러리를 패키지 관리자로 함께 깔아야 한다면 conda가 편할 수 있습니다. 한 프로젝트 안에서 둘을 섞지만 마세요.
- *Q. 윈도우에서는요?* — WSL2(윈도우용 리눅스 하위 시스템)에 Ubuntu를 설치하고 그 안에서 리눅스 안내를 따르는 것이 가장 문제가 적습니다. NVIDIA 드라이버는 윈도우 쪽에만 설치합니다.
- *Q. 모델 파일이 디스크를 다 차지합니다.* — `HF_HOME`을 큰 디스크로 옮기고, `huggingface-cli scan-cache`로 캐시를 확인해 필요 없는 모델을 지우세요. 학습 체크포인트는 마지막 몇 개만 남기도록 설정합니다(`save_total_limit`).

## 정리

- 처음에는 노트북 CPU와 가상환경(venv 또는 uv)으로 시작하고, 필요할 때 Colab → 로컬 GPU → 클라우드 순으로 옮긴다.
- 메모리 어림: 추론 FP16은 파라미터당 2바이트, Adam 전체 학습은 파라미터당 약 16바이트에 활성값이 더해진다.
- Apple 실리콘은 MPS로 PyTorch를 쓸 수 있지만 CUDA 전용 라이브러리는 빠진다.
- 재현성을 위해 시드·패키지 버전·하드웨어 정보를 기록하고, 모델 파일은 safetensors를 우선한다.
- 컨테이너는 CUDA·시스템 라이브러리까지 고정하고, 원격 서버에서는 tmux와 SSH 포트 포워딩이 기본이다.
- 학습 시간은 $6ND$ ÷ (이론 성능 × 활용률)로, 체크포인트 간격은 $\sqrt{2\delta M}$로 어림한다.

## 확인 문제

1. (🟢) 가상환경을 쓰는 이유를 서랍장 비유로 설명해 보라.
2. (🟡) 3B 모델을 BF16으로 추론할 때 가중치만으로 필요한 메모리는? AdamW로 전체 미세조정하면?
3. (🟡) T4 GPU에서 `bf16=True` 대신 `fp16=True` 를 쓰는 이유는?
4. (🔴) 스팟 인스턴스에서 72시간 학습을 계획할 때 체크포인트 주기를 정하는 기준을 세워 보라.
5. (🟢) 원격 서버에서 학습을 돌리고 노트북을 덮어도 학습이 계속되게 하려면 무엇을 써야 하는가?
6. (🟡) 파라미터 3.5억 개 모델을 70억 토큰으로 학습할 때 필요한 계산량과, 실효 100 TFLOP/s GPU 한 개로 걸리는 시간을 어림하라.

### 풀이

1. 서랍장 하나에 모든 프로젝트의 물건을 섞어 넣으면, 한 프로젝트를 위해 물건(패키지 버전)을 바꿀 때 다른 프로젝트가 망가진다. 가상환경은 프로젝트마다 서랍을 따로 주어 서로 간섭하지 않게 한다.
2. 가중치: $3\times10^9 \times 2$바이트 = 6GB. AdamW 전체 미세조정: 파라미터당 약 16바이트로 48GB에 활성값이 더해진다.
3. T4(튜링 세대)는 BF16을 하드웨어로 지원하지 않는다. FP16을 쓰고, 오버플로를 막기 위해 손실 스케일링(자동 혼합 정밀도의 GradScaler)을 함께 쓴다.
4. 풀이 예제 3의 $\tau \approx \sqrt{2\delta M}$로 기준 간격을 잡고, 스팟 회수 예고(보통 수십 초~2분 전 통지)를 받으면 즉시 저장하는 핸들러를 추가한다. 체크포인트는 객체 스토리지에 쓰고, 옵티마이저 상태·데이터 로더 위치·난수 상태까지 저장해야 정확히 이어서 학습할 수 있다.
5. `tmux`(또는 `screen`) 세션 안에서 실행하거나 `nohup`으로 실행한다. 출력은 `tee`로 파일에 남긴다.
6. $C = 6\times3.5\times10^8\times7\times10^9 = 1.47\times10^{19}$ FLOP. $t = 1.47\times10^{19}/10^{14} = 1.47\times10^5$초 $\approx 40.8$시간, 약 1.7일.

## 참고 자료

- PyTorch 설치 안내: https://pytorch.org/get-started/locally/
- PyTorch MPS 백엔드: https://pytorch.org/docs/stable/notes/mps.html
- uv 문서: https://docs.astral.sh/uv/
- Hugging Face Hub 문서: https://huggingface.co/docs/hub
- safetensors: https://huggingface.co/docs/safetensors
- [Rajbhandari 2020] Rajbhandari et al. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.* SC20. (메모리 어림 계산의 근거)
- [Young 1974] Young. *A first order approximation to the optimum checkpoint interval.* Communications of the ACM 17(9).
- Docker 문서: https://docs.docker.com/ · NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/
