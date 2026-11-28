"""31장 실습: 한 대의 노트북에서 프로세스 2개로 분산 학습 흉내 내기 (gloo/CPU).

실행:  torchrun --nproc_per_node=2 dist_train.py
  (macOS에서 랑데부가 멈추면: GLOO_SOCKET_IFNAME=lo0 torchrun --nnodes=1 --nproc_per_node=2 \
        --master_addr=127.0.0.1 --master_port=29511 dist_train.py)
 1) 집합 통신: all_reduce / all_gather / reduce_scatter
 2) DDP  : 데이터 병렬. 기울기 all-reduce 후 두 랭크의 가중치가 같은지 확인
 3) FSDP : 파라미터를 랭크별로 샤딩(FSDP2 fully_shard). 랭크당 보유 원소 수 비교
 4) 텐서 병렬: MLP를 열/행으로 나눠 계산하고 단일 계산과 결과가 같은지 확인
"""
import os, time, torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()
torch.manual_seed(0)
def log(*a):
    for r in range(world):
        if r == rank: print(f"[rank{rank}]", *a, flush=True)
        dist.barrier()
def head(s):
    if rank == 0: print(f"\n=== {s} ===", flush=True)
    dist.barrier()

# ---------- 1) 집합 통신 ----------
head("1. 집합 통신")
x = torch.tensor([float(rank + 1)] * 4)
y = x.clone(); dist.all_reduce(y, op=dist.ReduceOp.SUM)
g = [torch.zeros(4) for _ in range(world)]; dist.all_gather(g, x)
rs = torch.zeros(2); dist.reduce_scatter_tensor(rs, torch.arange(2. * world) * (rank + 1)) if hasattr(dist, "reduce_scatter_tensor") else None
log(f"내 값 {x.tolist()} | all_reduce {y.tolist()} | all_gather {[t[0].item() for t in g]} | reduce_scatter {rs.tolist()}")

def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1))
def data(step):                                   # 랭크마다 다른 미니배치 (데이터 병렬)
    g = torch.Generator().manual_seed(1000 * step + rank)
    X = torch.randn(64, 32, generator=g); return X, X[:, :4].sum(1, keepdim=True).sin()

# ---------- 2) DDP ----------
head("2. DDP (데이터 병렬)")
model = DDP(make_model()); opt = torch.optim.AdamW(model.parameters(), 1e-3)
t0 = time.time()
for step in range(200):
    X, Y = data(step); loss = nn.functional.mse_loss(model(X), Y)
    opt.zero_grad(); loss.backward(); opt.step()      # backward 안에서 기울기 all-reduce(버킷 단위)
    if step % 50 == 0 or step == 199: log(f"step {step:3d} 지역 손실 {loss.item():.4f}")
w = model.module[0].weight.detach().clone(); w0 = w.clone(); dist.broadcast(w0, 0)
log(f"DDP {time.time()-t0:.1f}s, 랭크0과 가중치 최대 차이 = {(w - w0).abs().max().item():.2e}")

# ---------- 3) FSDP ----------
head("3. FSDP (완전 샤딩 데이터 병렬)")
try:
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.device_mesh import init_device_mesh
    mesh = init_device_mesh("cpu", (world,))
    m = make_model(); full = sum(p.numel() for p in m.parameters())
    for layer in m:
        if isinstance(layer, nn.Linear): fully_shard(layer, mesh=mesh)
    fully_shard(m, mesh=mesh)
    local = sum(p.to_local().numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for step in range(200):
        X, Y = data(step); loss = nn.functional.mse_loss(m(X), Y)
        opt.zero_grad(); loss.backward(); opt.step()   # forward: all-gather / backward: reduce-scatter
    log(f"전체 파라미터 {full:,}개 중 이 랭크가 보유 {local:,}개 ({local/full:.0%}), 최종 지역 손실 {loss.item():.4f}")
except Exception as e:
    log("FSDP 생략:", type(e).__name__, e)

# ---------- 4) 텐서 병렬 (Megatron 방식 MLP) ----------
head("4. 텐서 병렬")
torch.manual_seed(42)
d, h = 8, 32
W1, W2 = torch.randn(d, h), torch.randn(h, d)      # 모든 랭크가 같은 전체 행렬을 만든 뒤 자기 몫만 취함
X = torch.randn(4, d)
ref = torch.relu(X @ W1) @ W2                       # 단일 장치 기준값
cols = h // world
W1_local = W1[:, rank*cols:(rank+1)*cols]            # 열 분할: 각자 은닉의 절반을 계산
W2_local = W2[rank*cols:(rank+1)*cols, :]            # 행 분할: 부분합을 만든다
partial = torch.relu(X @ W1_local) @ W2_local
out = partial.clone(); dist.all_reduce(out)          # 부분합을 더해 완성 (순전파당 all-reduce 1회)
log(f"W1 조각 {tuple(W1_local.shape)}, W2 조각 {tuple(W2_local.shape)} → 단일 계산과 최대 오차 {(out-ref).abs().max().item():.2e}")
dist.destroy_process_group()
