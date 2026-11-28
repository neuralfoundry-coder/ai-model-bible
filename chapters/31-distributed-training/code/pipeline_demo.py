"""31장 변형 실험: 파이프라인 병렬(GPipe식 마이크로배치)과 all-reduce 실측 (gloo/CPU, 수십 초).

실행: GLOO_SOCKET_IFNAME=lo0 torchrun --nnodes=1 --nproc_per_node=2 \
        --master_addr=127.0.0.1 --master_port=29512 pipeline_demo.py
 1) 4층 MLP를 두 단계로 나눠 rank0(층 1~2) → rank1(층 3~4)에 배치.
    마이크로배치 m개를 send/recv 로 흘리고, 역전파 때 활성화 기울기를 거꾸로 보낸다.
    기울기를 단일 프로세스 계산과 비교해 수학적으로 같은지 확인.
 2) 단계별 바쁜 시간/전체 시간으로 버블 비율을 재고 이론치 (p-1)/(m+p-1) 과 비교.
    (단계마다 일부러 같은 계산 지연을 넣어 GPU처럼 '단계 계산 시간'이 지배하게 만든다)
 3) 텐서 크기별 all-reduce 시간을 재서 지연(latency) 구간과 대역폭 구간을 본다.
"""
import time, torch, torch.nn as nn, torch.distributed as dist

dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size(); assert world == 2
torch.manual_seed(0)
D, B = 64, 32
full = nn.Sequential(nn.Linear(D, D), nn.Tanh(), nn.Linear(D, D), nn.Tanh(),
                     nn.Linear(D, D), nn.Tanh(), nn.Linear(D, 1))
stage = full[:4] if rank == 0 else full[4:]          # 같은 시드 → 두 랭크가 같은 초기 가중치
X = torch.randn(B, D); Y = torch.randn(B, 1)
WORK = 0.02                                            # 마이크로배치·단계당 가짜 계산 시간(초)

def pipeline_step(m):
    stage.zero_grad(); xs, outs = X.chunk(m), []
    t0 = time.time(); busy = 0.0
    for k in range(m):                                 # 순전파: 모든 마이크로배치 (GPipe)
        if rank == 0: inp = xs[k]
        else: inp = torch.empty(B // m, D); dist.recv(inp, 0); inp.requires_grad_()
        s = time.time(); out = stage(inp); time.sleep(WORK); busy += time.time() - s
        if rank == 0: dist.send(out.detach(), 1)
        outs.append((inp, out))
    loss_sum = 0.0
    for k in reversed(range(m)):                       # 역전파
        inp, out = outs[k]
        s = time.time()
        if rank == 1:
            loss = ((out - Y.chunk(m)[k]) ** 2).sum() / B; loss.backward(); loss_sum += loss.item()
            time.sleep(WORK); busy += time.time() - s
            dist.send(inp.grad, 0)
        else:
            g = torch.empty_like(out); dist.recv(g, 1); s = time.time()
            out.backward(g); time.sleep(WORK); busy += time.time() - s
    dist.barrier(); total = time.time() - t0
    return loss_sum, busy, total

# 1) 정확성: 단일 프로세스 기울기와 비교
loss, _, _ = pipeline_step(4)
ref = nn.Sequential(*[type(l)(*([D, l.out_features] if isinstance(l, nn.Linear) else [])) for l in full])
ref.load_state_dict(full.state_dict()); ref.zero_grad()
(((ref(X) - Y) ** 2).sum() / B).backward()
mine = [p.grad for p in stage.parameters()]
theirs = list(ref.parameters())[:4] if rank == 0 else list(ref.parameters())[4:]
err = max((a - b.grad).abs().max().item() for a, b in zip(mine, theirs))
for r in range(world):
    if r == rank: print(f"[rank{rank}] 단계 {'층1~2' if rank == 0 else '층3~4'}: 단일 계산과 기울기 최대 차이 {err:.1e}", flush=True)
    dist.barrier()

# 2) 버블 비율
if rank == 0: print("\n마이크로배치 m | 측정 버블(랭크 평균) | 이론 (p-1)/(m+p-1)", flush=True)
for m in (1, 2, 4, 8, 16):
    _, busy, total = pipeline_step(m)
    t = torch.tensor([1 - busy / total]); dist.all_reduce(t)
    if rank == 0: print(f"      {m:2d}       |        {t.item()/world:.2f}         |   {1/(m+1):.2f}", flush=True)

# 3) all-reduce 시간 대 크기
if rank == 0: print("\n원소 수      | 바이트     | all-reduce 평균 시간 | 유효 대역폭(2M(N-1)/N / 시간)", flush=True)
for n in (1, 1_000, 100_000, 1_000_000, 10_000_000):
    x = torch.ones(n); dist.all_reduce(x); dist.barrier()
    t0 = time.time()
    for _ in range(5): dist.all_reduce(x)
    dt = (time.time() - t0) / 5; nb = 4 * n
    if rank == 0: print(f"{n:11,d} | {nb/1e6:8.3f}MB | {dt*1e3:10.3f} ms        | {nb*2*(world-1)/world/dt/1e9:6.2f} GB/s", flush=True)
dist.destroy_process_group()
