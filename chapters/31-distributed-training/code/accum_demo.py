"""31장 변형 실험: DDP 기울기 누적과 no_sync (gloo/CPU, 수 초).

실행: GLOO_SOCKET_IFNAME=lo0 torchrun --nnodes=1 --nproc_per_node=2 \
        --master_addr=127.0.0.1 --master_port=29514 accum_demo.py
 같은 전역 배치(랭크당 64샘플)를
  (a) 한 번에 64샘플,  (b) 16샘플 × 4회 누적(매번 all-reduce),  (c) 16샘플 × 4회 누적(no_sync, 마지막만 all-reduce)
 로 계산해 기울기가 같은지, all-reduce 호출 수와 시간이 어떻게 다른지 비교한다.
"""
import time, torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group("gloo")
rank = dist.get_rank()
calls = {"n": 0}
def hook(state, bucket):                     # DDP 통신 훅: all-reduce 호출 수를 센다
    calls["n"] += 1
    t = bucket.buffer(); t.div_(dist.get_world_size())
    return dist.all_reduce(t, async_op=True).get_future().then(lambda f: f.value()[0])

def make():
    torch.manual_seed(0)
    m = DDP(nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1)),
            bucket_cap_mb=1)
    m.register_comm_hook(None, hook); return m
g = torch.Generator().manual_seed(rank); X = torch.randn(64, 256, generator=g); Y = torch.randn(64, 1, generator=g)
loss_fn = lambda m, x, y: ((m(x) - y) ** 2).sum() / 64            # 전역 평균이 되도록 합/64

def run(mode, reps=20):
    m = make(); calls["n"] = 0; t0 = time.time()
    for _ in range(reps):
        m.zero_grad()
        if mode == "full": loss_fn(m, X, Y).backward()
        else:
            for k in range(4):
                xs, ys = X[k*16:(k+1)*16], Y[k*16:(k+1)*16]
                if mode == "nosync" and k < 3:
                    with m.no_sync(): loss_fn(m, xs, ys).backward()
                else: loss_fn(m, xs, ys).backward()
    dt = (time.time() - t0) / reps
    return torch.cat([p.grad.flatten() for p in m.parameters()]), calls["n"] / reps, dt

ref, c0, t0 = run("full"); a, c1, t1 = run("accum"); b, c2, t2 = run("nosync")
if rank == 0:
    print(f"파라미터 {ref.numel():,}개, 버킷 1MB")
    print(f"(a) 한 번에 64      : 스텝당 all-reduce {c0:4.1f}회, {t0*1e3:6.1f} ms")
    print(f"(b) 16×4 누적(매번)  : 스텝당 all-reduce {c1:4.1f}회, {t1*1e3:6.1f} ms, (a)와 기울기 차이 {(a-ref).abs().max():.1e}")
    print(f"(c) 16×4 누적 no_sync: 스텝당 all-reduce {c2:4.1f}회, {t2*1e3:6.1f} ms, (a)와 기울기 차이 {(b-ref).abs().max():.1e}")
dist.destroy_process_group()
