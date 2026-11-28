"""17장 실습: 깊은 MLP(50층)에서 초기화·정규화·잔차가 활성값/그래디언트 크기에 미치는 영향.
합성 데이터, CPU 수십 초."""
import torch, torch.nn as nn, math
torch.manual_seed(0); torch.set_num_threads(4)
L, D = 50, 256
x = torch.randn(512, D); y = (x[:, :8].sum(1, keepdim=True) > 0).float()
def build(init, act, norm=None, residual=False):
    layers = nn.ModuleList([nn.Linear(D, D) for _ in range(L)])
    for l in layers:
        nn.init.zeros_(l.bias)
        if init == 'small': nn.init.normal_(l.weight, 0, 0.01)
        elif init == 'xavier': nn.init.xavier_normal_(l.weight)
        elif init == 'he': nn.init.kaiming_normal_(l.weight, nonlinearity='relu')
        elif init == 'big': nn.init.normal_(l.weight, 0, 0.1)
    norms = nn.ModuleList([{'ln': nn.LayerNorm(D), 'rms': nn.RMSNorm(D), None: nn.Identity()}[norm] for _ in range(L)])
    head = nn.Linear(D, 1)
    def fwd(h, rec=None):
        for i, (l, n) in enumerate(zip(layers, norms)):
            z = act(l(n(h)))
            h = h + z / math.sqrt(L) if residual else z
            if rec is not None: rec.append(h.std().item())
        return head(h)
    return fwd, list(layers.parameters()) + list(norms.parameters()) + list(head.parameters()), layers
relu, tanh = torch.relu, torch.tanh
configs = [("작은 정규분포 σ=0.01 + tanh", 'small', tanh, None, False),
           ("Xavier + tanh", 'xavier', tanh, None, False),
           ("Xavier + ReLU", 'xavier', relu, None, False),
           ("He + ReLU", 'he', relu, None, False),
           ("σ=0.1 + ReLU (너무 큼)", 'big', relu, None, False),
           ("σ=0.1 + ReLU + LayerNorm", 'big', relu, 'ln', False),
           ("He + ReLU + RMSNorm + 잔차(Pre-Norm)", 'he', relu, 'rms', True)]
print(f"{'설정':38s} {'1층 std':>9s} {'25층':>9s} {'50층':>9s} | {'1층 grad':>9s} {'50층 grad':>9s} | Adam 200스텝 후 loss")
for name, init, act, norm, res in configs:
    torch.manual_seed(0); fwd, params, layers = build(init, act, norm, res); rec = []
    out = fwd(x, rec); loss = nn.functional.binary_cross_entropy_with_logits(out, y); loss.backward()
    g1, gL = layers[0].weight.grad.norm().item(), layers[-1].weight.grad.norm().item()
    opt = torch.optim.Adam(params, 1e-3)
    for _ in range(200):
        opt.zero_grad(); l = nn.functional.binary_cross_entropy_with_logits(fwd(x), y); l.backward()
        opt.step()
    print(f"{name:38s} {rec[0]:9.2e} {rec[24]:9.2e} {rec[-1]:9.2e} | {g1:9.2e} {gL:9.2e} | {l.item():.4f}")
