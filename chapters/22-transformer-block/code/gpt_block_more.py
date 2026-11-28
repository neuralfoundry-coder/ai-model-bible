"""22장 추가 실험: ⑤ RMSNorm·LayerNorm 손 계산 검증  ⑥ 활성화 함수 표
⑦ GPT-2 small 파라미터 세기  ⑧ 잔차 유무에 따른 깊은 층 기울기  ⑨ 블록이 잔차 스트림에 더하는 양
실행: PYTHONPATH=<이 폴더> python gpt_block_more.py   (CPU 수십 초)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpt_block import RMSNorm, Block

torch.manual_seed(0)


def norms_by_hand():
    x = torch.tensor([[3.0, -1.0, 1.0, 5.0]])
    print("⑤ 입력 x =", x.tolist()[0])
    print("   RMSNorm  :", [round(v, 3) for v in RMSNorm(4)(x).tolist()[0]])
    print("   LayerNorm:", [round(v, 3) for v in F.layer_norm(x, (4,)).tolist()[0]])


def activations():
    z = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    print("\n⑥ z      :", z.tolist())
    for name, f in [("ReLU", F.relu), ("GELU", F.gelu), ("SiLU", F.silu), ("sigmoid", torch.sigmoid)]:
        print(f"   {name:7s}:", [round(v, 3) for v in f(z).tolist()])


class GPT2Block(nn.Module):  # GPT-2 원형: LayerNorm(편향 있음), 선형층 편향 있음, GELU 4d
    def __init__(self, d):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)


def gpt2_count():
    d, L, V, ctx = 768, 12, 50257, 1024
    blk = sum(p.numel() for p in GPT2Block(d).parameters())
    emb = V * d + ctx * d
    total = emb + L * blk + 2 * d  # 마지막 LayerNorm, 출력 헤드는 임베딩과 공유
    print(f"\n⑦ GPT-2 small: 블록 1개 {blk:,} / 임베딩(토큰+위치) {emb:,} / 합계 {total:,}")


def residual_grad():
    print("\n⑧ 24층 깊이, 입력 쪽 기울기 크기 (잔차 없음 vs 있음)")
    d = 64
    for use_res in (False, True):
        torch.manual_seed(0)
        layers = nn.ModuleList([nn.Sequential(RMSNorm(d), nn.Linear(d, d), nn.Tanh()) for _ in range(24)])
        x = torch.randn(8, d, requires_grad=True)
        h = x
        for f in layers:
            h = h + f(h) if use_res else f(h)
        h.pow(2).mean().backward()
        print(f"   {'잔차 있음' if use_res else '잔차 없음'}: |∂L/∂x| = {x.grad.norm():.2e}")


def stream_growth():
    print("\n⑨ 무작위 초기화된 Pre-LN 블록 8개를 지날 때 잔차 스트림의 크기(RMS)")
    torch.manual_seed(0)
    x = torch.randn(1, 16, 128)
    rms = [x.pow(2).mean().sqrt().item()]
    with torch.no_grad():
        for _ in range(8):
            x = Block(128, 4)(x)
            rms.append(x.pow(2).mean().sqrt().item())
    print("   " + " → ".join(f"{r:.2f}" for r in rms))


if __name__ == "__main__":
    norms_by_hand(); activations(); gpt2_count(); residual_grad(); stream_growth()
