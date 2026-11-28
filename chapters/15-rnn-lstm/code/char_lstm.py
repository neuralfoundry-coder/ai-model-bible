"""15장 실습: 문자 단위 LSTM 언어모델 (내장 한국어 텍스트, CPU/MPS 수 분)."""
import torch, torch.nn as nn, torch.nn.functional as F, time
torch.manual_seed(0)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
# 저작권 문제 없는 자체 작성 문장들을 반복해 작은 말뭉치를 만든다.
base = ("하늘은 맑고 바람은 시원하다. 아이들은 운동장에서 공을 찬다. "
        "선생님은 칠판에 그림을 그린다. 고양이는 창가에서 낮잠을 잔다. "
        "강아지는 마당에서 꼬리를 흔든다. 우리는 도서관에서 책을 읽는다. "
        "엄마는 부엌에서 김치찌개를 끓인다. 아빠는 정원에서 꽃에 물을 준다. "
        "기차는 터널을 지나 바다로 간다. 별은 밤하늘에서 반짝인다. ")
subj = ["아이들은", "고양이는", "강아지는", "우리는", "선생님은", "할머니는"]
place = ["운동장에서", "창가에서", "마당에서", "도서관에서", "부엌에서", "정원에서"]
act = ["공을 찬다.", "낮잠을 잔다.", "책을 읽는다.", "노래를 부른다.", "그림을 그린다.", "밥을 먹는다."]
g = torch.Generator().manual_seed(1)
extra = " ".join(f"{subj[torch.randint(6,(1,),generator=g)]} {place[torch.randint(6,(1,),generator=g)]} "
                 f"{act[torch.randint(6,(1,),generator=g)]}" for _ in range(600))
text = base * 20 + extra
chars = sorted(set(text)); V = len(chars); stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
print(f"말뭉치 {len(text)}자, 어휘 {V}개 문자, 장치 {dev}")
T_, B = 64, 64
def batch():
    ix = torch.randint(len(data) - T_ - 1, (B,))
    x = torch.stack([data[i:i + T_] for i in ix]); y = torch.stack([data[i + 1:i + T_ + 1] for i in ix])
    return x.to(dev), y.to(dev)
class CharRNN(nn.Module):
    def __init__(s, kind):
        super().__init__(); s.emb = nn.Embedding(V, 64)
        s.rnn = {'rnn': nn.RNN, 'gru': nn.GRU, 'lstm': nn.LSTM}[kind](64, 192, batch_first=True)
        s.out = nn.Linear(192, V)
    def forward(s, x, h=None): y, h = s.rnn(s.emb(x), h); return s.out(y), h
def sample(m, prompt, n=60, temp=0.8):
    m.eval(); x = torch.tensor([[stoi[c] for c in prompt]], device=dev); h = None; out = prompt
    with torch.no_grad():
        logits, h = m(x, h)
        for _ in range(n):
            p = F.softmax(logits[0, -1] / temp, -1); i = torch.multinomial(p, 1).item()
            out += chars[i]; logits, h = m(torch.tensor([[i]], device=dev), h)
    return out
for kind in ['rnn', 'gru', 'lstm']:
    torch.manual_seed(0); m = CharRNN(kind).to(dev); opt = torch.optim.Adam(m.parameters(), 3e-3)
    t0 = time.time(); log = []
    for step in range(1, 801):
        x, y = batch(); logits, _ = m(x); loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); gn = nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step in (1, 100, 200, 400, 800): log.append(f"{step}:{loss.item():.3f}")
    print(f"[{kind.upper():4s}] loss " + "  ".join(log) + f"  ({time.time()-t0:.0f}s)")
    torch.manual_seed(42); print("   샘플:", sample(m, "고양이는 "))
