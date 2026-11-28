"""56장 확장 실습: 오디오 기초를 손으로 확인 (다운로드 없음, CPU 수 초)
(1) 로그-멜 스펙트로그램 모양과 프레임 수  (2) SNR(dB) 계산  (3) WER 편집 거리
(4) CTC: 정렬 경우의 수와 확률 합, 탐욕 디코딩  (5) 잔차 벡터 양자화(RVQ): 코드북 수와 복원 오차·비트율
"""
import math, itertools, torch
torch.manual_seed(0)
sr = 16000
# ---- 1) 로그-멜 ----
t = torch.arange(0, 2.0, 1 / sr)
chirp = torch.sin(2 * math.pi * (200 * t + 900 * t ** 2))          # 200Hz -> 3800Hz 로 올라가는 소리
def mel_fb(n_mels=80, n_fft=400, sr=16000):
    hz2mel = lambda f: 2595 * math.log10(1 + f / 700); mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = torch.tensor([mel2hz(m) for m in torch.linspace(0, hz2mel(sr / 2), n_mels + 2).tolist()])
    bins = torch.linspace(0, sr / 2, n_fft // 2 + 1); fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for i in range(n_mels):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = torch.clamp(torch.minimum((bins - l) / (c - l), (r - bins) / (r - c)), min=0)
    return fb, pts
fb, pts = mel_fb()
spec = torch.stft(chirp, n_fft=400, hop_length=160, win_length=400, window=torch.hann_window(400), return_complex=True).abs() ** 2
mel = fb @ spec          # 25ms 창(400샘플), 10ms 간격(160샘플)
print(f"  멜 대역 중심 주파수 예: 1번 {pts[1]:.0f}Hz, 10번 {pts[10]:.0f}Hz, 40번 {pts[40]:.0f}Hz, 80번 {pts[80]:.0f}Hz")
logmel = (mel + 1e-10).log10()
print(f"[로그-멜] 2.0초, 16kHz -> 샘플 {len(chirp)}개 -> {tuple(logmel.shape)} (멜 80 x 프레임)")
peak = logmel.argmax(0)
print("  프레임별 최강 멜 대역(0.25초 간격):", [int(peak[i]) for i in range(0, logmel.shape[1], 25)])
# ---- 2) SNR ----
noise = torch.randn_like(chirp)
for snr_db in [20, 5, 0, -5]:
    scale = (chirp.pow(2).mean() / (noise.pow(2).mean() * 10 ** (snr_db / 10))).sqrt()
    n = noise * scale
    print(f"[SNR] 목표 {snr_db:3d}dB -> 신호전력 {chirp.pow(2).mean():.3f}, 잡음전력 {n.pow(2).mean():.4f}, "
          f"실측 {10*math.log10(chirp.pow(2).mean()/n.pow(2).mean()):.1f}dB")
# ---- 3) WER ----
def wer(ref, hyp):
    r, h = ref.split(), hyp.split(); d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1): d[i][0] = i
    for j in range(len(h) + 1): d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (r[i-1] != h[j-1]))
    return d[-1][-1], len(r)
for ref, hyp in [("오늘 서울 날씨는 맑고 기온은 십 도입니다", "오늘 서울 날씨는 맑고 기온은 10도 입니다"),
                 ("회의는 세 시에 시작합니다", "회의는 세시에 시작 합니다"),
                 ("the cat sat on the mat", "the cat sat on mat today")]:
    e, n = wer(ref, hyp); print(f"[WER] {e}/{n} = {e/n:.0%}  | 정답 '{ref}' / 인식 '{hyp}'")
# ---- 4) CTC ----
V = ["_", "c", "a", "t"]                        # _ = blank
def collapse(path):
    out, prev = [], None
    for s in path:
        if s != prev and s != "_": out.append(s)
        prev = s
    return "".join(out)
T = 5
paths = [p for p in itertools.product(V, repeat=T) if collapse(p) == "cat"]
print(f"[CTC] 길이 {T} 프레임에서 'cat'으로 접히는 정렬 수: {len(paths)} (전체 {len(V)**T}개 중)")
print("  예:", ["".join(p) for p in paths[:6]])
logits = torch.randn(T, len(V)); logits[0, 1] += 2; logits[1, 2] += 2; logits[2, 0] += 1; logits[3, 3] += 2; logits[4, 3] += 1
P = logits.softmax(-1)
brute = sum(math.prod(P[i, V.index(s)].item() for i, s in enumerate(p)) for p in paths)
ctc = torch.nn.functional.ctc_loss(P.log()[:, None], torch.tensor([[1, 2, 3]]), torch.tensor([T]), torch.tensor([3]), reduction="sum")
greedy = "".join(V[i] for i in P.argmax(-1).tolist())
print(f"  모든 정렬 확률 합(완전탐색) {brute:.5f} | exp(-CTC손실) {math.exp(-ctc.item()):.5f} | 탐욕 경로 '{greedy}' -> '{collapse(greedy)}'")
# ---- 5) RVQ ----
x = torch.randn(4000, 16) @ torch.randn(16, 16) * 0.5            # 상관된 16차원 '오디오 프레임 특징'
def kmeans(z, k, it=25):
    c = z[torch.randperm(len(z))[:k]].clone()
    for _ in range(it):
        a = torch.cdist(z, c).argmin(1)
        for j in range(k):
            m = a == j
            if m.any(): c[j] = z[m].mean(0)
    return c, torch.cdist(z, c).argmin(1)
res = x.clone(); recon = torch.zeros_like(x); base = x.pow(2).mean().item()
print(f"[RVQ] 원 신호 평균 제곱 {base:.3f}, 코드북 크기 256(8비트), 프레임 75개/초 가정")
for q in range(1, 6):
    c, a = kmeans(res, 256); recon += c[a]; res = x - recon
    err = res.pow(2).mean().item()
    print(f"  코드북 {q}개: 잔차 오차 {err:.3f} ({err/base:.1%}), SNR {10*math.log10(base/err):5.1f}dB, 비트율 {q*8*75/1000:.1f} kbps")
