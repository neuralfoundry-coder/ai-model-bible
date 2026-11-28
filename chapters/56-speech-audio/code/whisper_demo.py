"""56장 실습: Whisper-tiny 추론과 초소형 미세조정 (macOS `say` 합성 음성 사용, 데이터 다운로드 없음)
1) 로그-멜 특징과 인코더 출력 모양  2) 영어·한국어 받아쓰기와 언어 감지  3) 잡음(SNR)에 따른 견고성
4) 처음 보는 고유명사 'Velloria'를 합성 음성 24문장으로 미세조정 → 다른 목소리로 평가
macOS 전용(say/afconvert). 다른 OS에서는 16kHz 모노 wav를 직접 준비해 load_wav에 넣으면 된다.
"""
import os, subprocess, wave, tempfile, random, time, re
import numpy as np, torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

torch.manual_seed(0); random.seed(0); np.random.seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
TMP = os.path.join(os.environ.get("BUILDSPACE", "/Volumes/BuildSpace"), "tmp", "ch56"); os.makedirs(TMP, exist_ok=True)

def tts(text, voice):
    """macOS say → 16kHz 모노 16bit wav → float32 numpy"""
    aiff = os.path.join(TMP, "x.aiff"); wav = os.path.join(TMP, "x.wav")
    subprocess.run(["say", "-v", voice, "-o", aiff, text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True)
    with wave.open(wav) as w: a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return a.astype(np.float32) / 32768.0

name = "openai/whisper-tiny"
proc = WhisperProcessor.from_pretrained(name)
model = WhisperForConditionalGeneration.from_pretrained(name).to(dev).eval()
print(f"whisper-tiny 파라미터 {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

def transcribe(audio, lang=None, task="transcribe"):
    f = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
    kw = {"task": task}; 
    if lang: kw["language"] = lang
    with torch.no_grad(): ids = model.generate(f, max_new_tokens=60, **kw)
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

# ---- 1) 특징 모양 ----
en = tts("The quick brown fox jumps over the lazy dog.", "Samantha")
feat = proc(en, sampling_rate=16000, return_tensors="pt").input_features
print(f"오디오 {len(en)/16000:.2f}초 → 로그-멜 {tuple(feat.shape)} (80 멜 × 3000 프레임 = 30초로 패딩)")
with torch.no_grad(): enc = model.model.encoder(feat.to(dev)).last_hidden_state
print("인코더 출력:", tuple(enc.shape), "(합성곱 stride 2로 프레임 절반 → 1500 × 384)")

# ---- 2) 받아쓰기·언어 감지·번역 ----
ko = tts("오늘 서울의 날씨는 맑고 기온은 영상 십 도입니다.", "Yuna")
print("\n[EN]", transcribe(en))
print("[KO 자동감지]", transcribe(ko))
print("[KO→EN 번역 task]", transcribe(ko, lang="ko", task="translate"))
f = proc(ko, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
with torch.no_grad():
    logits = model(f, decoder_input_ids=torch.tensor([[model.config.decoder_start_token_id]], device=dev)).logits[0, -1]
lang_tok = {t: proc.tokenizer.convert_tokens_to_ids(t) for t in ["<|en|>", "<|ko|>", "<|ja|>", "<|zh|>"]}
p = logits[list(lang_tok.values())].softmax(-1)
print("언어 토큰 확률(4개 중):", {k: round(v.item(), 3) for k, v in zip(lang_tok, p)})

# ---- 3) 잡음 견고성 ----
def wer(ref, hyp):
    r = re.sub(r"[^a-z' ]", "", ref.lower()).split(); h = re.sub(r"[^a-z' ]", "", hyp.lower()).split()
    d = np.zeros((len(r) + 1, len(h) + 1)); d[:, 0] = range(len(r) + 1); d[0] = range(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1, d[i-1, j-1] + (r[i-1] != h[j-1]))
    return d[-1, -1] / len(r)
ref = "Please turn off the lights in the kitchen before you leave the house tonight."
clean = tts(ref, "Daniel")
print("\n[잡음 견고성] 원문:", ref)
for snr in [None, 20, 10, 5, 0, -5]:
    if snr is None: x = clean; tag = "깨끗함"
    else:
        noise = np.random.randn(len(clean)).astype(np.float32)
        noise *= np.sqrt((clean ** 2).mean() / (10 ** (snr / 10)) / (noise ** 2).mean()); x = clean + noise; tag = f"SNR {snr:3d}dB"
    h = transcribe(x, lang="en"); print(f"  {tag:10s} WER {wer(ref, h)*100:5.1f}%  | {h}")

# ---- 4) 고유명사 미세조정 ----
WORD = "Velloria"
tmpl = ["Please send the report to {} by Friday.", "{} will join the meeting tomorrow.", "I met {} at the train station.",
        "Have you talked to {} about the budget?", "The package from {} arrived this morning.", "{} is the new project manager.",
        "Call {} when you get home.", "We are flying to {} next spring.", "{} said the server is down again.",
        "Thank you, {}, for your help.", "The award goes to {}.", "Is {} coming to dinner tonight?"]
train_voices = ["Samantha", "Daniel", "Karen", "Fred"]; test_voices = ["Eddy (영어(미국))", "Flo (영어(영국))", "Reed (영어(미국))"]
train_tmpl, test_tmpl = tmpl[:8], tmpl[8:]
t0 = time.time()
train = [(tts(t.format(WORD), v), t.format(WORD)) for t in train_tmpl for v in train_voices[:3]]        # 24개
test = [(tts(t.format(WORD), v), t.format(WORD)) for t in test_tmpl for v in test_voices]               # 12개 (문장·목소리 모두 새것)
print(f"\n[미세조정] 학습 {len(train)}개 / 평가 {len(test)}개 합성 ({time.time()-t0:.0f}s)")
def evaluate(tag):
    hyps = [transcribe(a, lang="en") for a, _ in test]
    hit = sum(WORD.lower() in h.lower() for h in hyps); w = np.mean([wer(r, h) for (_, r), h in zip(test, hyps)])
    print(f"  [{tag}] '{WORD}' 정확 표기 {hit}/{len(test)}, 평균 WER {w*100:.1f}%  예: {hyps[0]!r}, {hyps[5]!r}")
    return hyps
evaluate("미세조정 전")
# 일반 문장(목표 단어 없음) — 망각 확인용
gen_ref = ["The weather is lovely today, so let us walk to the park.", "My computer needs a new battery and a faster charger."]
gen = [(tts(s, "Shelley (영어(미국))"), s) for s in gen_ref]
print("  일반 문장 WER(전):", [round(wer(r, transcribe(a, lang="en")) * 100, 1) for a, r in gen])

model.train()
for p in model.model.encoder.parameters(): p.requires_grad_(False)          # 인코더 얼림, 디코더만 학습
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
proc.tokenizer.set_prefix_tokens(language="en", task="transcribe")
F_all = proc([a for a, _ in train], sampling_rate=16000, return_tensors="pt").input_features
L = proc.tokenizer([r for _, r in train], return_tensors="pt", padding=True)
labels = L.input_ids.masked_fill(L.attention_mask == 0, -100)
if (labels[:, 0] == model.config.decoder_start_token_id).all(): labels = labels[:, 1:]   # SOT는 모델이 앞에 붙인다
for step in range(1, 61):
    i = torch.randint(0, len(train), (8,))
    out = model(input_features=F_all[i].to(dev), labels=labels[i].to(dev))
    opt.zero_grad(); out.loss.backward(); opt.step()
    if step % 20 == 0 or step == 1: print(f"  step {step:3d} loss {out.loss.item():.3f}")
model.eval()
evaluate("미세조정 후")
print("  일반 문장 WER(후):", [round(wer(r, transcribe(a, lang="en")) * 100, 1) for a, r in gen])
