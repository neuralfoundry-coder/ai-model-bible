"""72장 실습: 모델 파일 공급망 방어 — safetensors 검증 + pickle 정적 스캐너.

원칙: 의심 파일은 절대 '로드'하지 않는다. 바이트를 읽어 구조만 검사한다.
- safetensors: 헤더 구조(오프셋 연속성·경계·dtype 크기) 검증 + SHA-256 매니페스트 대조
- pickle / PyTorch .pt(zip 안의 data.pkl): pickletools로 opcode만 훑어 import(GLOBAL) 대상과
  호출(REDUCE 등) opcode를 허용 목록과 대조
시연용 '위험' 파일은 로드 시 print('hello')만 하는 무해한 예시다.
"""
from __future__ import annotations
import hashlib, io, json, os, pickle, pickletools, struct, sys, tempfile, zipfile

import torch
from safetensors.torch import save_file

# ---------------- safetensors 검증 ----------------
DTYPE_SIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
              "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
MAX_HEADER = 100 * 1024 * 1024

def verify_safetensors(path: str, expected_sha256: str | None = None) -> list[str]:
    errs = []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            return ["파일이 너무 짧음"]
        (n,) = struct.unpack("<Q", raw)
        if n > MAX_HEADER or 8 + n > size:
            return [f"헤더 길이 비정상: {n}"]
        try:
            header = json.loads(f.read(n))
        except Exception as e:
            return [f"헤더 JSON 파싱 실패: {e}"]
    data_len = size - 8 - n
    spans = []
    for name, meta in header.items():
        if name == "__metadata__":
            if not all(isinstance(v, str) for v in meta.values()):
                errs.append("__metadata__ 값은 문자열이어야 함")
            continue
        dt, shape, (b, e) = meta.get("dtype"), meta.get("shape"), meta.get("data_offsets", (None, None))
        if dt not in DTYPE_SIZE:
            errs.append(f"{name}: 알 수 없는 dtype {dt}"); continue
        numel = 1
        for s in shape:
            numel *= s
        if e - b != numel * DTYPE_SIZE[dt]:
            errs.append(f"{name}: 크기 불일치 (offset {e-b}B vs shape {numel*DTYPE_SIZE[dt]}B)")
        if not (0 <= b <= e <= data_len):
            errs.append(f"{name}: 오프셋이 데이터 영역 밖")
        spans.append((b, e, name))
    spans.sort()
    pos = 0
    for b, e, name in spans:          # 겹침·빈틈 없이 연속이어야 함
        if b != pos:
            errs.append(f"{name}: 오프셋 불연속/겹침 (기대 {pos}, 실제 {b})")
        pos = max(pos, e)
    if pos != data_len:
        errs.append(f"데이터 영역 끝에 설명되지 않은 바이트 {data_len - pos}B")
    if expected_sha256:
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != expected_sha256:
            errs.append(f"SHA-256 불일치 ({h[:12]}… ≠ {expected_sha256[:12]}…)")
    return errs

# ---------------- pickle 정적 스캐너 ----------------
SAFE_GLOBALS = {  # PyTorch state_dict 로딩에 흔히 필요한 최소 집합(예시)
    ("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"),
    ("torch", "FloatStorage"), ("torch", "LongStorage"), ("torch", "HalfStorage"),
    ("torch", "BFloat16Storage"), ("torch._utils", "_rebuild_parameter"),
}
DANGEROUS_MODULES = {"os", "posix", "nt", "subprocess", "builtins", "__builtin__", "sys",
                     "socket", "shutil", "importlib", "runpy", "webbrowser", "pty", "ctypes"}
CALL_OPS = {"REDUCE", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX", "BUILD"}

def scan_pickle_bytes(data: bytes) -> dict:
    globals_found, calls, findings = [], 0, []
    strings = []                          # STACK_GLOBAL은 직전 문자열 두 개를 모듈·이름으로 씀
    try:
        for op, arg, pos in pickletools.genops(io.BytesIO(data)):
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                strings.append(arg)
            if op.name == "GLOBAL":
                mod, name = arg.split(" ", 1)
                globals_found.append((mod, name))
            elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
                globals_found.append((strings[-2], strings[-1]))
            if op.name in CALL_OPS:
                calls += 1
    except Exception as e:                 # 일부러 깨뜨린 pickle도 '안전'이 아니라 '판정 불가'
        findings.append(f"파싱 중단(손상/변조 의심): {type(e).__name__}")
    for g in globals_found:
        if g[0].split(".")[0] in DANGEROUS_MODULES:
            findings.append(f"위험 import: {g[0]}.{g[1]}")
        elif g not in SAFE_GLOBALS:
            findings.append(f"허용 목록 밖 import: {g[0]}.{g[1]}")
    verdict = "위험" if any(f.startswith("위험") for f in findings) else ("검토 필요" if findings else "통과")
    return {"verdict": verdict, "globals": globals_found, "call_ops": calls, "findings": findings}

def scan_file(path: str) -> dict:
    with open(path, "rb") as f:
        head = f.read(4)
    if head[:2] == b"PK":                       # PyTorch 1.6+ 형식: zip 안의 *.pkl
        with zipfile.ZipFile(path) as z:
            pkls = [n for n in z.namelist() if n.endswith(".pkl")]
            res = {"verdict": "통과", "findings": [], "globals": [], "call_ops": 0}
            for n in pkls:
                r = scan_pickle_bytes(z.read(n))
                res["findings"] += [f"{n}: {x}" for x in r["findings"]]
                res["globals"] += r["globals"]; res["call_ops"] += r["call_ops"]
                if r["verdict"] == "위험" or (r["verdict"] == "검토 필요" and res["verdict"] == "통과"):
                    res["verdict"] = r["verdict"]
            return res
    return scan_pickle_bytes(open(path, "rb").read())

# ---------------- 시연 ----------------
class Harmless:
    """로드되는 순간 함수가 '호출'된다는 사실만 보여 주는 무해한 예시(print)."""
    def __reduce__(self):
        return (print, ("[로드 시 실행됨] hello",))

def main():
    d = tempfile.mkdtemp(dir=os.environ.get("BUILDSPACE_TMP", None))
    torch.manual_seed(0)
    sd = {"w": torch.randn(4, 3), "b": torch.zeros(3)}

    st = os.path.join(d, "model.safetensors"); save_file(sd, st)
    good_hash = hashlib.sha256(open(st, "rb").read()).hexdigest()
    print("① safetensors 정상 파일:", verify_safetensors(st, good_hash) or "검증 통과")

    tampered = os.path.join(d, "tampered.safetensors")
    buf = bytearray(open(st, "rb").read()); buf[-1] ^= 0xFF
    open(tampered, "wb").write(buf)
    print("② 마지막 바이트 변조:", verify_safetensors(tampered, good_hash))

    bad_hdr = os.path.join(d, "bad_header.safetensors")
    (n,) = struct.unpack("<Q", buf[:8]); hdr = json.loads(bytes(buf[8:8 + n]))
    hdr["w"]["data_offsets"] = [0, 8]                       # 겹치는 오프셋으로 조작
    hb = json.dumps(hdr).encode(); hb += b" " * (-len(hb) % 8)
    open(bad_hdr, "wb").write(struct.pack("<Q", len(hb)) + hb + bytes(open(st, "rb").read()[8 + n:]))
    print("③ 헤더 오프셋 조작:")
    for e in verify_safetensors(bad_hdr):
        print("   -", e)

    pt = os.path.join(d, "model.pt"); torch.save(sd, pt)
    r = scan_file(pt)
    print("④ torch.save 정상 state_dict:", r["verdict"], "| imports:", sorted(set(f"{m}.{n}" for m, n in r["globals"])))

    risky = os.path.join(d, "risky.pkl"); open(risky, "wb").write(pickle.dumps(Harmless()))
    r = scan_file(risky)
    print("⑤ __reduce__ 포함 pickle:", r["verdict"], "|", r["findings"], "| 호출 opcode", r["call_ops"])

    broken = os.path.join(d, "broken.pkl"); open(broken, "wb").write(pickle.dumps(Harmless())[:-1])
    r = scan_file(broken)
    print("⑥ 끝이 잘린(손상) pickle:", r["verdict"], "|", r["findings"])

    print("⑦ 참고: 안전한 로딩 경로")
    try:
        torch.load(risky, weights_only=True)
    except Exception as e:
        print("   torch.load(weights_only=True) 거부:", type(e).__name__)
    print("   safetensors 로드 키:", sorted(__import__("safetensors.torch", fromlist=["load_file"]).load_file(st)))

if __name__ == "__main__":
    main()
