"""43장 보조 실습 2: 서빙 스케줄러 모의실험 (GPU 불필요, 순수 파이썬).
(1) KV 메모리 할당: 최대 길이 연속 예약 vs 16토큰 블록(PagedAttention)
(2) 배칭: 정적 배칭 vs 연속 배칭 — 스텝 수와 평균 완료 시간
(3) 접두사 캐시: 공통 시스템 프롬프트를 공유할 때 프리필 토큰 절감
실행: python serving_sim.py
"""
import random, math
random.seed(0)
N, MAXLEN, BLOCK, MEM = 200, 2048, 16, 64 * 2048   # 요청 수, 최대 길이, 블록 크기, KV 슬롯(토큰) 총량
reqs = [(random.randint(50, 600), random.randint(20, 800)) for _ in range(N)]  # (프롬프트, 출력) 길이

# (1) 메모리 할당
used = [p + o for p, o in reqs]
contig = MEM // MAXLEN
paged_blocks = [math.ceil(u / BLOCK) for u in used]
avg_blocks = sum(paged_blocks) / N
paged = int(MEM // (avg_blocks * BLOCK))
waste_contig = 1 - sum(used) / (N * MAXLEN)
waste_paged = 1 - sum(used) / (sum(paged_blocks) * BLOCK)
print("[1] KV 메모리 할당 (총 슬롯 %d 토큰)" % MEM)
print(f"  연속 예약: 동시 요청 {contig}개, 예약 공간 중 낭비 {waste_contig:.1%}")
print(f"  블록({BLOCK}토큰) 할당: 평균 동시 요청 약 {paged}개, 낭비 {waste_paged:.1%}")

# (2) 배칭: 한 스텝 = 배치 안 모든 요청이 토큰 1개 생성 (프리필은 1스텝으로 단순화)
def static(batch):
    t, done = 0, []
    for i in range(0, N, batch):
        grp = reqs[i:i + batch]
        steps = 1 + max(o for _, o in grp)
        t += steps
        done += [t] * len(grp)          # 배치 전체가 끝나야 반환
    return t, sum(done) / N
def continuous(batch):
    queue, running, t, done = list(range(N)), {}, 0, []
    while queue or running:
        while queue and len(running) < batch:
            j = queue.pop(0); running[j] = reqs[j][1] + 1
        t += 1
        for j in list(running):
            running[j] -= 1
            if running[j] == 0:
                del running[j]; done.append(t)
    return t, sum(done) / N
print("[2] 배칭 (배치 크기 32, 모든 요청이 0초에 도착)")
for name, f in (("정적", static), ("연속", continuous)):
    tot, avg = f(32)
    print(f"  {name} 배칭: 총 스텝 {tot:5d}, 평균 완료 스텝 {avg:7.1f}")

# (3) 접두사 캐시
SYS = 2000
total = sum(SYS + p for p, _ in reqs)
cached = SYS + sum(p for p, _ in reqs)
print("[3] 접두사 캐시 (공통 시스템 프롬프트 2,000토큰)")
print(f"  프리필 토큰: 캐시 없음 {total:,} → 캐시 사용 {cached:,} ({1 - cached/total:.1%} 절감)")
