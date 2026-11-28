"""76장 실습: '과업 시간이 d개월마다 두 배' 추세 외삽의 민감도.
가상의 출발값 H0 = 1시간(실측값이 아니라 예시)에서, 배가 시간 d를 바꾸면
'사람 기준 1개월(167 근무시간) 과업'에 도달하는 시점이 얼마나 달라지는지 계산한다.
또 d가 불확실(로그정규)할 때 도달 연수 분포의 분위수를 본다. numpy, 1초.
"""
import numpy as np
H0, target = 1.0, 167.0
doublings = np.log2(target / H0)
print(f"필요한 배가 횟수 = log2({target:.0f}/{H0:.0f}) = {doublings:.2f}회")
for d in [4, 5, 7, 10, 14]:
    print(f"  배가 시간 {d:2d}개월 → {doublings*d/12:5.2f}년 후")
rng = np.random.default_rng(0)
d = np.exp(rng.normal(np.log(7), 0.4, 100_000))      # 중앙값 7개월, 로그 표준편차 0.4
years = doublings * d / 12
q = np.percentile(years, [10, 50, 90])
print(f"\n배가 시간 불확실(중앙 7개월, 10~90% 구간 {np.percentile(d,10):.1f}~{np.percentile(d,90):.1f}개월)")
print(f"  도달 연수 10%: {q[0]:.2f}년, 50%: {q[1]:.2f}년, 90%: {q[2]:.2f}년")
# 추세가 도중에 꺾이는 경우: 2년 후 배가 시간이 2배로 느려짐
d0 = 7; t1 = 24; done = t1 / d0
rest = max(doublings - done, 0) * d0 * 2
print(f"\n2년 뒤 배가 시간이 {d0}→{d0*2}개월로 느려지면: {(t1+rest)/12:.2f}년 (꺾임 없으면 {doublings*d0/12:.2f}년)")
