"""74장 실습 확장: EWC의 lambda를 바꿔 안정성-가소성 곡선을 본다.
forgetting_ewc.py의 데이터·모델·학습 함수를 그대로 재사용한다(마지막 실행부만 제외).
"""
import pathlib
src = (pathlib.Path(__file__).parent / "forgetting_ewc.py").read_text(encoding="utf-8")
exec(src.split("for method in")[0])          # 정의부만 실행

print(" lambda | 과제0(최종) | 과제2(최종) | 평균  | 과제0 망각")
for lam in [0.0, 20.0, 200.0, 2000.0]:
    tab = train("ewc", lam=lam)
    f = tab[-1]
    print(f" {lam:6.0f} |   {f[0]*100:5.1f}%   |   {f[2]*100:5.1f}%   | {sum(f)/3*100:5.1f}% | {(tab[0][0]-f[0])*100:5.1f}%p")
