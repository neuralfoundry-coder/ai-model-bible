"""19장 실습: (1) 손계산 어텐션 가중치 확인 (2) RNN vs 셀프 어텐션 비용 비교."""
import numpy as np

# (1) 디코더 상태 s 와 인코더 메모 h_j (2차원 장난감 벡터)
s = np.array([1.0, 0.5])
H = np.array([[0.2, 0.1],   # 나는
              [0.1, 0.9],   # 어제
              [1.0, 0.3],   # 빨간
              [2.0, 1.0]])  # 우산을
words = ["나는", "어제", "빨간", "우산을"]
e = H @ s                          # 곱셈형(내적) 점수
a = np.exp(e) / np.exp(e).sum()    # 소프트맥스
c = a @ H                          # 문맥 벡터
for w, ei, ai in zip(words, e, a):
    print(f"{w:4s} 점수={ei:.2f} 가중치={ai:.3f}")
print("가중치 합 =", round(a.sum(), 6))
print("문맥 벡터 c =", np.round(c, 3))

# (2) 층당 곱셈 수 비교: 어텐션 T^2*d, RNN T*d^2, 순차 단계 수
print("\n   T      d   어텐션(T^2 d)   RNN(T d^2)   비율  순차(RNN)")
for T, d in [(50, 512), (512, 512), (4096, 4096), (128000, 8192)]:
    att, rnn = T * T * d, T * d * d
    print(f"{T:6d} {d:6d} {att:14.3e} {rnn:12.3e} {att/rnn:6.2f} {T:8d}")
