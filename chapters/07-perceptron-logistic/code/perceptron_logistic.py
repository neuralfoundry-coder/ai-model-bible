"""7장 실습: 퍼셉트론과 로지스틱 회귀를 NumPy로 직접 구현하고 XOR 문제를 확인한다."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)

# ---------- 1. 퍼셉트론 (Rosenblatt 1957) ----------
class Perceptron:
    def __init__(self, lr=1.0, epochs=50):
        self.lr, self.epochs = lr, epochs
    def fit(self, X, y):                     # y ∈ {-1, +1}
        self.w = np.zeros(X.shape[1]); self.b = 0.0
        self.history = []
        for ep in range(self.epochs):
            mistakes = 0
            for xi, yi in zip(X, y):
                if yi * (xi @ self.w + self.b) <= 0:   # 틀렸을 때만 갱신
                    self.w += self.lr * yi * xi
                    self.b += self.lr * yi
                    mistakes += 1
            self.history.append(mistakes)
            if mistakes == 0:
                break
        return self
    def predict(self, X):
        return np.where(X @ self.w + self.b > 0, 1, -1)

# AND 게이트: 선형 분리 가능
X_gate = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
y_and = np.array([-1, -1, -1, 1])
y_xor = np.array([-1, 1, 1, -1])
p = Perceptron(epochs=20).fit(X_gate, y_and)
print("[AND] 에폭별 오분류:", p.history, "| w =", p.w, "b =", p.b)
p = Perceptron(epochs=20).fit(X_gate, y_xor)
print("[XOR] 에폭별 오분류:", p.history, "| 정확도 =", (p.predict(X_gate) == y_xor).mean())

# 특성 하나 추가(x1*x2)하면 XOR도 선형 분리 가능
X_xor_feat = np.c_[X_gate, X_gate[:, 0] * X_gate[:, 1]]
p = Perceptron(epochs=20).fit(X_xor_feat, y_xor)
print("[XOR + x1·x2 특성] 오분류:", p.history, "| 정확도 =", (p.predict(X_xor_feat) == y_xor).mean())

# ---------- 2. 로지스틱 회귀 (경사하강법) ----------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train_logreg(X, y, lr=0.1, epochs=500, l2=1e-3):   # y ∈ {0,1}
    w = np.zeros(X.shape[1]); b = 0.0; n = len(y)
    for ep in range(epochs):
        p = sigmoid(X @ w + b)
        loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)) + l2 / 2 * w @ w
        grad_w = X.T @ (p - y) / n + l2 * w      # 교차 엔트로피 기울기 = X^T (p - y)
        grad_b = np.mean(p - y)
        w -= lr * grad_w; b -= lr * grad_b
        if ep in (0, 9, 49, 199, epochs - 1):
            print(f"  epoch {ep+1:4d}  loss {loss:.4f}")
    return w, b

data = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(data.data, data.target, test_size=0.25,
                                      random_state=0, stratify=data.target)
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

print("\n[유방암 데이터] 학습", Xtr.shape, "테스트", Xte.shape)
print("직접 구현 로지스틱 회귀:")
w, b = train_logreg(Xtr, ytr)
acc = ((sigmoid(Xte @ w + b) > 0.5) == yte).mean()
print(f"  테스트 정확도 {acc:.4f}")

pc = Perceptron(lr=0.1, epochs=100).fit(Xtr, 2 * ytr - 1)
print(f"직접 구현 퍼셉트론: 마지막 에폭 오분류 {pc.history[-1]}, 테스트 정확도 {(pc.predict(Xte) == 2*yte-1).mean():.4f}")

sk = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
print(f"scikit-learn LogisticRegression: 테스트 정확도 {sk.score(Xte, yte):.4f}")

# 확률 출력의 의미: 가장 확신하는/애매한 샘플
prob = sigmoid(Xte @ w + b)
order = np.argsort(np.abs(prob - 0.5))
print("가장 애매한 샘플 3개 확률:", np.round(prob[order[:3]], 3), "실제:", yte[order[:3]])
top = np.argsort(-np.abs(w))[:5]
print("가중치 절댓값 상위 5개 특성:")
for i in top:
    print(f"  {data.feature_names[i]:25s} {w[i]:+.3f}")
