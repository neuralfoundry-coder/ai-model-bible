"""7장 확장 실습: 순서 민감성, 평균 퍼셉트론, l2=0 발산, 학습률, 보정, 클래스 불균형, MLP로 XOR."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score

def sigmoid(z): return 1 / (1 + np.exp(-z))

# 1. 샘플 순서에 따라 AND 경계가 달라진다
X = np.array([[0,0],[0,1],[1,0],[1,1]], float); y_and = np.array([-1,-1,-1,1])
def perceptron(X, y, order, epochs=50, avg=False):
    w = np.zeros(X.shape[1]); b = 0.0; ws = np.zeros_like(w); bs = 0.0; c = 0
    for _ in range(epochs):
        m = 0
        for i in order:
            if y[i]*(X[i]@w+b) <= 0: w += y[i]*X[i]; b += y[i]; m += 1
            ws += w; bs += b; c += 1
        if m == 0 and not avg: break
    return (ws/c, bs/c) if avg else (w, b)
print("[1] AND, 샘플 순서별 경계 (w, b)")
for order in ([0,1,2,3],[3,2,1,0],[1,3,0,2]):
    w, b = perceptron(X, y_and, order); print(f"  순서 {order}: w={w}, b={b}")

# 데이터 준비
d = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.25, random_state=0, stratify=d.target)
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

# 2. 일반 vs 평균 퍼셉트론 (시드 5개)
print("[2] 유방암 데이터, 시드별 테스트 정확도 (일반 / 평균 퍼셉트론)")
for s in range(5):
    order = np.random.default_rng(s).permutation(len(ytr))
    yy = 2*ytr-1
    w, b = perceptron(Xtr, yy, order, epochs=30, avg=False)
    wa, ba = perceptron(Xtr, yy, order, epochs=30, avg=True)
    a1 = (np.sign(Xte@w+b) == 2*yte-1).mean(); a2 = (np.sign(Xte@wa+ba) == 2*yte-1).mean()
    print(f"  seed {s}: {a1:.4f} / {a2:.4f}")

def logreg(X, y, lr, epochs, l2, log=None):
    w = np.zeros(X.shape[1]); b = 0.0
    for ep in range(1, epochs+1):
        p = sigmoid(X@w+b)
        w -= lr*(X.T@(p-y)/len(y) + l2*w); b -= lr*np.mean(p-y)
        if log and ep in log:
            loss = -np.mean(y*np.log(p+1e-12)+(1-y)*np.log(1-p+1e-12))
            print(f"  epoch {ep:5d}  loss {loss:.4f}  |w| {np.linalg.norm(w):7.2f}")
    return w, b

# 3. 분리 가능한 데이터 + l2=0: 가중치 노름이 계속 커진다
print("[3] 분리 가능한 2D 데이터, l2=0")
rng = np.random.default_rng(0)
Xs = np.r_[rng.normal(-2,0.5,(50,2)), rng.normal(2,0.5,(50,2))]; ys = np.r_[np.zeros(50), np.ones(50)]
logreg(Xs, ys, 1.0, 10000, 0.0, log={10,100,1000,10000})
print("[3b] 같은 데이터, l2=0.01")
logreg(Xs, ys, 1.0, 10000, 0.01, log={10,100,1000,10000})

# 4. 학습률 비교 (200 에폭 뒤 학습 손실)
print("[4] 학습률별 200 에폭 후 학습 손실")
for lr in (0.001, 0.01, 0.1, 1.0, 10.0):
    w, b = logreg(Xtr, ytr, lr, 200, 1e-3); p = sigmoid(Xtr@w+b)
    print(f"  lr={lr:<6} loss {-np.mean(ytr*np.log(p+1e-12)+(1-ytr)*np.log(1-p+1e-12)):.4f}")

# 5. 보정: 확률 구간별 실제 양성 비율
w, b = logreg(Xtr, ytr, 0.1, 500, 1e-3); p = sigmoid(Xte@w+b)
print("[5] 테스트 확률 구간별 실제 비율")
for lo, hi in ((0,.1),(.1,.5),(.5,.9),(.9,1.01)):
    m = (p>=lo)&(p<hi)
    if m.sum(): print(f"  [{lo:.1f},{min(hi,1):.1f}) n={m.sum():3d} 평균예측 {p[m].mean():.3f} 실제 {yte[m].mean():.3f}")
print(f"  ROC-AUC {roc_auc_score(yte,p):.4f}")

# 6. 문턱값과 정밀도/재현율 (악성=0을 놓치지 않기)
print("[6] 문턱값별 악성(0) 탐지 재현율·정밀도")
for t in (0.5, 0.7, 0.9):
    pred_mal = (p < t)
    print(f"  t={t}: 재현율 {recall_score(yte==0, pred_mal):.3f} 정밀도 {precision_score(yte==0, pred_mal):.3f}")

# 7. 2-2-1 MLP(시그모이드)로 XOR 학습
print("[7] 은닉 2개 MLP로 XOR")
yx = np.array([0,1,1,0], float)
r = np.random.default_rng(1); W1 = r.normal(0,1,(2,2)); b1 = np.zeros(2); W2 = r.normal(0,1,2); b2 = 0.0
for ep in range(1, 5001):
    h = sigmoid(X@W1+b1); o = sigmoid(h@W2+b2)
    do = (o-yx); dh = np.outer(do, W2)*h*(1-h)
    W2 -= 1.0*h.T@do; b2 -= 1.0*do.sum(); W1 -= 1.0*X.T@dh; b1 -= 1.0*dh.sum(0)
    if ep in (1, 1000, 5000):
        print(f"  epoch {ep:4d} 출력 {np.round(o,3)}")
