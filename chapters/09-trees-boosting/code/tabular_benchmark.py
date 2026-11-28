"""9장 실습: 결정 트리 → 랜덤 포레스트 → 그래디언트 부스팅(sklearn/XGBoost/LightGBM/CatBoost).
표 데이터 '미니 대회': 합성 대출 상환 데이터(수치 + 범주형 + 결측치)로 ROC-AUC 를 겨룬다."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")   # macOS 에서 여러 OpenMP 런타임이 경합해 느려지는 것을 막는다
import time, warnings
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
import xgboost as xgb, lightgbm as lgb, catboost as cb
warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)

# ---------- 1. 작은 트리 하나를 눈으로 보기 ----------
bc = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(bc.data, bc.target, test_size=0.3, random_state=0, stratify=bc.target)
t = DecisionTreeClassifier(max_depth=2, random_state=0).fit(Xtr, ytr)
print("[1] 깊이 2 결정 트리 (유방암 데이터)")
print(export_text(t, feature_names=list(bc.feature_names), decimals=2))
print("깊이별 학습/테스트 정확도:")
for d in [1, 2, 3, 5, 8, None]:
    m = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr, ytr)
    print(f"  max_depth={str(d):4s}  train {m.score(Xtr, ytr):.3f}  test {m.score(Xte, yte):.3f}  leaves {m.get_n_leaves()}")

# ---------- 2. 합성 '대출 상환' 데이터 ----------
n = 30000
df = pd.DataFrame({
    "age": rng.integers(20, 70, n),
    "income": np.round(rng.lognormal(8.0, 0.5, n), -1),          # 월소득(만원 단위 가정)
    "debt_ratio": rng.beta(2, 5, n),
    "n_loans": rng.poisson(1.5, n),
    "late_12m": rng.poisson(0.3, n),
    "job": rng.choice(["회사원", "자영업", "공무원", "프리랜서", "학생", "무직"], n, p=[.45, .2, .1, .12, .08, .05]),
    "region": rng.choice([f"R{i:02d}" for i in range(30)], n),
    "tenure_m": rng.integers(0, 240, n),
})
job_risk = {"회사원": 0, "자영업": .4, "공무원": -.6, "프리랜서": .5, "학생": .3, "무직": 1.2}
region_risk = {f"R{i:02d}": v for i, v in enumerate(rng.normal(0, .35, 30))}
logit = (-2.2 + 3.0 * (df.debt_ratio - .3) + .8 * df.late_12m + .25 * np.maximum(df.n_loans - 2, 0)
         - .6 * np.log(df.income / 3000) + df.job.map(job_risk) + df.region.map(region_risk)
         + .9 * ((df.age < 27) & (df.debt_ratio > .4))                        # 상호작용
         - .004 * np.minimum(df.tenure_m, 120))
df["default"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
# 결측치 주입 (소득 미기재 8%)
df.loc[rng.random(n) < .08, "income"] = np.nan
print(f"\n[2] 합성 대출 데이터 {df.shape}, 연체율 {df.default.mean():.3f}, 소득 결측 {df.income.isna().mean():.3f}")

y = df.pop("default").values
cat_cols = ["job", "region"]
for c in cat_cols:
    df[c] = df[c].astype("category")
Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=0.3, random_state=0, stratify=y)
# 트리 앙상블(sklearn RF)용 수치 인코딩: 범주 코드, 결측은 -1
def to_num(X):
    Z = X.copy()
    for c in cat_cols: Z[c] = Z[c].cat.codes
    return Z.fillna(-1)

results = []
def run(name, fit_pred):
    t0 = time.time(); p = fit_pred(); dt = time.time() - t0
    auc = roc_auc_score(yte, p); results.append((name, auc, dt))
    print(f"  {name:28s} AUC {auc:.4f}  ({dt:5.1f}s)")

print("모델별 테스트 ROC-AUC:")
run("결정 트리 (depth=6)", lambda: DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=0)
    .fit(to_num(Xtr), ytr).predict_proba(to_num(Xte))[:, 1])
run("랜덤 포레스트 (300 trees)", lambda: RandomForestClassifier(300, min_samples_leaf=20, n_jobs=-1, random_state=0)
    .fit(to_num(Xtr), ytr).predict_proba(to_num(Xte))[:, 1])
run("sklearn HistGradientBoosting", lambda: HistGradientBoostingClassifier(learning_rate=.05, max_iter=400,
    categorical_features="from_dtype", random_state=0).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
run("XGBoost (hist)", lambda: xgb.XGBClassifier(n_estimators=400, learning_rate=.05, max_depth=4, subsample=.8,
    colsample_bytree=.8, tree_method="hist", enable_categorical=True, n_jobs=-1, random_state=0)
    .fit(Xtr, ytr).predict_proba(Xte)[:, 1])
run("LightGBM", lambda: lgb.LGBMClassifier(n_estimators=400, learning_rate=.05, num_leaves=15, subsample=.8,
    subsample_freq=1, colsample_bytree=.8, verbose=-1, random_state=0).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
run("CatBoost", lambda: cb.CatBoostClassifier(iterations=400, learning_rate=.05, depth=4, verbose=0,
    random_seed=0, cat_features=cat_cols).fit(Xtr.astype({c: str for c in cat_cols}), ytr)
    .predict_proba(Xte.astype({c: str for c in cat_cols}))[:, 1])
run("로지스틱 회귀 (원-핫, 기준선)", lambda: __import__("sklearn.pipeline", fromlist=["x"]).make_pipeline(
    __import__("sklearn.compose", fromlist=["x"]).ColumnTransformer([
        ("cat", __import__("sklearn.preprocessing", fromlist=["x"]).OneHotEncoder(handle_unknown="ignore"), cat_cols)],
        remainder=__import__("sklearn.pipeline", fromlist=["x"]).make_pipeline(
            __import__("sklearn.impute", fromlist=["x"]).SimpleImputer(),
            __import__("sklearn.preprocessing", fromlist=["x"]).StandardScaler())),
    __import__("sklearn.linear_model", fromlist=["x"]).LogisticRegression(max_iter=2000))
    .fit(Xtr, ytr).predict_proba(Xte)[:, 1])

# ---------- 3. 부스팅 라운드 수와 조기 종료 ----------
print("\n[3] LightGBM 조기 종료 (학습률 0.1, 검증 손실 기준)")
Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=1, stratify=ytr)
m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=.1, num_leaves=63, verbose=-1, random_state=0)
m.fit(Xa, ya, eval_set=[(Xv, yv)], eval_metric="binary_logloss",
      callbacks=[lgb.early_stopping(50, verbose=False)])
hist = m.evals_result_["valid_0"]["binary_logloss"]
for r in [1, 10, 50, 100, 200, 400]:
    if r <= len(hist): print(f"  round {r:4d}  val logloss {hist[r-1]:.4f}")
print(f"  최적 라운드 {m.best_iteration_}, 테스트 AUC {roc_auc_score(yte, m.predict_proba(Xte)[:, 1]):.4f}")

# ---------- 4. 무엇이 중요했나: 순열 중요도 ----------
gb = lgb.LGBMClassifier(n_estimators=400, learning_rate=.05, num_leaves=15, verbose=-1, random_state=0).fit(Xtr, ytr)
pi = permutation_importance(gb, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=0)
print("\n[4] 순열 중요도 (AUC 감소량)")
for i in np.argsort(-pi.importances_mean):
    print(f"  {Xte.columns[i]:12s} {pi.importances_mean[i]:+.4f} ± {pi.importances_std[i]:.4f}")
