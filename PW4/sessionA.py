import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/concrete.csv")
print("Rows before cleaning:", len(df))
print("Duplicates:", df.duplicated().sum())
print("Missing values:")
print(df.isna().sum())

df = df.drop_duplicates().reset_index(drop=True)
print("Rows after cleaning:", len(df))
print(df.describe().round(2))

X = df.drop(columns="strength")
y = df["strength"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(df["cement"], df["strength"], s=10, alpha=0.5)
axes[0].set_xlabel("cement (kg/m3)")
axes[0].set_ylabel("strength (MPa)")
axes[1].scatter(df["age"], df["strength"], s=10, alpha=0.5)
axes[1].set_xlabel("age (days)")
axes[1].set_ylabel("strength (MPa)")
plt.tight_layout()
plt.savefig("results/A_strength_scatter.png", dpi=150)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("Train:", X_train.shape, "Test:", X_test.shape)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def adj_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

lin = LinearRegression()
lin.fit(X_train, y_train)
pred_tr = lin.predict(X_train)
pred_te = lin.predict(X_test)

print("\nLINEAR REGRESSION")
print("intercept:", round(lin.intercept_, 4))
for name, c in zip(X.columns, lin.coef_):
    print(" ", name, round(c, 5))

n, p = X_train.shape
lin_table = pd.DataFrame([{
    "train_RMSE": np.sqrt(mean_squared_error(y_train, pred_tr)),
    "test_RMSE": np.sqrt(mean_squared_error(y_test, pred_te)),
    "test_MAE": mean_absolute_error(y_test, pred_te),
    "train_R2": r2_score(y_train, pred_tr),
    "train_adjR2": adj_r2(r2_score(y_train, pred_tr), n, p),
    "test_R2": r2_score(y_test, pred_te),
}]).round(4)
print(lin_table.to_string(index=False))

res = y_test - pred_te
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(X_test["age"], res, s=12, alpha=0.6)
ax.axhline(0, color="black")
ax.set_xscale("log")
ax.set_xlabel("age (days, log scale)")
ax.set_ylabel("residual (MPa)")
plt.tight_layout()
plt.savefig("results/A_residuals_age.png", dpi=150)

from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

print("\nPOLYNOMIAL REGRESSION")
rows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(PolynomialFeatures(degree=d, include_bias=False),
                         StandardScaler(),
                         LinearRegression())
    poly.fit(X_train, y_train)
    p_feat = poly[0].n_output_features_
    ptr = poly.predict(X_train)
    pte = poly.predict(X_test)
    r2_tr = r2_score(y_train, ptr)
    rows.append({
        "degree": d,
        "p": p_feat,
        "train_RMSE": np.sqrt(mean_squared_error(y_train, ptr)),
        "test_RMSE": np.sqrt(mean_squared_error(y_test, pte)),
        "train_R2": r2_tr,
        "train_adjR2": adj_r2(r2_tr, len(X_train), p_feat),
        "test_R2": r2_score(y_test, pte),
    })
poly_table = pd.DataFrame(rows).round(4)
print(poly_table.to_string(index=False))
poly_table.to_csv("results/A_poly.csv", index=False)

from sklearn.neighbors import KNeighborsClassifier

y_class = (df["strength"] >= 40).astype(int)
print("\nCLASS PROPORTIONS")
print(y_class.value_counts(normalize=True).round(3))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class)

print("\nKNN SWEEP")
Ks = [1, 3, 5, 7, 15, 25, 51, 101]
rows = []
for K in Ks:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
    m.fit(Xc_train, c_train)
    rows.append({"K": K,
                 "train_acc": m.score(Xc_train, c_train),
                 "test_acc": m.score(Xc_test, c_test)})
knn_table = pd.DataFrame(rows).round(4)
print(knn_table.to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(knn_table["K"], knn_table["train_acc"], "o-", label="train")
ax.plot(knn_table["K"], knn_table["test_acc"], "s-", label="test")
ax.set_xscale("log")
ax.set_xlabel("K")
ax.set_ylabel("accuracy")
ax.legend()
plt.tight_layout()
plt.savefig("results/A_knn_sweep.png", dpi=150)

K_BEST = 7
print("\nSCALER VS NO SCALER, K =", K_BEST)
with_sc = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_BEST))
no_sc = KNeighborsClassifier(n_neighbors=K_BEST)
with_sc.fit(Xc_train, c_train)
no_sc.fit(Xc_train, c_train)
print("with scaler:", round(with_sc.score(Xc_test, c_test), 4))
print("without scaler:", round(no_sc.score(Xc_test, c_test), 4))

print("\nFIVE SPLITS, K =", K_BEST)
accs = []
for rs in range(5):
    a_tr, a_te, b_tr, b_te = train_test_split(
        X, y_class, test_size=0.2, random_state=rs, stratify=y_class)
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_BEST))
    m.fit(a_tr, b_tr)
    acc = m.score(a_te, b_te)
    accs.append(acc)
    print("random_state", rs, "test acc", round(acc, 4))
print("mean", round(np.mean(accs), 4), "std", round(np.std(accs, ddof=1), 4),
      "min", round(min(accs), 4), "max", round(max(accs), 4))

from sklearn.tree import DecisionTreeClassifier, export_text

print("\nTREE SWEEP")
rows = []
for d in [1, 2, 3, 4, 5, 6, 8, None]:
    t = DecisionTreeClassifier(criterion="entropy", max_depth=d,
                               min_samples_leaf=1, random_state=0)
    t.fit(Xc_train, c_train)
    rows.append({"max_depth": str(d),
                 "depth_real": t.get_depth(),
                 "leaves": t.get_n_leaves(),
                 "train_acc": t.score(Xc_train, c_train),
                 "test_acc": t.score(Xc_test, c_test)})
tree_table = pd.DataFrame(rows).round(4)
print(tree_table.to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
xs = [r["depth_real"] for r in rows]
ax.plot(xs, tree_table["train_acc"], "o-", label="train")
ax.plot(xs, tree_table["test_acc"], "s-", label="test")
ax.set_xlabel("tree depth")
ax.set_ylabel("accuracy")
ax.legend()
plt.tight_layout()
plt.savefig("results/A_tree_sweep.png", dpi=150)

tree_top = DecisionTreeClassifier(criterion="entropy", max_depth=4,
                                  random_state=0).fit(Xc_train, c_train)
print("\nTOP TWO LEVELS (depth-4 tree)")
print(export_text(tree_top, feature_names=list(X.columns), max_depth=2))

from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

DEPTH_BEST = 5
knn_best = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_BEST))
knn_best.fit(Xc_train, c_train)
tree_best = DecisionTreeClassifier(criterion="entropy", max_depth=DEPTH_BEST,
                                   random_state=0).fit(Xc_train, c_train)

print("\nMETRICS")
rows = []
for name, mdl in [("KNN_K7", knn_best), ("Tree_depth5", tree_best)]:
    pr = mdl.predict(Xc_test)
    tn, fp, fn, tp = confusion_matrix(c_test, pr).ravel()
    rows.append({"model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                 "accuracy": accuracy_score(c_test, pr),
                 "precision": precision_score(c_test, pr),
                 "recall": recall_score(c_test, pr),
                 "F1": f1_score(c_test, pr)})
metrics = pd.DataFrame(rows).round(4)
print(metrics.to_string(index=False))
metrics.to_csv("results/A_metrics.csv", index=False)

print("\nTHRESHOLDS (KNN)")
proba = knn_best.predict_proba(Xc_test)[:, 1]
rows = []
for t in [0.3, 0.5, 0.7, 0.9]:
    pr = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, pr).ravel()
    rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                 "precision": precision_score(c_test, pr, zero_division=0),
                 "recall": recall_score(c_test, pr)})
print(pd.DataFrame(rows).round(4).to_string(index=False))

from sklearn.inspection import permutation_importance

print("\nIMPORTANCE")
pipe = make_pipeline(StandardScaler(), LinearRegression())
pipe.fit(X_train, y_train)
std_coef = pipe[-1].coef_

pi_knn = permutation_importance(knn_best, Xc_test, c_test, scoring="f1",
                                n_repeats=20, random_state=0)
pi_tree = permutation_importance(tree_best, Xc_test, c_test, scoring="f1",
                                 n_repeats=20, random_state=0)

imp = pd.DataFrame({
    "raw_coef": lin.coef_,
    "std_coef": std_coef,
    "tree_imp": tree_best.feature_importances_,
    "perm_knn": pi_knn.importances_mean,
    "perm_tree": pi_tree.importances_mean,
}, index=X.columns).round(4)
print(imp.to_string())
imp.to_csv("results/A_importance.csv")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col in zip(axes, ["std_coef", "tree_imp", "perm_knn"]):
    imp[col].sort_values().plot.barh(ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig("results/A_importance.png", dpi=150)
