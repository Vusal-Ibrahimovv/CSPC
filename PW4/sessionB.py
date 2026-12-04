import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

os.makedirs("results", exist_ok=True)

wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target

print(wine.DESCR[:1500])
print(X.describe().round(2).T[["mean", "std", "min", "max"]])

print("\nPCA RAW")
pca_raw = PCA().fit(X)
print("explained variance ratio:", pca_raw.explained_variance_ratio_[:3].round(4))
print(pd.Series(pca_raw.components_[0], index=X.columns)
      .sort_values(key=abs, ascending=False).round(4))

print("\nPCA SCALED")
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("check mean/std:", Z.mean(axis=0).round(6).max(), Z.std(axis=0).round(6).min())
pca = PCA().fit(Z)
ratio = pca.explained_variance_ratio_
cum = np.cumsum(ratio)
print(pd.DataFrame({"ratio": ratio, "cumulative": cum},
                   index=["PC" + str(i + 1) for i in range(len(ratio))]).round(4))
print("components for 90%:", int(np.argmax(cum >= 0.9)) + 1)
print("PC1+PC2:", round(cum[1], 4))

load = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
print("\nPC1 loadings sorted")
print(load["PC1"].sort_values().round(3))
print("\nPC2 loadings sorted")
print(load["PC2"].sort_values().round(3))

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(1, 14), ratio)
ax.plot(range(1, 14), cum, "o-", color="black")
ax.axhline(0.9, color="red", linestyle="--")
ax.set_xlabel("component")
ax.set_ylabel("explained variance ratio")
plt.tight_layout()
plt.savefig("results/B_scree.png", dpi=150)

scores = pca.transform(Z)
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(scores[:, 0], scores[:, 1], s=14, color="tab:blue")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
plt.tight_layout()
plt.savefig("results/B_pca_plain.png", dpi=150)

from sklearn.cluster import KMeans

print("\nKMEANS (a): n_init=1, k=3")
for rs in range(8):
    k1 = KMeans(n_clusters=3, init="k-means++", n_init=1, random_state=rs).fit(Z)
    print("random_state", rs, "inertia", round(k1.inertia_, 3))

print("\nKMEANS (b): inertia vs k")
ks = list(range(1, 11))
inertias = []
for k in ks:
    kk = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=0).fit(Z)
    inertias.append(kk.inertia_)
    print("k", k, "inertia", round(kk.inertia_, 2))

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ks, inertias, "o-")
ax.set_xlabel("k")
ax.set_ylabel("inertia")
plt.tight_layout()
plt.savefig("results/B_elbow.png", dpi=150)

K_CHOSEN = 3
km = KMeans(n_clusters=K_CHOSEN, init="k-means++", n_init=10,
            max_iter=300, random_state=0).fit(Z)
print("\nCLUSTER SIZES:", np.bincount(km.labels_))
centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_),
                       columns=X.columns)
print(centers.round(2).T)

fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(scores[:, 0], scores[:, 1], c=km.labels_, s=14, cmap="viridis")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
plt.tight_layout()
plt.savefig("results/B_pca_clusters.png", dpi=150)

print("\nREVEAL")
def agreement(labels):
    table = pd.crosstab(cultivar, labels)
    return table, table.max(axis=0).sum() / len(cultivar)

t_i, a_i = agreement(km.labels_)
km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(X)
t_ii, a_ii = agreement(km_raw.labels_)
km_pc = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(scores[:, :2])
t_iii, a_iii = agreement(km_pc.labels_)

print("(i) scaled\n", t_i)
print("(ii) raw\n", t_ii)
print("(iii) PC1-PC2 of scaled\n", t_iii)

agr = pd.DataFrame({
    "version": ["scaled", "raw", "PC1_PC2_scaled"],
    "agreement": [a_i, a_ii, a_iii]}).round(4)
print(agr.to_string(index=False))
agr.to_csv("results/B_agreement.csv", index=False)
