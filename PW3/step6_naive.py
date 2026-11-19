import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("chemicals_cancer.csv")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, col in zip(axes, ["benzene", "cadmium"]):
    r, p_r = stats.pearsonr(df[col], df["malignancy"])
    rho, p_s = stats.spearmanr(df[col], df["malignancy"])
    print(col, "vs malignancy")
    print("  Pearson r =", round(r, 3), "p =", p_r)
    print("  Spearman rho =", round(rho, 3), "p =", p_s)
    ax.scatter(df[col], df["malignancy"], alpha=0.4, s=12)
    ax.set_xlabel(col)
    ax.set_ylabel("malignancy")
    ax.set_title(col + " (r = " + format(r, ".2f") + ")")

plt.tight_layout()
plt.savefig("naive_chemicals.png", dpi=150)
print("Saved naive_chemicals.png")
