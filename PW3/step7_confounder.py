import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("chemicals_cancer.csv")

print("Correlation matrix (Pearson):")
print(df.corr().round(3))

print()
bands = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
rows = []
for lo, hi in bands:
    sub = df[(df["pollution_index"] > lo) & (df["pollution_index"] <= hi)]
    rb, _ = stats.pearsonr(sub["benzene"], sub["malignancy"])
    rc, _ = stats.pearsonr(sub["cadmium"], sub["malignancy"])
    rows.append((lo, hi, len(sub), rb, rc))
    print("pollution", lo, "-", hi, " n =", len(sub),
          " benzene r =", round(rb, 3), " cadmium r =", round(rc, 3))

narrow = df[(df["pollution_index"] > 40) & (df["pollution_index"] < 60)]
rb, pb = stats.pearsonr(narrow["benzene"], narrow["malignancy"])
rc, pc = stats.pearsonr(narrow["cadmium"], narrow["malignancy"])
print()
print("Narrow band 40-60, n =", len(narrow))
print("  benzene r =", round(rb, 3), "p =", pb)
print("  cadmium r =", round(rc, 3), "p =", pc)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, col in zip(axes, ["benzene", "cadmium"]):
    ax.scatter(narrow[col], narrow["malignancy"], alpha=0.5, s=14)
    r, _ = stats.pearsonr(narrow[col], narrow["malignancy"])
    ax.set_xlabel(col)
    ax.set_ylabel("malignancy")
    ax.set_title(col + ", pollution 40-60 (r = " + format(r, ".2f") + ")")
plt.tight_layout()
plt.savefig("confounder_check.png", dpi=150)
print("Saved confounder_check.png")
