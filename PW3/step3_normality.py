import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("heart.csv")
cols = ["age", "chol", "trestbps", "thalach"]

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, col in zip(axes.ravel(), cols):
    stat, p = stats.shapiro(df[col])
    print(col, "Shapiro W =", round(stat, 4), "p =", p)
    stats.probplot(df[col], dist="norm", plot=ax)
    ax.set_title(col + " (p = " + format(p, ".2g") + ")")

plt.tight_layout()
plt.savefig("qqplots.png", dpi=150)
print("Saved qqplots.png")
