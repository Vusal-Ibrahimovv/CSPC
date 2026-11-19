import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("heart.csv")

rho, p_s = stats.spearmanr(df["age"], df["thalach"])
r, p_p = stats.pearsonr(df["age"], df["thalach"])
print("Spearman rho =", round(rho, 3), "p =", p_s)
print("Pearson r =", round(r, 3), "p =", p_p)

plt.figure(figsize=(6, 5))
plt.scatter(df["age"], df["thalach"], alpha=0.6)
plt.xlabel("age")
plt.ylabel("thalach")
plt.title("age vs thalach (Spearman rho = " + format(rho, ".2f") + ")")
plt.tight_layout()
plt.savefig("age_thalach.png", dpi=150)
print("Saved age_thalach.png")
