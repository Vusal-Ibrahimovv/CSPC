import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("heart.csv")
print(df["target"].value_counts())

sick = df.loc[df["target"] == 1, "thalach"]
healthy = df.loc[df["target"] == 0, "thalach"]

u, p = stats.mannwhitneyu(sick, healthy, alternative="two-sided")
print("Mann-Whitney U =", u, "p =", p)

means = [sick.mean(), healthy.mean()]
sems = [stats.sem(sick), stats.sem(healthy)]
print("disease: n =", len(sick), "mean =", round(means[0], 2), "SEM =", round(sems[0], 2))
print("healthy: n =", len(healthy), "mean =", round(means[1], 2), "SEM =", round(sems[1], 2))

plt.figure(figsize=(5, 5))
plt.errorbar(["disease", "healthy"], means, yerr=sems, fmt="o", capsize=8, markersize=8)
plt.ylabel("mean thalach (bpm)")
plt.title("Mean max heart rate, error bars = SEM")
plt.xlim(-0.5, 1.5)
plt.tight_layout()
plt.savefig("thalach_groups.png", dpi=150)
print("Saved thalach_groups.png")
