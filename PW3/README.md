# PW3: Data, Distributions, Testing, and Causation

Data: Heart Disease (Cleveland), Kaggle / UCI Machine Learning Repository (303 patients). chemicals_cancer.csv is a synthetic dataset (1000 patients).

## Session 1

### Distributions (distributions.png)
- age: roughly bell-shaped, centered around 55-58, slightly skewed left (skewness -0.21), several local peaks.
- chol: one peak near 200-250, long right tail, outliers near 400 and 560 (skewness 1.14).
- trestbps: most values between 110 and 150, right tail up to 200 (skewness 0.71). Bars alternate high and low because values are rounded.
- thalach: peak near 150-165, long left tail down to 71 (skewness -0.54).

### Normality (Shapiro-Wilk + QQ plots, qqplots.png)
| Variable | Shapiro p | Skewness | Verdict |
|---|---|---|---|
| age | 0.006 | -0.21 | approximately normal (W = 0.987, small deviation), formally rejected |
| chol | 5.9e-09 | 1.14 | not normal (right tail, outliers) |
| trestbps | 1.8e-06 | 0.71 | not normal (right tail) |
| thalach | 7.0e-05 | -0.54 | not normal (left tail) |

Shapiro-Wilk is very sensitive with n = 303, so I also used skewness and the plots. Since thalach is not normal, I used non-parametric methods in Session 2.

## Session 2

### Heart rate: disease vs healthy (thalach_groups.png)
Because thalach is not normal, I used the Mann-Whitney U test. U = 5806.5, p = 1.9e-13, so the groups differ significantly. Mean thalach: disease (n = 139) 139.3 +/- 1.9 bpm, healthy (n = 164) 158.4 +/- 1.5 bpm (uncertainty = standard error of the mean). Patients with heart disease reach a maximum heart rate about 19 bpm lower. The error bars are far apart and do not overlap, which agrees with the test.

### age vs thalach (age_thalach.png)
Spearman rho = -0.39, p = 1.5e-12 (Pearson r = -0.39 as well). Maximum heart rate decreases with age; the relationship is moderate, with a lot of scatter around the trend.

### Chemicals mystery
Naive analysis (naive_chemicals.png): benzene vs malignancy r = 0.385, cadmium vs malignancy r = 0.88. Taken at face value, cadmium looks like the cause.

Look again (confounder_check.png): pollution_index is almost perfectly correlated with cadmium (r = 0.98) and strongly with malignancy (r = 0.90), but not with benzene (r = 0.05). I split patients into 5 pollution bands and recomputed the correlations inside each band. Cadmium vs malignancy dropped from 0.88 to 0.18-0.32. Benzene vs malignancy did not drop, it rose from 0.385 to 0.67-0.76 in every band. In the narrow band 40-60 (n = 199): benzene r = 0.70, cadmium r = 0.32.

Conclusion: benzene is the real driver of malignancy. Cadmium only looked guilty because it tracks the pollution level, which affects malignancy. Benzene is independent of pollution, so its association survives when pollution is held fixed. Caveat: this is observational data, so the analysis is consistent with causation but does not prove it by itself.
