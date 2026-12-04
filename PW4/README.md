# PW4: Machine Learning, Supervised and Unsupervised

Reproduce everything with one command: `snakemake --cores 1`

Data: Concrete Compressive Strength (Yeh, 1998, UCI, 1030 tests); Wine (Forina et al., UCI, via sklearn load_wine, 178 wines).

## Session A: Concrete strength

### A1 Variables
cement, slag, ash, water, superplastic, coarse_agg, fine_agg: kg/m3. age: days. strength (target): MPa.

### A2 Cleaning
25 duplicate rows and 0 missing values; after cleaning 1005 rows. A duplicated row can land in both train and test, so the model has seen the test row during training and the test score is too optimistic (data leakage). Scales differ a lot: coarse_agg (~974) and fine_agg (~773) are in the hundreds, superplastic (~6) is small, age goes up to 365, so scaling is needed for KNN and polynomials. Strength grows roughly linearly with cement (with large scatter) and with age grows quickly at first, then slows down (like a logarithm).

### A3 Split
80/20, random_state=42: train 804, test 201.

### A4 Linear regression
strength = -23.39 + 0.1167 cement + 0.0981 slag + 0.0846 ash - 0.1314 water + 0.3315 superplastic + 0.0155 coarse_agg + 0.0207 fine_agg + 0.1106 age (MPa per kg/m3 for ingredients, MPa per day for age).

| train RMSE | test RMSE | test MAE | train R2 | train adj R2 | test R2 |
|---|---|---|---|---|---|
| 10.00 | 11.19 | 8.90 | 0.610 | 0.606 | 0.580 |

Train and test are close, so the model is underfitted rather than overfitted. Residuals vs age (log axis) show a curved, systematic pattern: the model misses the nonlinear (logarithmic) growth of strength with age. A systematic pattern in residuals means the model structure is wrong, not just noisy.

### A5 Polynomial regression
| degree | p | train RMSE | test RMSE | train R2 | train adj R2 | test R2 |
|---|---|---|---|---|---|---|
| 1 | 8 | 10.00 | 11.19 | 0.610 | 0.606 | 0.581 |
| 2 | 44 | 6.99 | 8.31 | 0.810 | 0.798 | 0.769 |
| 3 | 164 | 4.40 | 5.95 | 0.925 | 0.905 | 0.881 |
| 4 | 494 | 2.33 | 39.41 | 0.979 | 0.945 | -4.206 |

I choose degree 3: the best test RMSE with a moderate train/test gap. At degree 4 there are 494 features for 804 training rows, the model memorises the training data (train RMSE 2.3) and fails on the test set (R2 = -4.2, worse than predicting the mean). Adjusted R2 does not protect from this: it is highest (0.945) at degree 4. Only the held-out test set reveals overfitting.

### A6 Classification (strength >= 40 MPa; 36% positive)
KNN sweep (scaled):

| K | train acc | test acc |
|---|---|---|
| 1 | 0.9975 | 0.8308 |
| 3 | 0.9341 | 0.8010 |
| 5 | 0.9067 | 0.8159 |
| 7 | 0.8930 | 0.8358 |
| 15 | 0.8483 | 0.8259 |
| 25 | 0.8408 | 0.8060 |
| 51 | 0.8047 | 0.7811 |
| 101 | 0.7575 | 0.7363 |

K=1 overfits, K>=51 underfits; I choose K=7. With scaler 0.836, without 0.821. Five splits (random_state 0-4): 0.801, 0.851, 0.821, 0.836, 0.806, mean 0.823, std 0.021. The scaler effect (1.5 points) and the differences between K=5, 7, 15 are within this spread, so they are not meaningful; only K=1 and K>=51 are clearly worse.

Decision tree (entropy):

| max_depth | leaves | train acc | test acc |
|---|---|---|---|
| 1 | 2 | 0.7550 | 0.7015 |
| 2 | 4 | 0.7550 | 0.7015 |
| 3 | 8 | 0.8396 | 0.7960 |
| 4 | 16 | 0.8694 | 0.8259 |
| 5 | 26 | 0.8893 | 0.8458 |
| 6 | 38 | 0.9303 | 0.8408 |
| 8 | 61 | 0.9726 | 0.8557 |
| None (11) | 80 | 0.9975 | 0.8806 |

The train/test gap grows with depth (about 4 points at depth 3-5, 12 points for the full tree). I choose depth 5 (26 leaves): readable and not overfitted; the full tree gains about 3.5 points on this split but has 80 leaves and cannot be read. Root question: age <= 42 days. This makes physical sense: young concrete has not finished hydration; next splits are cement, water, superplastic, as in concrete engineering.

### A7 Metrics
| model | TP | FP | FN | TN | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| KNN K=7 | 54 | 15 | 18 | 114 | 0.836 | 0.783 | 0.750 | 0.766 |
| Tree depth 5 | 58 | 17 | 14 | 112 | 0.846 | 0.773 | 0.806 | 0.789 |

The dangerous mistake is FP (model says the concrete reaches 40 MPa but it does not), controlled by precision. Thresholds for KNN:

| threshold | TP | FP | FN | TN | precision | recall |
|---|---|---|---|---|---|---|
| 0.3 | 61 | 23 | 11 | 106 | 0.726 | 0.847 |
| 0.5 | 54 | 15 | 18 | 114 | 0.783 | 0.750 |
| 0.7 | 39 | 11 | 33 | 118 | 0.780 | 0.542 |
| 0.9 | 18 | 1 | 54 | 128 | 0.947 | 0.250 |

Chosen threshold: 0.9 (only 1 false "OK" among 19 approvals). Price: recall falls to 0.25, so most good concrete is rejected (more retests and cost).

### A8 Feature importance
| feature | raw coef | std coef | tree imp | perm KNN | perm tree |
|---|---|---|---|---|---|
| cement | 0.1167 | 12.12 | 0.2525 | 0.1646 | 0.1698 |
| slag | 0.0981 | 8.44 | 0.0363 | 0.0552 | 0.0085 |
| ash | 0.0846 | 5.44 | 0.0374 | 0.0159 | 0.0000 |
| water | -0.1314 | -2.83 | 0.0952 | 0.0680 | 0.0119 |
| superplastic | 0.3315 | 1.97 | 0.1645 | 0.0663 | 0.1881 |
| coarse_agg | 0.0155 | 1.20 | 0.0109 | 0.0384 | 0.0017 |
| fine_agg | 0.0206 | 1.67 | 0.0905 | 0.0808 | 0.0720 |
| age | 0.1106 | 6.89 | 0.3126 | 0.1757 | 0.1648 |

Raw coefficients have different units, so superplastic looks largest (0.33) but has a small spread; after standardisation cement, slag and age lead. All methods agree that cement and age are the top inputs; the third differs (slag, superplastic or fine_agg). This is consistent with engineers: age and cement matter, and water is negative; the water/cement ratio is spread over several columns, and water and superplastic are linked (superplasticizer allows less water). High importance does not mean that changing an ingredient would change strength: importance reflects correlations used by the model (as cadmium in PW3), causation needs a controlled experiment.

Figures: results/A_*.png.

## Session B: Wine

### B1
UCI Wine data (Forina et al.): 178 wines from one region of Italy, 3 cultivars, 13 chemical measurements. Largest range and std: proline (278-1680, std 315) and magnesium (std 14.3). Smallest: nonflavanoid_phenols (std 0.12), hue (0.23), ash (0.27).

### B2 PCA on raw data
PC1 carries 99.8% of the variance with loading 0.9998 on proline. PCA does not rescale, and proline has by far the largest variance (B1). So this PC1 is just proline, an artefact of units, not the main chemical difference.

### B3 PCA on scaled data
PC1 36.2%, PC2 19.2% (PC1-PC2 plane: 55.4%); 8 components are needed for 90% (see results/B_scree.png). PC1: positive = flavanoids, total phenols, OD280, proanthocyanins, hue (phenol-rich wines); negative = nonflavanoid phenols, malic acid, alcalinity of ash. PC2: positive = colour intensity, alcohol, proline, ash, magnesium (strong, deeply coloured wines); negative = hue, OD280. By eye on the single-colour PC1-PC2 scatter: three groups.

### B4 K-Means
(a) With n_init=1 the inertia varies (1277.9 to 1282.5) because random starting centres lead to different local minima; n_init=10 runs 10 times and keeps the lowest inertia. (b) Inertia: k=1 2314, k=2 1659, k=3 1278, k=4 1181, k=5 1110 ... k=10 865. The elbow is at k=3. Inertia always decreases with k (it is 0 when every wine is its own cluster), so minimising it is meaningless.

### B5 Clusters (sizes 65 / 51 / 62)
- Cluster 0: light wines, low alcohol (12.25), pale (colour 2.97), low proline (510).
- Cluster 1: dark (colour 7.23, hue 0.69), high malic acid (3.31), few flavanoids (0.82), phenol-poor.
- Cluster 2: strong wines, high alcohol (13.68) and proline (1100), rich in flavanoids (3.00) and phenols (2.85).

### B6 Reveal
| K-Means version (k=3) | agreement |
|---|---|
| scaled | 0.966 |
| raw | 0.702 |
| PC1-PC2 of scaled | 0.966 |

Raw is worse because proline dominates the distances (B2), so wines are split almost by one feature. PC1-PC2 equals scaled because the cultivar structure lies in the first two components; the other directions are mostly noise. K-Means never saw the cultivars yet recovers them with 96.6% agreement: the three grape varieties are chemically clearly different.

### B7 Snakemake
One command: `snakemake --cores 1`.
1. `snakemake -n` (with all files present): "Nothing to be done".
2. After deleting data/ and results/: fetch, session_a, session_b and all ran (fetch before session_a, because session_a needs data/concrete.csv; folders were created automatically).
3. Running again: "Nothing to be done (all requested files are present and up to date)", since outputs exist and are newer than their inputs.
4. After changing K_BEST in sessionA.py: only session_a (reason: updated input sessionA.py) and all reran. fetch did not rerun because it has no inputs and data/concrete.csv exists; session_b did not rerun because sessionB.py did not change.