# CSPC - Computer Science for Physics and Chemistry
My coursework repository. Each practical is under PW<n>/Lab <X>/.

## Setup
Create the environment for a given lab:

    conda env create -f PW<n>/Lab\ <X>/environment.yml
    conda activate cspc

---

## PW1 - Lab A: Reproducible Foundations

**What I built:**
- Repository CSPC with Git and GitHub, a conda environment, a radioactive decay simulation, pytest tests and a speed comparison.

**Speed comparison (loop vs NumPy):**
- loop : 2.9477 s
- numpy : 0.000395 s
- speed-up: 7460 x faster

**Tests:** all passing? yes

**Conclusion:**
- In this lab I built my CSPC repository, set up a conda environment, wrote tests with pytest and pushed everything to GitHub. The NumPy simulation was about 7460 times faster than the pure-Python loop (0.000395 s vs 2.9477 s).
- The hardest part was the first push: it failed because I had accidentally committed the 188 MB Miniconda installer (GitHub's limit is 100 MB), and my remote URL was also wrong. I removed the file from the history and fixed the URL.
- I learned that GitHub needs a personal access token instead of a password, that .gitignore and `git status` should be checked before `git add .`, and that vectorised code is much faster than loops.


Branch and merge practised in Lab A.


## PW1 --- Lab B: Data, Plotting, and Automation

**Data comparison:**
The observed decay data from `decay_observed.csv` matches the analytical exponential decay law: N(t) = N0 * e^(-0.3 * t).

**Automation with Snakemake:**
The Snakemake rule automates generating `figure.png` from `decay_observed.csv` using `plot.py`.



## PW2 --- Lab A: Motion from Tracking Data

**Results:**
- **Mean acceleration:** -8.58 m/s² (shows the object is falling under gravity).
- **Standard deviation:** 28.72 m/s² (shows the acceleration jumps around a lot).
- **Why acceleration is noisy:** Finding derivatives compares nearby points, which makes tiny errors in position look huge in acceleration.
- **Integration recovery:** Integrating adds values together, which cancels out random errors. It restored the position with less than 0.8 m difference.



## PW2 --- Lab B: Optimization in Chemistry

**Results:**
- **Optimization Methods (Part 2):**
  - For the simple function f(x), all three methods (Gradient Descent, Newton, SLSQP) easily found the minimum at x = 3.
  - For the harder function g(x), the starting point x0 made a big difference. Starting at x0 = 0 got Newton method stuck on a local maximum, but starting at x0 = 2 gave the correct minimum. SLSQP worked well in both cases.
- **Reaction Kinetics (Part 3):**
  - Found the rate constant k around 0.25 1/s.
- **Chemical Equilibrium (Part 4):**
  - Both Newton and SLSQP showed that the reaction reached equilibrium at x around 0.78 (or 0.66 depending on K), where H2 and I2 form HI.
- **Titration (Part 5):**
  - Found the equivalence point at V around 50 mL, which matches the highest peak on the pH slope graph.


## PW3 --- Data, Distributions, Testing, and Causation

Full report, scripts and plots: [PW3/README.md](PW3/README.md)

**Data:** Heart Disease (Cleveland), Kaggle / UCI (303 patients), and a synthetic chemicals_cancer.csv (1000 patients).

**Results:**
- **Normality (Part 1):** Shapiro-Wilk rejects normality for all four variables (age p = 0.006, chol 5.9e-09, trestbps 1.8e-06, thalach 7.0e-05). age is only slightly off (approximately normal), chol, trestbps and thalach are clearly skewed. So I used non-parametric methods.
- **Heart rate (Part 2):** Mann-Whitney U test, p = 1.9e-13. Patients with disease reach a lower max heart rate: 139.3 +/- 1.9 bpm vs 158.4 +/- 1.5 bpm for healthy (mean +/- standard error).
- **Age vs heart rate:** Spearman rho = -0.39, max heart rate decreases with age.
- **Chemicals (Part 3):** At first cadmium looked like the cause (r = 0.88 vs 0.39 for benzene). But cadmium is almost the same as pollution_index (r = 0.98). When patients with similar pollution are compared, the cadmium link drops (r = 0.18-0.32) and the benzene link stays strong (r = 0.67-0.76).
- **Conclusion:** Benzene is the real cause of malignancy. Cadmium only looked guilty because it follows the pollution level, which is a confounding variable.



## PW4 --- Machine Learning: Supervised and Unsupervised

Full report, scripts and plots: [PW4/README.md](PW4/README.md)

**Results:**
- **Concrete regression:** linear test R2 = 0.58, polynomial degree 3 test R2 = 0.88, degree 4 overfits (R2 = -4.2).
- **Classification (>= 40 MPa):** KNN K=7 test accuracy 0.84, tree depth 5 0.85; threshold 0.9 chosen to avoid false approvals.
- **Importance:** cement and age are the most important inputs.
- **Wine:** PCA on raw data is dominated by proline; after scaling, K-Means (k=3) agrees 96.6% with the true cultivars.
- **Snakemake:** one command, `snakemake --cores 1`, reproduces everything.
