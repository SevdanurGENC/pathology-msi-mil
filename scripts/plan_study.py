"""Planning numbers: cohort precision, local-threshold simulation and GPU budget. No image data."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from pathmil import evaluation as ev

# Published label counts (positives, negatives); sources in the README.
COHORTS = {"TCGA colorectal": (61, 368), "CPTAC-COAD": (24, 81), "SurGen": (79, 745)}
print("Expected 95 % half-width of AUROC (Hanley-McNeil)")
for n, (a, b) in COHORTS.items():
    print(f"  {n:16s} {a:3d} MSI / {b:3d} MSS   " + "   ".join(
        f"AUC {v}: +/-{1.96 * ev.hanley_mcneil_se(v, a, b):.3f}" for v in (.80, .85, .90)))

# Binormal scores with AUROC 0.85 in a hospital with SurGen's size and MSI rate.
rng, auc = np.random.default_rng(0), .85
sep, sizes, res = np.sqrt(2) * norm.ppf(auc), (50, 100, 150, 200, 300, 400), []
print(f"\nThreshold set on n local patients for 95 % sensitivity (simulated, AUROC {auc})")
for n in sizes:
    s, c = [], []
    for k in range(100):
        y = np.r_[np.ones(79), np.zeros(745)]; p = rng.normal(size=824) + sep * y
        a, b = ev.local_threshold_study(y, p, n, repeats=20, seed=k); s += [*a]; c += [*b]
    res.append((*np.quantile(s, [.05, .5, .95]), np.median(c)))
    print(f"  n={n:3d} (about {round(n * 79 / 824):2d} MSI): sensitivity median {res[-1][1]:.2f}, "
          f"5th percentile {res[-1][0]:.2f}; specificity median {res[-1][3]:.2f}")
r = np.array(res); fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.fill_between(sizes, r[:, 0], r[:, 2], alpha=.25, color="#2f6f8f", lw=0, label="5th to 95th percentile")
ax.plot(sizes, r[:, 1], "o-", color="#2f6f8f", label="median")
ax.axhline(.95, ls="--", lw=1, color="gray"); ax.text(50, .958, "target 0.95", ha="left", fontsize=8, color="gray")
ax.set(xlabel="Local patients used to set the threshold", ylabel="Sensitivity in remaining patients", ylim=(.4, 1.02))
ax.set_title("Simulation: few local patients give an unreliable threshold", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
Path("figures").mkdir(exist_ok=True); fig.savefig("figures/local_threshold.png", dpi=180, bbox_inches="tight")

slides, tiles, encoders = 459 + 165 + 220 + 1020, 8000, 5
passes = 4 + .25  # 20x under four colour conditions, plus one 10x pass with a quarter of the tiles
total = slides * tiles * passes * encoders
print(f"\nExtraction: {slides} slides x {tiles} tiles (assumed) x {passes} x {encoders} encoders = {total / 1e6:.0f} M tiles")
for v in (50, 64, 100, 200, 400):  # 64 was measured, see the README
    g = total / v / 3600
    print(f"  {v:3d} tiles/s per GPU: {g:5.0f} GPU h = {g / 4:4.0f} node h at 4 GPUs per node")
