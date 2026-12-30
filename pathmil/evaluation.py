"""Patient-level splits, AUROC with bootstrap intervals, and precision planning."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def patient_folds(y, patients, n_splits=5, seed=0):
    """Stratified folds in which no patient is on both sides."""
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(np.zeros(len(y)), y, patients):
        if set(np.asarray(patients)[tr]) & set(np.asarray(patients)[te]):
            raise RuntimeError("patient leakage")
        yield tr, te


def bootstrap_auc(y, p, n=2000, seed=0, alpha=0.05):
    """AUROC with a percentile interval; rows must be patients. Classes resampled separately."""
    y, p = np.asarray(y), np.asarray(p)
    rng, pos, neg = np.random.default_rng(seed), np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = []
    for _ in range(n):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        draws.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return roc_auc_score(y, p), lo, hi


def hanley_mcneil_se(auc, n_pos, n_neg):
    """Approximate standard error of an AUROC (Hanley and McNeil, 1982)."""
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)
    return float(np.sqrt(var / (n_pos * n_neg)))


def expected_calibration_error(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(y[b == k].mean() - p[b == k].mean()) for k in np.unique(b)))


def threshold_for_sensitivity(y, p, target=0.95):
    """Largest threshold whose sensitivity on (y, p) is at least the target."""
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    k = int(np.ceil(target * len(pos) - 1e-9))
    return float(pos[k - 1])


def sens_spec(y, p, threshold):
    y, hit = np.asarray(y), np.asarray(p) >= threshold
    return float(hit[y == 1].mean()), float((~hit[y == 0]).mean())


def local_threshold_study(y, p, n_local, target=0.95, repeats=200, seed=0):
    """Choose a threshold on n_local patients, test it on all the others, repeat.

    Local patients are drawn stratified by class. Returns arrays (sensitivity, specificity).
    """
    y, p = np.asarray(y), np.asarray(p)
    rng, pos, neg = np.random.default_rng(seed), np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    k = max(1, round(n_local * len(pos) / len(y)))
    if k >= len(pos) or n_local - k >= len(neg):
        raise ValueError("n_local leaves no patients to test on")
    out = []
    for _ in range(repeats):
        loc = np.r_[rng.choice(pos, k, replace=False), rng.choice(neg, n_local - k, replace=False)]
        rest = np.setdiff1d(np.arange(len(y)), loc)
        out.append(sens_spec(y[rest], p[rest], threshold_for_sensitivity(y[loc], p[loc], target)))
    return np.array(out).T
