"""Patient-level cross-validation, then a frozen test on an external cohort.

Label files are CSV with columns slide, patient, label (1 = MSI-H). Features are <slide>.h5.
The decision threshold is set on development out-of-fold predictions and applied unchanged.
"""
import argparse, json
from pathlib import Path
import h5py, numpy as np, pandas as pd, torch
from pathmil import evaluation as ev, mil


def load(folder, labels):
    t = pd.read_csv(labels, dtype={"slide": str, "patient": str})
    if (t.groupby("patient").label.nunique() > 1).any():
        raise SystemExit("a patient has two different labels")
    feats = []
    for s in t.slide:
        with h5py.File(Path(folder) / f"{s}.h5") as f:
            feats.append(f["features"][:].astype(np.float32))
    bags, ids = mil.patient_bags(feats, t.patient)
    return bags, t.groupby("patient").label.first().loc[ids].to_numpy(), np.array(ids)


def report(y, p, thr):
    sens, spec = ev.sens_spec(y, p, thr)
    return dict(patients=len(y), positives=int(y.sum()), auroc=ev.bootstrap_auc(y, p),
                ece=ev.expected_calibration_error(y, p), threshold=thr, sensitivity=sens, specificity=spec)


a = argparse.ArgumentParser(description=__doc__)
for n in ("--dev", "--dev-labels", "--out"): a.add_argument(n, required=True)
for n in ("--ext", "--ext-labels"): a.add_argument(n)
a.add_argument("--pooling", default="attention", choices=["attention", "mean"])
a.add_argument("--folds", type=int, default=5); a.add_argument("--seeds", type=int, default=5)
a.add_argument("--epochs", type=int, default=20); a.add_argument("--sensitivity", type=float, default=.95)
a = a.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

bags, y, ids = load(a.dev, a.dev_labels)
ext = load(a.ext, a.ext_labels) if a.ext else None
if ext and set(ids) & set(ext[2]):
    raise SystemExit("development and external cohorts share patients")
oof, ext_p = np.zeros(len(y)), []
for seed in range(a.seeds):
    for tr, te in ev.patient_folds(y, ids, a.folds, seed):
        m = mil.fit([bags[i] for i in tr], y[tr], a.epochs, seed=seed, pooling=a.pooling, device=dev)
        oof[te] += mil.predict(m, [bags[i] for i in te]) / a.seeds
        if ext: ext_p.append(mil.predict(m, ext[0]))
thr = ev.threshold_for_sensitivity(y, oof, a.sensitivity)
res = dict(settings=vars(a), development=report(y, oof, thr))
if ext:
    p = np.mean(ext_p, 0)
    res["external"] = report(ext[1], p, thr)
    res["local_threshold"] = {}
    for n in (25, 50, 100, 200, 400):
        try: s, c = ev.local_threshold_study(ext[1], p, n, a.sensitivity)
        except ValueError: continue
        res["local_threshold"][n] = dict(sensitivity_p5_p50=np.quantile(s, [.05, .5]).tolist(),
                                         specificity_p50=float(np.median(c)))
Path(a.out).write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
