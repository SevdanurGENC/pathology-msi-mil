"""Extract features for every slide in a folder. Finished slides are skipped, so jobs can resume.

For several GPUs start one process per GPU with --shard i --shards n.
"""
import argparse, csv
from pathlib import Path
import torch
from pathmil.features import ENCODERS, extract, load_encoder

a = argparse.ArgumentParser(description=__doc__)
a.add_argument("slides"); a.add_argument("out"); a.add_argument("--encoder", choices=ENCODERS, required=True)
a.add_argument("--mpp", type=float, default=.5); a.add_argument("--default-mpp", type=float)
a.add_argument("--batch", type=int, default=256); a.add_argument("--workers", type=int, default=8)
a.add_argument("--shard", type=int, default=0); a.add_argument("--shards", type=int, default=1)
a.add_argument("--random-weights", action="store_true", help="smoke test without downloading weights")
a = a.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, tf = load_encoder(a.encoder, pretrained=not a.random_weights)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in Path(a.slides).rglob("*") if p.suffix.lower() in {".svs", ".tif", ".tiff", ".czi", ".ndpi"})
failed = 0
with open(out / f"speed_{a.shard}.csv", "a", newline="") as log:
    for p in files[a.shard::a.shards]:
        dst = out / f"{p.stem}.h5"
        if dst.exists(): continue
        tmp = dst.with_suffix(".part")
        try:
            n, s = extract(p, model, tf, tmp, a.batch, a.workers, dev, target_mpp=a.mpp, default_mpp=a.default_mpp)
        except Exception as e:
            failed += 1; print(f"FAILED {p.name}: {e}"); continue
        tmp.rename(dst); csv.writer(log).writerow([p.stem, n, f"{s:.2f}"]); log.flush()
        print(f"{p.name}: {n} tiles, {n / s:.0f} tiles/s")
if failed: raise SystemExit(f"{failed} slide(s) failed")
