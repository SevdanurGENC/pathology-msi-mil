"""List and download open-access TCGA colorectal diagnostic slides from the GDC."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd, requests

a = argparse.ArgumentParser(description=__doc__)
a.add_argument("--out", default="data/tcga_slides"); a.add_argument("--limit", type=int, default=5, help="0 = all")
a.add_argument("--list-only", action="store_true"); a = a.parse_args()
eq = lambda f, v: {"op": "in", "content": {"field": f, "value": v}}
r = requests.get("https://api.gdc.cancer.gov/files", timeout=120, params={
    "filters": json.dumps({"op": "and", "content": [
        eq("cases.project.project_id", ["TCGA-COAD", "TCGA-READ"]), eq("data_type", ["Slide Image"]),
        eq("experimental_strategy", ["Diagnostic Slide"]), eq("access", ["open"])]}),
    "fields": "file_id,file_name,file_size,md5sum,cases.submitter_id", "size": 5000})
r.raise_for_status()
t = pd.DataFrame([dict(file_id=h["file_id"], file_name=h["file_name"], size=h["file_size"], md5=h["md5sum"],
                       patient=h["cases"][0]["submitter_id"]) for h in r.json()["data"]["hits"]])
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t.to_csv(out / "slides.csv", index=False)
print(f"{len(t)} slides, {t.patient.nunique()} patients, {t['size'].sum() / 1e9:.0f} GB")
for _, f in ([] if a.list_only else (t if a.limit == 0 else t.head(a.limit)).iterrows()):
    dst = out / f.file_name
    if dst.exists(): continue
    h, tmp = hashlib.md5(), dst.with_suffix(".part")
    with requests.get(f"https://api.gdc.cancer.gov/data/{f.file_id}", stream=True, timeout=600) as d, open(tmp, "wb") as o:
        d.raise_for_status()
        for c in d.iter_content(1 << 20): o.write(c); h.update(c)
    if h.hexdigest() != f.md5: tmp.unlink(); raise SystemExit(f"checksum mismatch: {f.file_name}")
    tmp.rename(dst); print("saved", dst)
