"""MSI labels for TCGA colorectal patients from cBioPortal (MANTIS and MSIsensor scores).

Cut-offs: MANTIS > 0.4 and MSIsensor >= 10. Patients on whom the two disagree are written to a
separate file and left out of the main label set; report results with and without them.
"""
import argparse
from pathlib import Path
import pandas as pd, requests


def label(mantis, sensor):
    """1 = MSI-H, 0 = MSS, None = the scores disagree or one is missing."""
    if pd.isna(mantis) or pd.isna(sensor): return None
    a, b = mantis > .4, sensor >= 10
    return int(a) if a == b else None


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--slides", default="data/tcga_slides/slides.csv"); a.add_argument("--out", default="data/tcga_labels.csv")
    a = a.parse_args()
    r = requests.get("https://www.cbioportal.org/api/studies/coadread_tcga_pan_can_atlas_2018/clinical-data",
                     params=dict(clinicalDataType="SAMPLE", pageSize=100000), timeout=120)
    r.raise_for_status()
    d = pd.DataFrame(r.json()); d = d[d.clinicalAttributeId.isin(["MSI_SCORE_MANTIS", "MSI_SENSOR_SCORE"])]
    w = d.assign(value=pd.to_numeric(d.value, errors="coerce")).pivot_table(
        index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    w["label"] = [label(m, s) for m, s in zip(w.MSI_SCORE_MANTIS, w.MSI_SENSOR_SCORE)]
    s = pd.read_csv(a.slides); s["slide"] = s.file_name.map(lambda f: Path(f).stem)
    t = s.merge(w, left_on="patient", right_index=True)
    ok = t[t.label.notna()].astype({"label": int})
    ok[["slide", "patient", "label"]].to_csv(a.out, index=False)
    t[t.label.isna()].to_csv(Path(a.out).with_suffix(".unclear.csv"), index=False)
    print(ok.groupby("patient").label.first().value_counts().rename({0: "MSS", 1: "MSI-H"}))
