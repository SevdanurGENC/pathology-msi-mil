# pathology-msi-mil

**Does a molecular test read from pathology slides stay usable in a new hospital?**

Prepared for a EuroHPC JU Development Access application. The code predicts microsatellite instability (MSI) in colorectal cancer from H&E whole-slide images, then measures what breaks when the model moves to another cohort: ranking (AUROC), calibration, and above all the decision threshold.

## Status

No MSI prediction on real patients yet. Code is tested on synthetic slides and features. The label script has not been run against the live service.

First check on real data (Kaggle, 30 December 2026):

- The GDC listed 625 diagnostic slides, 363 GB in total.
- One slide (TCGA-AA-3664, 458 MB, 0.233 µm per pixel) was tiled into 5,292 tissue tiles.
- Reading 2,000 of its tiles and passing them through a ViT-L/16 with random weights ran at 64 tiles per second on one Tesla T4 with 4 CPU cores. It is not known yet whether the CPU or the GPU set the limit.
- One SurGen slide (SR1482_40X_HE_T266_01, 160 MB) opened with pylibCZIrw in a separate script. It downloaded at 0.9 MB/s over one HTTP stream and read at 16 tiles per second in one process. The package's own CZI reader has been tested on synthetic files only.
- The smallest TCGA slide had no resolution metadata. Such slides stop with an error unless `--default-mpp` is given.

## Why the threshold

[Earlier work](https://www.mdpi.com/2073-431X/15/9/626) trained nine frozen encoders on TCGA and tested them on CPTAC-COAD. Ranking carried over (CONCH attention-MIL, AUROC 0.880), but the threshold set in development gave a specificity of 0.000 there. With 24 MSI-H patients in that cohort, the authors call the estimates unstable. This project adds a larger external cohort and asks how many local patients a new hospital needs.

## Data

| Cohort | Role | Patients with MSI label (MSI / MSS) | Slides |
| --- | --- | --- | --- |
| TCGA-COAD, TCGA-READ | Development | [61 / 368](https://arxiv.org/pdf/2411.13623) | 624 |
| CPTAC-COAD | External test 1 | [24 / 81](https://arxiv.org/pdf/2603.26809) | 220 |
| SurGen | External test 2 | [79 / 745](https://pmc.ncbi.nlm.nih.gov/articles/PMC12569769) | 1,020 |

Slide counts are from the [SurGen paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12569769). Images are not redistributed here.

## Planning numbers

`python scripts/plan_study.py` needs no image data.

| Cohort | Expected 95 % half-width at AUROC 0.85 |
| --- | --- |
| TCGA | ±0.062 |
| CPTAC-COAD | ±0.101 |
| SurGen | ±0.054 |

![Simulated sensitivity against number of local patients](figures/local_threshold.png)

Simulation for a hospital with SurGen's size and MSI rate, AUROC 0.85, threshold set for 95 % sensitivity. With 100 local patients (about 10 MSI), 1 run in 20 falls below 0.72 sensitivity.

## Install and run

```bash
pip install -e .[test]
pytest                                                   # 21 tests, about 35 s on 2 CPU cores
python scripts/plan_study.py
python scripts/download_tcga.py --list-only              # then --limit 5, then --limit 0
python scripts/get_tcga_labels.py
python scripts/extract_features.py data/tcga_slides data/features/resnet50 --encoder resnet50
python scripts/train_eval.py --dev data/features/resnet50 --dev-labels data/tcga_labels.csv --out results.json
```

Add `--ext` and `--ext-labels` for an external cohort. Label files have the columns `slide,patient,label`.

- **UNI** is a gated model under CC BY-NC-ND 4.0. Request access on Hugging Face with an institutional account. Do not redistribute the weights.
- **CPTAC-COAD** slides: [Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/collections/cptac_coad). **SurGen**: [BioImage Archive S-BIAD1285](https://doi.org/10.6019/S-BIAD1285). SurGen files are CZI with JPEG XR compression, which OpenSlide rejects; `pathmil/czi.py` reads them through pylibCZIrw.

## Layout

- `pathmil/download.py`: download with retries and checksum
- `pathmil/tiling.py`: tissue mask, tiles at a fixed physical resolution
- `pathmil/czi.py`: reader for ZEISS CZI files
- `pathmil/features.py`: encoders and extraction; tiles are read on the fly and only features are stored
- `pathmil/stain.py`: Reinhard colour normalisation (not yet wired into extraction)
- `pathmil/mil.py`: gated attention MIL, mean-pooling control
- `pathmil/evaluation.py`: patient-level folds, bootstrap intervals, calibration, threshold transfer
- `scripts/`: download, labels, extraction, training, planning, SLURM template
- `notebooks/`: Turkish walk-through with outputs, on synthetic data

## To do

- [ ] Run the label script on the live service
- [ ] Count TCGA slides without resolution metadata
- [ ] Repeat the speed test on more slides, and find the bottleneck
- [ ] Add the colour and scanner conditions to extraction
- [ ] Loaders for CPTAC-COAD and SurGen labels

## Licence

MIT for the code. Data and model weights keep their own terms.
