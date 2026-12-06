# CADLens - CAD-vs-Real part presence verification

Tells you, for every part in the CAD part list, whether it is **present or absent in a real photo** - and
**why** - without training data and without comparing CAD pixels to photo pixels (they look nothing alike).

![dashboard](outputs/BG_00_TestImage3__4_dashboard.png)

## Run it (one command)
```bash
pip install -r requirements.txt
python run.py              # runs the bundled demo on data/  (~1 min on CPU)  -> outputs/ + outputs/report.html
python evaluate.py         # scores against data/ground_truth.json            -> outputs/evaluation.md
```
Your own data: `python run.py --cad X_CAD.png --mask X_Mask.png --json X.json --real photo1.png photo2.png [--reference golden.png]`
(mask may be .png or .bmp, any image size; `--scale 1.0` for full resolution; `--reference ""` disables the placement check).

## Problem 1 - what you get (per photo, in `outputs/`)
| file | content |
|------|---------|
| `*__1_present.png`  | CAD and Real side by side, **parts present highlighted green** in both |
| `*__2_absent.png`   | **absent parts in red** on the CAD, and as a **dashed ghost outline** at the expected place on the photo |
| `*__3_placement.png`| (with golden photo) displaced assemblies: CAD footprint (amber) vs measured position (cyan) |
| `*__4_dashboard.png`| counts, fused confidence per part, evidence-channel heat-map, list of flagged / not-judgeable parts |
| `*__parts.csv`, `*__result.json` | machine-readable verdicts, scores, reasons |
| `report.html`       | everything above in one page |

### Result on the supplied data
| image | what was edited | CADLens verdict |
|-------|-----------------|-----------------|
| `BG_00` (original)   | nothing | 14 / 14 judged parts present |
| `TestImage`          | top-right washer + bolt head erased | **#10 and #24 ABSENT** (P = 0.03 / 0.01) |
| `TestImage2`         | same bolt moved ~20-40 px | present, **flagged DISPLACED** (~43 px, golden-photo check) |
| `TestImage3`         | top-left bolt head scribbled over | **#25 ABSENT** (P = 0.34; washer #7 stays present) |

Presence accuracy 56/56 on the judged parts. **Caveat:** 4 images, thresholds hand-set on the original photo - a feasibility
demo, not a benchmark. Ground truth was derived by pixel-diffing the test images against `BG_00`.

## How it works (the unique bits)
The CAD **mask** says *where* each part must be; three appearance-agnostic channels decide *whether* it is there:
* **C1 - mounted?** colour deviation from a locally-modelled bare host plate **or** texture ratio vs the plate ring around the part.
* **C2 - sibling consensus.** identical parts (same name family, e.g. `large_washer_1..5`) must look alike; an outlier is damaged,
  covered or wrong. This is what catches the scribbled bolt head that C1 alone would accept.
* **C3 - contour support.** directional edge energy along the part's CAD outline, in units of the plate's own noise.

Fused as a weighted geometric mean, so one strongly negative channel vetoes. **Parts that are occluded in the CAD view
(tiny mask area) are reported `NOT_VISIBLE_IN_VIEW`, never "absent"** (18 of 32 parts here). Stencil masks also contain stray
fragments of other IDs; they are removed per ID before use (otherwise unrelated parts get glued together).

## Problem 2
See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/architecture.png`](docs/architecture.png). Includes a working placement
prototype (`cadlens/placement.py`, local registration against a verified golden photo).

## Honest limitations
* Thresholds live in `cadlens/config.py`; they are calibrated on one scene. A different part/lighting needs a re-check (or the
  learned verifier proposed in the architecture).
* Placement magnitude for a *moved* part is approximate (edge-centroid fallback); unchanged parts register exactly.
* Dimensions are architecture only - they need metric scale (calibration/depth) that these images do not provide.
* The check assumes the CAD mask is registered to the photo to within a few pixels (true for this data).

## Layout
```
run.py  evaluate.py  requirements.txt
cadlens/  data.py evidence.py verify.py placement.py viz.py report.py pipeline.py config.py
data/     CAD render, mask (png), part json, photos, ground_truth.json
docs/     ARCHITECTURE.md, architecture.png
outputs/  generated screenshots, csv/json, report.html, evaluation.md
```
