# LunarMatch — reliability-aware, multi-strategy lunar image correspondence

Implementation of the framework in the review paper (Sec. III) and the project report (Sec. 6, 10).
It adds **difficulty estimation → strategy routing → verification → abstention** on top of *existing*
matchers; it does not invent a new matcher.

```
Image A, Image B, PDS4 metadata, DEM
  Stage 0  features.py     ΔSun el/az, slope, roughness, entropy, crater density, scale ratio, sensor pair
  Stage 1  difficulty.py   v1: Eq.1–4 of the paper  (D, R=1−D)      predictor.py  v2: gradient-boosted trees
  Stage 2  router.py       rule chain of Sec. III-D                 predictor.py  v2: argmax P(success), cheap tie-break
  Stage 3  strategies/     classical SIFT | invariant (RIFT-style) | crater-structural | learned (LoFTR)  — only ONE runs
  Stage 4  verify.py       MAGSAC++ → Lucas-Kanade refinement → achieved reliability A → accept / ABSTAIN
```

## Quick start
```bash
pip install -r requirements.txt
python tests/run_tests.py          # 8 tests: Eq.1–4, router rules, abstention, end-to-end ground-truth recovery
python scripts/demo.py             # 3 synthetic pairs: easy / shadowed+cratered / grazing-sun+4x scale (abstains)
python scripts/run_benchmark.py --n 150 --seed 0 --out results                      # labelled outcome dataset (resumable)
python scripts/run_benchmark.py --n 100 --seed 1 --out results_test                 # held-out test set
python scripts/run_benchmark.py --n 100 --seed 1 --out results_test --eval-only --train-csv results/outcomes.csv
python scripts/train_router.py --csv results/outcomes.csv --out results/router_v2.pkl
```

## Use on real Chandrayaan-2 data
```bash
python scripts/match_pair.py --a ohrc.tif --b tmc2.tif --meta-a ohrc.xml --meta-b tmc2.xml \
       [--dem dem_on_A_grid.tif] [--router results/router_v2.pkl]
```
1. Download from ISRO PRADAN; convert PDS4 to GeoTIFF (`gdal_translate`). Map-projected inputs assumed.
2. **Check `metadata.py`.** PDS4 element names for Sun azimuth/elevation/GSD are matched from a candidate list I could
   not verify against real labels offline. Open one label, fix the `*_KEYS` lists (or use a JSON sidecar).
3. **Plug in a real crater detector** (`craters.py` contract). The built-in one is a weak LoG blob detector.
4. Provide a DEM (OHRC stereo-derived or SLDEM2015) resampled onto image A's grid. Without it the terrain term uses neutral defaults.
5. Learned strategy: `pip install torch kornia`; it auto-enables. Fine-tune on lunar patches and pass `LearnedLoFTR(weights=...)`
   (Earth-trained weights show a domain gap, paper ref. [31]). Not exercised here (no torch in the build sandbox).

## What the synthetic benchmark shows (and does not)
Synthetic Moon: fractal DEM + power-law craters, Lunar–Lambert shading with cast shadows, known homography, 1–4× scale
gap, simulated crater detector. Success = mean checkpoint error < 3 px. **Tuned on seed 0 (150 pairs), tested on seed 1 (100 pairs):**

| method | correct & accepted | silent failure | abstain | runtime/pair |
|---|---|---|---|---|
| always classical | 14% | 1% | 85% | 0.6 s |
| always invariant | 13% | 0% | 87% | 0.6 s |
| always structural | 21% | 0% | 79% | ~0 s |
| **router v1 (rules)** | 30% | 0% | 70% | 0.5 s |
| **router v2 (learned)** | 34% | 1% | 65% | 0.1 s |
| run all, keep best-A | 37% | 1% | 62% | 1.2 s |
| oracle | 37% | 0% | 63% | – |

Calibration (ECE, lower is better): v1 `R = 1−D` **0.30** (over-confident), v2 learned **0.16**. Plot: `results_test/benchmark.png`.

Read this honestly: routing beats every single-method baseline and approaches run-everything at a fraction of the cost —
the *machinery works*. But n = 100 (±~5 pts), one seed, the detector is simulated, synthetic images are easier to
model than real ones, and ~60% of pairs are unsolvable by any strategy by construction. v1 vs v2 (4 pts) is within noise.
**None of this is evidence about real Chandrayaan-2 performance**; that needs the labelled outcome dataset (report Phase 3) on real pairs.

## Deviations from the paper/report (deliberate, so you can cite accurately)
- **Per-strategy `tau_acc`** instead of one `tau_acc`: achieved reliability A is not comparable across strategies
  (found in the benchmark). Values are tuned on synthetic data — re-tune on real data (`scripts/tune_tau_acc.py`).
- **Invariant strategy = my compact RIFT-style re-implementation** (phase congruency + log-Gabor MIM), not official RIFT2 code
  and without its rotation-invariance step. Report's PWIFT-style photometric normalisation is **not implemented**
  (needs the DEM reprojected into each image; hook point is `LunarMatch.prepare`).
- **Structural strategy** = crater-constellation matching in the spirit of CNSF [22] (CNSF distance ranks candidates, then a
  similarity-consensus step), not the authors' implementation.
- Scarce correspondences (<20) use a 4-DOF similarity model instead of a homography (MAGSAC++ is unstable there).
- Report Stage 5's **online** recalibration loop is not implemented; recalibration is offline (retrain from `outcomes.csv`).
- All weights/thresholds in `config.py` are illustrative starting values, as the paper states.
- Images are harmonised to the *finer* GSD (paper's base study resampled to common resolution; finer keeps a 4× gap from shrinking A to a few pixels).
