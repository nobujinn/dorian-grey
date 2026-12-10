# Dorian Gray

Explainable detection of synthetic and manipulated images (AI-generated images, face swaps,
local edits). Bachelor thesis, FIIT STU Bratislava.

For every image the system returns a calibrated probability of synthetic origin and an
explanation (heatmap, frequency spectrum, localisation map of edited regions).

## Methods

- **Method A — analytical:** noise residual and frequency (FFT/DCT) features with a small,
  interpretable classifier; block-wise analysis localises edited regions.
- **Method B — learned representation:** frozen CLIP ViT-L/14 features with a linear classifier
  (UnivFD-style).

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 and all dependencies are installed with:

```
uv sync
uv run dorian-gray
```

PyTorch is installed from the CUDA 12.6 index, which still supports older GPUs (e.g. GTX 10xx).
Without an NVIDIA GPU everything runs on the CPU.

## Usage (prototype)

```
uv run dorian-gray --export-models          # copy the chosen trained models from runs/ to models/
uv run dorian-gray photo.jpg                # verdict + explanation + local-consistency map summary
uv run dorian-gray photo.jpg --json         # full report
uv run dorian-gray photo.jpg --map-dir out  # also save out/photo_map.png (heat map + region boxes)
uv run dorian-gray photo.jpg --no-map       # skip the map (faster)
```

```python
from dorian_gray.detector import detect
report = detect("photo.jpg")   # verdict, score, per-method scores, Method A evidence per feature group, map
```

The map (`report["map"]`) is block-wise Method A on the original pixels: 64 px windows, stride 16 px (coarser
for large photos, never resampled), each window compared with the rest of the same image. It lists the most
inconsistent regions and which feature group differs there. It is training-free and has no decision threshold:
it shows *where* the traces disagree, not *whether* the image was edited (results log sections 21, 22).

Method B (CLIP probe) gives the verdict; Method A (forensic features, boosted trees) explains it with
TreeSHAP contributions per feature group. The default models re-encode every image as JPEG q75 before
feature extraction and are trained on Community Forensics + NTIRE training data with augmentation
(`mixed --input jpeg75 --train-aug`); the detector applies the same re-encoding. Scores are not calibrated
yet. Models are trained by the experiments below; `models/` is not part of the repository.

## Data

Datasets are **not** part of this repository (their terms of use forbid redistribution).
They are expected in `D:/datasets`, or in the directory set by the `DORIAN_DATASETS`
environment variable.

## Experiments

Community Forensics (Park & Owens, CVPR 2025), `OwensLab/CommunityForensics-Small` on the
Hugging Face Hub. Features of each method are extracted once and cached in `cache/`; results go
to `runs/` (both git-ignored).

```
uv run python -m dorian_gray.data.community_forensics            # metadata manifest of all shards
uv run python -m dorian_gray.experiments.prepare --method b      # download shards, cache features
uv run python -m dorian_gray.experiments.classify --method b     # train + evaluate over 5 split seeds
uv run python -m dorian_gray.experiments.robustness --method b   # JPEG, resize, blur, noise, WebP
```

`--method a` runs the same pipeline for Method A (CPU only); `classify --method a --groups spectrum`
trains on one feature group (ablation); `--method a_gbt` uses gradient-boosted trees instead of
logistic regression on the same cached features. Fake generators are held out per split seed, so every
run reports seen-generator and unseen-generator results separately, at the threshold 0.5 and at the
threshold that flags 5 % of the validation reals. `--train-aug` (after `prepare --augment`) also trains on
randomly recompressed / resized copies.

```
uv run python -m dorian_gray.experiments.explain --run method_a_gbt_aug   # Method A explanations per feature group
uv run python -m dorian_gray.experiments.figures                          # thesis figures
```

Independent test sets (never used for training or tuning) are evaluated with the saved seed-0 models
and the thresholds fixed on Community Forensics: a folder with `real/` and `fake/` subfolders, or a CSV
manifest with `path,label[,source]`.

```
uv run python -m dorian_gray.experiments.external --name <set> --root D:/datasets/<set>
```

Training with an extra labelled source (e.g. the NTIRE 2026 training set) next to Community Forensics,
tested on independent sets; `--no-cf` trains on the extra source only, `--input jpeg75` re-encodes every
image first, `--train-aug` / `--aug-extra` add augmented copies of Community Forensics / the extra sets
(`--aug-scheme deg` adds random blur and noise to the resize + JPEG augmentation). More NTIRE shards:
`uv run python -m dorian_gray.data.ntire --shards 0`.

```
uv run python -m dorian_gray.experiments.mixed --train-aug \
    --extra ntire2026_train D:/datasets/ntire2026-aigi-train manifest.csv \
    --test aigi_now_pixel D:/datasets/aigi-now manifest_pixel.csv
```

Face manipulation (FaceForensics++ c23 videos + the official split files in `D:/datasets/ff-c23`):
face crops from 8 frames per video, saved as PNG, then Methods A and B on all manipulations and
leave-one-manipulation-out, per frame and per video:

```
uv run python -m dorian_gray.data.faceforensics
uv run python -m dorian_gray.experiments.faces
```

```
uv run pytest
```

Findings and result tables: [results/RESULTS.md](results/RESULTS.md)
(refresh the tables with `uv run python -m dorian_gray.experiments.export`).
