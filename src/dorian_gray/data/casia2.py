"""CASIA v2.0 (Dong et al., ChinaSIP 2013): classical manipulation of real camera photos, with masks.

Tampered images (`Tp_*`) are either spliced (`Tp_D_*`: a region pasted from a *different* photo, 1,828) or
copy-moved (`Tp_S_*`: a region copied within the *same* photo, 3,295), mostly with post-processing (blur at the
edges, scaling, rotation). Masks: Pham et al. 2019 (Symmetry 11(1):83), in the corrected version of SunnyHaze
(github.com/SunnyHaze/CASIA2.0-Corrected-Groundtruth, 17 masks with wrong rotation / size / boundary fixed).
Download: that repository's Google Drive zip, unpacked into <datasets>/casia2/raw (folders casia/Au, casia/Tp,
casia/Gt; mask = `<Tp stem>_gt.png`). No licence stated; cite both papers. Not redistributed.

Format confound: the authentic images are JPEG (7,437; 54 BMP), the tampered ones JPEG (2,064) or uncompressed
TIFF (3,059). A whole-image score can separate TIFF from JPEG without seeing the edit, so the tampered images are
grouped by type x format (`spliced_jpg`, `spliced_tif`, `copymove_jpg`, `copymove_tif`) and only the JPEG
authentic images are used as reals.

Subset (fixed, seed 0): `PER_GROUP` tampered images per group and `N_REAL` authentic JPEGs; the training-free
baselines (ZERO ~5 s / image) make the full 12.6k images a day-long run.

`manifest.csv`: path, label, source, mask, edit_fraction (as for CocoGlide; `experiments/localize` reads it).

Usage: uv run python -m dorian_gray.data.casia2
"""

import csv
import random

import numpy as np
from PIL import Image

from dorian_gray.config import DATASETS_DIR

ROOT = DATASETS_DIR / "casia2"
PER_GROUP, N_REAL, SEED = 250, 1000, 0
TYPES = {"D": "spliced", "S": "copymove"}
FORMATS = {".jpg": "jpg", ".tif": "tif"}


def group(name: str) -> str | None:
    """`Tp_D_..._x.tif` -> `spliced_tif`; other formats (BMP) -> None."""
    t, ext = name.split("_")[1], name[name.rfind("."):].lower()
    return f"{TYPES[t]}_{FORMATS[ext]}" if t in TYPES and ext in FORMATS else None


def build_manifest(root=ROOT) -> dict[str, int]:
    base = root / "raw" / "casia"
    rng = random.Random(SEED)
    groups: dict[str, list[str]] = {}
    for p in sorted((base / "Tp").iterdir()):
        g = group(p.name)
        if g and (base / "Gt" / f"{p.stem}_gt.png").exists():
            groups.setdefault(g, []).append(p.name)
    reals = sorted(p.name for p in (base / "Au").iterdir() if p.suffix.lower() == ".jpg")
    rows, counts = [], {}
    for name in rng.sample(reals, N_REAL):
        rows.append([f"raw/casia/Au/{name}", 0, "real", "", ""])
    for g, names in sorted(groups.items()):
        picked = rng.sample(names, min(PER_GROUP, len(names)))
        counts[g] = len(picked)
        for name in picked:
            stem = name[:name.rfind(".")]
            mask = base / "Gt" / f"{stem}_gt.png"
            m = np.asarray(Image.open(mask).convert("L")) > 127
            size = Image.open(base / "Tp" / name).size
            assert m.shape == size[::-1], f"mask size {m.shape} != image {size[::-1]}: {name}"
            rows.append([f"raw/casia/Tp/{name}", 1, g, f"raw/casia/Gt/{stem}_gt.png", f"{m.mean():.4f}"])
    with open(root / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source", "mask", "edit_fraction"])
        w.writerows(rows)
    return {"real": N_REAL, **counts}


if __name__ == "__main__":
    print(build_manifest(), "->", ROOT / "manifest.csv")
