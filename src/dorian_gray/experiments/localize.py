"""Score localisation maps against ground-truth masks (pixel level) and as image-level detectors.

Methods: `consistency` (block-wise Method A, overall and per feature group), `noise` (local noise level), the
trivial `whole_image` map (everything marked: the F1 any map has to beat), and maps written by other tools
(`--external-maps <name>=<folder>`, one `<index>.npy` per manifest row, e.g. PhotoHolmes methods run by
`scripts/photoholmes_maps.py` in their own environment).

Per edited image (manifest rows with a mask):
  * pixel AUC of the raw map against the mask (threshold-free; 0.5 = no localisation),
  * F1 and IoU at the fixed threshold 0.5 of the min-max normalised map (`localize.normalise`),
  * best F1 over all thresholds of that image (an optimistic upper bound, as reported by TruFor and others).
Image level: the map's maximum as a detection score, real vs. edited images (AUC).
Results are averaged over all edited images and per `source` group (edited-area share for CocoGlide).

Usage: uv run python -m dorian_gray.experiments.localize --name cocoglide --root <datasets>/cocoglide
       [--external-maps splicebuster=runs/maps_cocoglide/splicebuster ...] [--workers 10]
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import precision_recall_curve, roc_auc_score
from tqdm import tqdm

from dorian_gray.config import RUNS_DIR
from dorian_gray.localize import consistency_map, noise_map, normalise

OWN = ["consistency_all", "consistency_spectrum", "consistency_periodic", "consistency_residual", "consistency_dct",
       "noise"]


def pixel_scores(m: np.ndarray, mask: np.ndarray) -> dict:
    """Pixel AUC (raw map), F1 / IoU at 0.5 of the normalised map, best F1 over thresholds."""
    y, s = mask.ravel(), m.ravel()
    out = {"pixel_auc": roc_auc_score(y, s) if 0 < y.mean() < 1 else np.nan}
    # a constant map (e.g. `whole_image`) marks every pixel; normalise() would map it to all zeros
    pred = np.ones_like(y) if m.max() == m.min() else normalise(m).ravel() >= 0.5
    tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
    out["f1_fixed"] = 2 * tp / max(2 * tp + fp + fn, 1)
    out["iou_fixed"] = tp / max(tp + fp + fn, 1)
    p, r, _ = precision_recall_curve(y, s)
    out["f1_best"] = float(np.max(2 * p * r / np.maximum(p + r, 1e-12)))
    return out


def own_maps(path: str) -> dict[str, np.ndarray]:
    im = Image.open(path).convert("RGB")
    c = consistency_map(im)
    return {**{f"consistency_{k}": v for k, v in c.items()}, "noise": noise_map(im)}


def score_row(args) -> list[dict]:
    i, path, mask_path, external = args
    maps = own_maps(path)
    for name, folder in external.items():
        f = Path(folder) / f"{i}.npy"
        if f.exists():
            maps[name] = np.load(f).astype(np.float64)
    rows = []
    mask = (np.asarray(Image.open(mask_path).convert("L")) > 127) if mask_path else None
    shape = next(iter(maps.values())).shape
    if mask is not None:  # trivial references: mark everything; a seeded random map (best F1 > whole_image by chance)
        maps["whole_image"] = np.ones(shape)
        maps["random"] = np.random.default_rng(i).random(shape)
    for name, m in maps.items():
        row = {"index": i, "method": name, "max": float(m.max())}
        if mask is not None:
            if m.shape != mask.shape:  # a tool that returns a smaller map: nearest-neighbour upsampling
                m = np.asarray(Image.fromarray(m.astype(np.float32)).resize(mask.shape[::-1], Image.NEAREST))
            row.update(pixel_scores(m, mask))
        rows.append(row)
    return rows


def example_figure(df: pd.DataFrame, root: Path, out: Path, external: dict | None = None, n: int = 4) -> None:
    """Edited image, true mask and the maps of a few edited images, one per edited-area group where possible."""
    external = external or {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edited = df[df["mask"].notna()]
    per_group = -(-n // edited.source.nunique())  # ceil: every edited group shown at least once
    picks = edited.groupby("source").head(per_group).head(n)
    cols = ["image", "true mask", "consistency_all", "noise", *external]
    fig, ax = plt.subplots(len(picks), len(cols), figsize=(2.6 * len(cols), 2.6 * len(picks)))
    for r, (_, row) in enumerate(picks.iterrows()):
        maps = own_maps(str(root / row.path))
        panels = [np.asarray(Image.open(root / row.path).convert("RGB")),
                  np.asarray(Image.open(root / row["mask"]).convert("L")),
                  normalise(maps["consistency_all"]), normalise(maps["noise"]),
                  *[normalise(np.load(Path(f) / f"{row.name}.npy").astype(np.float64)) for f in external.values()]]
        for c, p in enumerate(panels):
            ax[r, c].imshow(p, cmap=None if c == 0 else "magma", vmin=0 if c > 1 else None, vmax=1 if c > 1 else None)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(cols[c], fontsize=9)
        ax[r, 0].set_ylabel(f"{row.source}\n({float(row.edit_fraction):.0%} edited)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--manifest", default="manifest.csv", help="CSV with path,label,source,mask[,edit_fraction]")
    ap.add_argument("--external-maps", nargs="*", default=[], help="name=folder of <index>.npy maps")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.root / args.manifest)
    external = dict(e.split("=", 1) for e in args.external_maps)
    jobs = [(i, str(args.root / r.path), str(args.root / r["mask"]) if isinstance(r["mask"], str) else None, external)
            for i, r in df.iterrows()]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for res in tqdm(ex.map(score_row, jobs, chunksize=4), total=len(jobs)):
            rows.extend(res)
    per = pd.DataFrame(rows).merge(df[["label", "source"]], left_on="index", right_index=True)

    out = RUNS_DIR / f"localize_{args.name}" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "args.json").write_text(json.dumps({**vars(args), "root": str(args.root)}, indent=2))
    per.to_parquet(out / "per_image.parquet")

    edited = per[per.label == 1]
    cols = ["pixel_auc", "f1_fixed", "iou_fixed", "f1_best"]
    summary = pd.concat([edited.groupby("method")[cols].mean().assign(source="all"),
                         edited.groupby(["method", "source"])[cols].mean().reset_index("source")]).reset_index()
    det = []  # image level: all edited images, and each edited group, against all real images
    for m, g in per[~per.method.isin(["whole_image", "random"])].groupby("method"):
        if g.label.nunique() < 2:
            continue
        real = g[g.label == 0]
        det.append({"method": m, "source": "all", "image_auc_max": roc_auc_score(g.label, g["max"])})
        for src, e in g[g.label == 1].groupby("source"):
            both = pd.concat([real, e])
            det.append({"method": m, "source": src, "image_auc_max": roc_auc_score(both.label, both["max"])})
    summary = summary.merge(pd.DataFrame(det, columns=["method", "source", "image_auc_max"]),
                            on=["method", "source"], how="left")
    summary.to_csv(out / "summary.csv", index=False)
    example_figure(df, args.root, out, external)

    pd.set_option("display.width", 200)
    print(summary.pivot_table(index="method", columns="source", values="f1_best").round(3).to_string())
    print(summary[summary.source == "all"].set_index("method")[cols + ["image_auc_max"]].round(3).to_string())
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
