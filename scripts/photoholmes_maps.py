"""Write localisation maps of PhotoHolmes methods for every image of a manifest, as `<row index>.npy` (float16).

Runs in its OWN environment (PhotoHolmes pins other libraries and does not install on Windows without a C++
compiler); it does not import dorian_gray. Install (once):
    uv venv E:/tools/photoholmes-venv --python 3.11
    VIRTUAL_ENV=E:/tools/photoholmes-venv uv pip install torch torchvision <PhotoHolmes' other dependencies>
    VIRTUAL_ENV=E:/tools/photoholmes-venv uv pip install --no-deps git+https://github.com/photoholmes/photoholmes
    + an empty stand-in module `jpegio.py` (only the JPEG-coefficient methods DQ and CAT-Net need the real one)
TruFor weights: https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip (non-profit licence).
Licences of the methods used: Splicebuster research-only, Noisesniffer GPL-3, ZERO AGPL-3, TruFor non-profit.
They are evaluation baselines only and are not part of the Dorian Gray package.

Output per method: the method's heatmap (ZERO has none: its binary forgery mask), plus `detection.csv` with the
method's image-level detection score where it has one. The maps are scored by
`python -m dorian_gray.experiments.localize --external-maps <method>=<out>/<method>`.

Usage: E:/tools/photoholmes-venv/Scripts/python.exe scripts/photoholmes_maps.py --root E:/datasets/cocoglide
       --out runs/maps_cocoglide --methods splicebuster noisesniffer zero trufor
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

TRUFOR_WEIGHTS = "E:/tools/weights/trufor/weights/trufor.pth.tar"


def read_image(path: str) -> torch.Tensor:
    return torch.from_numpy(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB).transpose(2, 0, 1))


def load(name: str, device: str):
    from photoholmes.methods.factory import MethodFactory
    if name == "trufor":  # the checkpoint stores numpy scalars; allow exactly those, keep torch's safe loading
        # (saved under NumPy 1, so the pickle names the old module path numpy.core)
        torch.serialization.add_safe_globals([(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
                                              np.dtype, type(np.dtype("float64"))])
    config = {"weights": TRUFOR_WEIGHTS, "device": device} if name == "trufor" else None
    method, pre = MethodFactory.load(name, config)
    if name == "trufor":
        method.to_device(device)
    return method, pre


def to_numpy(x) -> np.ndarray | None:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32).squeeze()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", default=["splicebuster", "noisesniffer", "zero", "trufor"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.root / args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    for name in args.methods:
        method, pre = load(name, args.device)
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        det_rows, failed = [], 0
        for i, r in enumerate(tqdm(rows, desc=name)):
            if (out / f"{i}.npy").exists():
                continue
            try:
                with torch.inference_mode():
                    res = method.benchmark(**pre(image=read_image(str(args.root / r["path"]))))
            except Exception as e:  # keep going; a missing map is reported by the scorer
                failed += 1
                print(f"{name} failed on row {i}: {type(e).__name__}: {e}")
                continue
            m = to_numpy(res.get("heatmap"))
            if m is None:
                m = to_numpy(res.get("mask"))
            np.save(out / f"{i}.npy", m.astype(np.float16))
            d = to_numpy(res.get("detection"))
            det_rows.append({"index": i, "detection": float(d) if d is not None and d.size == 1 else ""})
        with open(out / "detection.csv", "a", newline="") as f:
            w = csv.DictWriter(f, ["index", "detection"])
            if f.tell() == 0:
                w.writeheader()
            w.writerows(det_rows)
        print(f"{name}: done, {failed} failures")


if __name__ == "__main__":
    main()
