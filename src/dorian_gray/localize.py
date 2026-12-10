"""Training-free localisation of local edits: where in this image do the traces disagree with the rest of it?

No model is trained. The reference for "normal" is the image itself: a pasted, spliced or AI-repainted region was
produced by a different process than the rest of the photo (another camera, another compression, a generator), so
its measurable traces differ from the majority of the image (`hsu2006detecting`, `farid2009survey`).

Two maps, both on the original pixels (no resampling, no format normalisation):

  * `consistency_map` (block-wise Method A): Method A's 165 features in overlapping windows (64 px, stride 16).
    For every feature, the median and the MAD over the image's own windows define "normal for this image";
    a window's anomaly is the mean squared robust z-score over the features (z clipped at +-8, so one broken
    feature cannot dominate). The same score per feature group (spectrum, periodic, residual, dct) says *which*
    trace is inconsistent, the explanation of the map.
  * `noise_map`: the simplest classical cue: local level of the high-pass noise residual (Laplacian) in 32 px
    windows, as a robust z-score against the image's median noise level.

Assumption of both: the edited region is the minority of the image. If more than half of the image was edited, the
"different" part is the untouched rest, and the map marks the wrong side (reported per edited-area share).
Pixel maps are the mean of the scores of all windows covering a pixel; `normalise` scales a map to [0, 1] per image
(min-max), a fixed convention so that one threshold (0.5) can be applied to every image.

`edit_map` is the framework's entry point (used by `detector.Detector`): the consistency map plus a JSON-ready
summary (candidate regions and the feature group that dominates each). It has no decision threshold: image-level
detection from the map maximum is at chance (results log 21.1, 22.3), so the report shows *where* the traces disagree
and *which* trace, not *whether* the image was edited.
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from dorian_gray.methods.forensic import GROUPS, feature_group, feature_names, image_features

WIN, STRIDE = 64, 16
NOISE_WIN = 32
Z_CLIP = 8.0
MAX_WINDOWS = 2000          # ~11 s on one CPU core (~185 windows/s); larger images get a coarser stride
STRIDES = (16, 32, 48, 64)  # multiples of 8, so every window stays on the 8x8 JPEG grid
MAP_NOTE = ("Training-free map without a decision threshold: it shows where the image's traces differ from the rest "
            "of the image, not whether it was edited. Most informative for splices in camera photos; on resized "
            "images and AI inpainting it often follows image content (results log 21, 22).")


def _rgb(image) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image.astype(np.uint8)
    return np.asarray(image.convert("RGB"))


def window_positions(h: int, w: int, win: int = WIN, stride: int = STRIDE) -> list[tuple[int, int]]:
    """Top-left corners of the windows; the last row/column is aligned to the image border, so every pixel is covered."""
    def starts(n):
        s = list(range(0, max(n - win, 0) + 1, stride))
        return s + [n - win] if n > win and s[-1] != n - win else s
    return [(y, x) for y in starts(h) for x in starts(w)]


def block_features(image, win: int = WIN, stride: int = STRIDE) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Method A's 165 features for every window (rows in the order of `feature_names()`)."""
    rgb = _rgb(image)
    pos = window_positions(*rgb.shape[:2], win, stride)
    names = feature_names()
    rows = []
    for y, x in pos:
        f = image_features(Image.fromarray(rgb[y:y + win, x:x + win]))
        rows.append([f[k] for k in names])
    return pos, np.nan_to_num(np.asarray(rows, dtype=np.float64))


def robust_z(F: np.ndarray) -> np.ndarray:
    """Per-feature robust z-scores against the image's own windows (median, 1.4826 * MAD); constant features -> 0."""
    med = np.median(F, axis=0)
    mad = 1.4826 * np.median(np.abs(F - med), axis=0)
    z = np.where(mad > 1e-9, (F - med) / np.where(mad > 1e-9, mad, 1.0), 0.0)
    return np.clip(z, -Z_CLIP, Z_CLIP)


def _paint(scores: np.ndarray, pos, shape, win: int) -> np.ndarray:
    """Pixel map = mean score of the windows covering each pixel."""
    acc, cnt = np.zeros(shape), np.zeros(shape)
    for s, (y, x) in zip(scores, pos):
        acc[y:y + win, x:x + win] += s
        cnt[y:y + win, x:x + win] += 1
    return acc / np.maximum(cnt, 1)


def consistency_map(image, win: int = WIN, stride: int = STRIDE) -> dict[str, np.ndarray]:
    """Block-wise Method A: anomaly maps for all features ('all') and per feature group."""
    rgb = _rgb(image)
    pos, F = block_features(rgb, win, stride)
    z2 = robust_z(F) ** 2
    groups = np.array([feature_group(n) for n in feature_names()])
    maps = {"all": _paint(z2.mean(1), pos, rgb.shape[:2], win)}
    for g in GROUPS:
        maps[g] = _paint(z2[:, groups == g].mean(1), pos, rgb.shape[:2], win)
    return maps


def noise_map(image, win: int = NOISE_WIN) -> np.ndarray:
    """|robust z| of the local log noise level (Laplacian residual of the luminance, std in win x win windows)."""
    rgb = _rgb(image).astype(np.float64)
    y = rgb @ np.array([0.299, 0.587, 0.114])
    r = ndimage.laplace(y)
    var = ndimage.uniform_filter(r * r, win) - ndimage.uniform_filter(r, win) ** 2
    level = 0.5 * np.log(np.maximum(var, 1e-6))
    med = np.median(level)
    mad = 1.4826 * np.median(np.abs(level - med)) + 1e-9
    return np.abs(level - med) / mad


def normalise(m: np.ndarray) -> np.ndarray:
    lo, hi = float(m.min()), float(m.max())
    return (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m, dtype=np.float64)


def choose_stride(h: int, w: int, max_windows: int = MAX_WINDOWS, win: int = WIN) -> int:
    """Smallest stride in `STRIDES` with at most `max_windows` windows (the largest one otherwise).

    Large photos get a coarser map rather than a resampled image: resampling would change exactly the traces the
    map measures. The experiments (results log 21, 22) used stride 16 on images of at most ~800 px.
    """
    for s in STRIDES:
        if len(window_positions(h, w, win, s)) <= max_windows:
            return s
    return STRIDES[-1]


def regions(maps: dict[str, np.ndarray], norm: np.ndarray, threshold: float = 0.5, top: int = 3) -> list[dict]:
    """Connected areas of the normalised map at or above `threshold`, strongest peak first.

    For each: bounding box [x0, y0, x1, y1] (pixels, exclusive end), share of the image, peak anomaly, and the feature
    group with the highest mean anomaly inside the area (which trace is inconsistent there).
    """
    lab, _ = ndimage.label(norm >= threshold)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        inside = lab[sl] == i
        group = max(GROUPS, key=lambda g: float(maps[g][sl][inside].mean()))
        out.append({"box": [sl[1].start, sl[0].start, sl[1].stop, sl[0].stop],
                    "area_share": float(inside.sum() / norm.size),
                    "peak": float(maps["all"][sl][inside].max()),
                    "group": group})
    return sorted(out, key=lambda r: -r["peak"])[:top]


def edit_map(image, max_windows: int = MAX_WINDOWS, threshold: float = 0.5, top: int = 3) -> dict:
    """Block-wise Method A for the framework report.

    Returns {"summary": JSON-ready dict, "maps": pixel maps per group (numpy), "normalised": 'all' map in [0, 1]};
    for an image smaller than one window only {"summary": {"available": False, ...}}.
    """
    rgb = _rgb(image)
    h, w = rgb.shape[:2]
    if min(h, w) < WIN:
        return {"summary": {"available": False, "reason": f"image smaller than one {WIN} px window"}}
    stride = choose_stride(h, w, max_windows)
    maps = consistency_map(rgb, WIN, stride)
    norm = normalise(maps["all"])
    summary = {"available": True, "method": "block-wise Method A (training-free)", "window": WIN, "stride": stride,
               "windows": len(window_positions(h, w, WIN, stride)),
               "anomaly_max": float(maps["all"].max()), "anomaly_median": float(np.median(maps["all"])),
               "threshold": threshold, "marked_share": float((norm >= threshold).mean()),
               "regions": regions(maps, norm, threshold, top), "note": MAP_NOTE}
    return {"summary": summary, "maps": maps, "normalised": norm}


def map_image(image, result: dict) -> Image.Image:
    """Heat-map overlay of `edit_map`'s normalised map on the grey image, region boxes in cyan (for the CLI / UI)."""
    from matplotlib import colormaps
    rgb = _rgb(image).astype(np.float32)
    heat = colormaps["inferno"](result["normalised"])[..., :3] * 255.0
    out = Image.fromarray(np.uint8(0.45 * rgb.mean(axis=2, keepdims=True) + 0.55 * heat))
    draw = ImageDraw.Draw(out)
    for r in result["summary"]["regions"]:
        x0, y0, x1, y1 = r["box"]
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(0, 255, 255), width=2)
    return out
