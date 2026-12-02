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
"""

import numpy as np
from PIL import Image
from scipy import ndimage

from dorian_gray.methods.forensic import GROUPS, feature_group, feature_names, image_features

WIN, STRIDE = 64, 16
NOISE_WIN = 32
Z_CLIP = 8.0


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
