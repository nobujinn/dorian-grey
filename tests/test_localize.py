import json

import numpy as np
from PIL import Image

from dorian_gray.experiments.localize import pixel_scores
from dorian_gray.localize import (GROUPS, MAX_WINDOWS, _paint, choose_stride, edit_map, map_image, normalise,
                                  robust_z, window_positions)


def test_choose_stride_keeps_small_images_fine_and_caps_large_ones():
    assert choose_stride(256, 256) == 16                       # the stride of the experiments
    assert choose_stride(1024, 1024) == 32                     # 3,721 windows at 16 > MAX_WINDOWS
    assert len(window_positions(1024, 1024, 64, 32)) <= MAX_WINDOWS
    assert choose_stride(3000, 4000) == 64                     # 12 MP photo: the coarsest stride, never resampled


def test_edit_map_finds_a_pasted_noisy_patch():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:256, 0:256]
    base = np.stack([60 + 0.5 * xx, 80 + 0.4 * yy, 100 + 0.2 * (xx + yy)], axis=2) + rng.normal(0, 1, (256, 256, 3))
    base[96:160, 128:192] += rng.normal(0, 25, (64, 64, 3))  # a "pasted" region with very different noise
    image = Image.fromarray(np.uint8(np.clip(base, 0, 255)))
    result = edit_map(image)
    s = result["summary"]
    assert s["available"] and s["stride"] == 16 and s["regions"]
    x0, y0, x1, y1 = s["regions"][0]["box"]
    assert x0 < 192 and x1 > 128 and y0 < 160 and y1 > 96   # the strongest region overlaps the patch
    assert s["regions"][0]["group"] in GROUPS
    assert result["normalised"].shape == (256, 256) and set(result["maps"]) == {"all", *GROUPS}
    json.dumps(s)  # the summary goes into the JSON report
    assert map_image(image, result).size == image.size


def test_edit_map_small_image_is_reported_not_computed():
    s = edit_map(Image.new("RGB", (48, 200)))["summary"]
    assert s["available"] is False and "window" in s["reason"]


def test_windows_cover_every_pixel():
    for h, w in [(256, 256), (200, 333), (64, 64)]:
        pos = window_positions(h, w, 64, 16)
        cover = np.zeros((h, w), int)
        for y, x in pos:
            assert y + 64 <= h and x + 64 <= w
            cover[y:y + 64, x:x + 64] += 1
        assert cover.min() >= 1


def test_robust_z_flags_the_minority_and_ignores_constant_features():
    rng = np.random.default_rng(0)
    F = np.c_[rng.normal(0, 1, 100), np.ones(100)]
    F[:5, 0] += 20  # 5 % of the windows are different
    z = robust_z(F)
    assert np.all(np.abs(z[:5, 0]) >= 7) and np.median(np.abs(z[5:, 0])) < 1
    assert np.all(z[:, 1] == 0)


def test_paint_averages_overlapping_windows():
    m = _paint(np.array([1.0, 3.0]), [(0, 0), (0, 2)], (4, 6), 4)
    assert m[0, 0] == 1 and m[0, 2] == 2 and m[0, 5] == 3


def test_pixel_scores_perfect_inverted_and_constant_maps():
    mask = np.zeros((32, 32), bool)
    mask[8:16, 8:16] = True
    perfect = pixel_scores(mask.astype(float), mask)
    assert perfect["pixel_auc"] == 1 and perfect["f1_fixed"] == 1 and perfect["iou_fixed"] == 1
    assert pixel_scores((~mask).astype(float), mask)["pixel_auc"] == 0
    whole = pixel_scores(np.ones((32, 32)), mask)  # marks everything: F1 = 2p / (1 + p)
    p = mask.mean()
    assert np.isclose(whole["f1_fixed"], 2 * p / (1 + p)) and np.isclose(whole["iou_fixed"], p)


def test_normalise_range():
    assert normalise(np.array([[2.0, 4.0]])).tolist() == [[0.0, 1.0]]
    assert normalise(np.full((2, 2), 3.0)).max() == 0
