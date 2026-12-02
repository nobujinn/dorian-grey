import numpy as np

from dorian_gray.experiments.localize import pixel_scores
from dorian_gray.localize import _paint, normalise, robust_z, window_positions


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
