"""The generator's inputs: tissue maps, local rank and the model's box."""

import nibabel as nib
import numpy as np

from argent.inputs import CLASSES, GRID, brain_mask, crop, local_rank, place, tissue_maps, to_1mm


def test_rank_counts_darker_neighbours():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 6, (9, 10, 11)).astype(np.float32)  # few values, so there are ties
    mask = rng.random(x.shape) < 0.8
    rank = local_rank(x, mask)
    inside = np.pad(np.where(mask, x, 0), 2)  # everything outside the mask is zero
    for i, j, k in np.argwhere(mask)[::29]:
        cube = np.delete(inside[i:i + 5, j:j + 5, k:k + 5].ravel(), 62)
        share = (np.sum(cube < x[i, j, k]) + 0.5 * np.sum(cube == x[i, j, k])) / 124
        assert abs(rank[i, j, k] / 255 - share) <= 0.5 / 255 + 1e-6
    assert (rank[~mask] == 0).all()


def test_rank_ignores_brightness_and_contrast():
    x = np.random.default_rng(1).random((12, 12, 12)).astype(np.float32) + 0.1
    mask = np.ones(x.shape, bool)
    assert (local_rank(x, mask) == local_rank(3 * x + 1, mask)).all()
    assert (local_rank(x, mask) == local_rank(x**2, mask)).all()


def test_maps_are_shares():
    seg = np.zeros(GRID, np.int32)
    seg[40:80, 40:80, 40:80] = 2  # cerebral white matter
    seg[41:60, 41:60, 41:60] = 17  # hippocampus
    maps = tissue_maps(seg).astype(np.float32) / 255
    assert maps.shape == (len(CLASSES), 96, 112, 96)
    assert np.abs(maps.sum(0) - 1).max() <= len(CLASSES) * 0.5 / 255 + 1e-6
    assert np.isclose(maps[0, 0, 0, 0], 1)  # background


def test_mask_is_filled():
    seg = np.zeros(GRID, np.int32)
    seg[40:80, 40:80, 40:80] = 2
    seg[55:65, 55:65, 55:65] = 0
    assert brain_mask(seg)[60, 60, 60] and not brain_mask(seg)[10, 10, 10]


def test_box_and_back():
    x = np.random.default_rng(2).random((170, 260, 200)).astype(np.float32)
    offset = (-11, 18, 4)  # smaller than the box in x, larger in y and z
    back = place(crop(x, offset), offset, x.shape, outside=-1)
    kept = back != -1
    assert (back[kept] == x[kept]).all()
    assert kept.sum() == 170 * 224 * 192


def test_one_millimetre_grid_keeps_positions():
    n = np.array([40, 44, 30])
    grid = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1)
    affine = np.diag([1.5, 1.0, 2.0, 1.0])
    affine[:3, 3] = [-20, 7, 3]
    ramp = (grid @ affine[:3, :3] + affine[:3, 3]) @ [1.0, 0.5, 0.25] + 50
    x, new = to_1mm(nib.Nifti1Image(ramp.astype(np.float32), affine))
    assert x.shape == (60, 44, 60)
    low, high = np.percentile(ramp, [1, 99])
    at = np.array([30, 20, 31])
    there = (new[:3, :3] @ at + new[:3, 3]) @ [1.0, 0.5, 0.25] + 50
    assert np.isclose(x[tuple(at)], (there - low) / (high - low), atol=2e-3)
