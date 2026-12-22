"""The scores, on cases whose answer is known."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from age_probe import within_site
from anatomy import agreement
from site_probe import balanced_accuracy, texture, to_box

DATA = Path(__file__).resolve().parents[1] / "data"


def test_split_is_the_papers():
    table = pd.read_csv(DATA / "abide_splits.csv")
    assert Counter(table["split"]) == {"train": 870, "val": 110, "test": 109}
    assert table["site"].nunique() == 17 and table["subject_id"].is_unique
    assert not set(table["subject_id"]) & set(pd.read_csv(DATA / "abide_excluded.csv")["subject_id"])


def test_balanced_accuracy_weighs_sites_alike():
    truth = np.array([0] * 8 + [1] * 2)
    assert balanced_accuracy(truth, np.zeros(10, int)) == 0.5


def test_texture_has_no_edge():
    mask = np.zeros((192, 224, 192), bool)
    mask[60:120, 70:140, 60:120] = True
    flat = np.where(mask, 0.7, 0).astype(np.float32)
    assert np.abs(texture(flat, mask)).max() < 1e-4


def test_probe_uses_the_models_box():
    from argent.inputs import crop

    x = np.random.default_rng(0).random((180, 250, 200)).astype(np.float32)
    assert (to_box(x, (-6, 20, 3)) == crop(x, (-6, 20, 3))).all()


def test_agreement():
    a = np.array([1, 1, 1, 1, 2, 2, 0, 0])
    b = np.array([1, 1, 1, 2, 2, 2, 2, 0])
    dice, volume, labels = agreement(a, b)
    assert labels.tolist() == [1, 2]
    assert np.allclose(dice, [6 / 7, 4 / 6]) and np.allclose(volume, [-0.25, 1.0])


def test_within_site_ignores_the_site():
    site = np.array(["a"] * 4 + ["b"] * 4)
    age = np.array([8.0, 9, 10, 11, 30, 31, 32, 33])
    only_site = np.where(site == "a", 9.5, 31.5) + np.array([1, -1, -1, 1] * 2)
    assert abs(within_site(age, only_site, site)) < 1e-9
    assert within_site(age, age * 2 + 1, site) == pytest.approx(1)


def test_ssim_of_a_scan_with_itself():
    travelling = pytest.importorskip("travelling", reason="needs SimpleITK")
    x = np.random.default_rng(0).random((20, 20, 20))
    everywhere = np.ones(x.shape, bool)
    assert travelling.ssim(x, x, everywhere) == pytest.approx(1)
    assert travelling.ssim(x, x[::-1], everywhere) < 0.5
