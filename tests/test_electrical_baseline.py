"""E05 feature set and Good-only baseline helpers, on synthetic data only."""

import numpy as np
import pytest

from weldfusion import anomaly_baseline as ab
from weldfusion import electrical_features as ef
from weldfusion.dataset import SensorTable


def _table(n=200, hz=9.0, f_current=1.5):
    t = np.arange(n) / hz
    cols = list(ef.SIGNAL_COLUMNS)
    x = np.zeros((n, len(cols)))
    x[:, cols.index("Primary Weld Current")] = 150 + 20 * np.sin(2 * np.pi * f_current * t)
    x[:, cols.index("Secondary Weld Voltage")] = 22 + np.random.default_rng(0).normal(0, 0.1, n)
    x[:, cols.index("Pressure")] = 4.4
    return SensorTable(columns=cols, values=x, dropped_columns=[], timestamps_s=t)


def test_feature_vectors_match_their_names():
    table = _table()
    rows = np.arange(20, 180)
    assert ef.weld_features(table, rows).shape == (len(ef.weld_feature_names()),)
    assert ef.window_features(table, 0, 9).shape == (len(ef.window_feature_names()),)
    assert len(set(ef.weld_feature_names())) == len(ef.weld_feature_names())


def test_weld_features_use_only_the_given_rows():
    table = _table()
    names = ef.weld_feature_names()
    v = ef.weld_features(table, np.arange(50, 60))
    current = table.column("Primary Weld Current")[50:60]
    assert v[names.index("primary_weld_current__mean")] == pytest.approx(current.mean())
    assert v[names.index("arc_rows")] == 10


def test_band_energy_lands_in_the_right_band():
    table = _table(f_current=1.5)
    names = ef.weld_feature_names()
    v = ef.weld_features(table, np.arange(200))
    bands = [v[names.index(f"primary_weld_current__fft_{lo:g}_{hi:g}hz_rel")] for lo, hi in ef.FFT_BANDS_HZ]
    assert int(np.argmax(bands)) == 3  # 1-2 Hz
    assert bands[3] > 0.8


def test_short_arcs_give_nan_spectra_not_errors():
    v = ef.weld_features(_table(), np.arange(5))
    names = ef.weld_feature_names()
    assert np.isnan(v[names.index("primary_weld_current__fft_log_power")])


def test_arc_rows_is_union_of_arc_windows():
    windows = [{"region_hint": "pre_arc", "first_index": 0, "end_index": 9},
               {"region_hint": "arc", "first_index": 5, "end_index": 14},
               {"region_hint": "arc", "first_index": 10, "end_index": 19},
               {"region_hint": "arc", "first_index": None, "end_index": None}]
    assert ef.arc_rows(windows).tolist() == list(range(5, 19))


def test_normalizer_uses_train_statistics_and_zeroes_nan():
    norm = ab.TrainNormalizer().fit(np.array([[1.0, np.nan], [3.0, np.nan]]))
    z = norm.transform(np.array([[5.0, 7.0], [np.nan, 1.0]]))
    assert z[0, 0] == pytest.approx(3.0)  # (5 - 2) / 1
    assert z[1, 0] == 0 and z[0, 1] == 0 and z[1, 1] == 0


def test_isolation_forest_ranks_outliers_higher():
    rng = np.random.default_rng(1)
    train = rng.normal(0, 1, (300, 4))
    score = ab.isolation_forest(train, seed=0)
    s = score(np.array([[0, 0, 0, 0], [8, 8, 8, 8]], dtype=float))
    assert s[1] > s[0]


def _toy():
    eps = [f"e{i}" for i in range(12)]
    category = dict(zip(eps, ["Good"] * 6 + ["Warping"] * 3 + ["Porosity"] * 3))
    split = dict(zip(eps, ["TRAIN", "TRAIN", "VALIDATION", "VALIDATION", "TEST", "TEST"] + ["TEST"] * 6))
    recipe = dict(zip(eps, ["r1"] * 5 + ["r2"] + ["r2", "r2", "r9"] + ["r3"] * 3))
    return eps, category, split, recipe


def test_contract_metrics_perfect_separation():
    eps, category, split, recipe = _toy()
    scores = {e: (0.0 if category[e] == "Good" else 1.0) for e in eps}
    m = ab.contract_metrics(scores, category, split, recipe)
    assert m["test_auc"] == 1.0 and m["test_auc/Warping"] == 1.0 and m["test_auc/Porosity"] == 1.0
    assert m["test_false_alarm_rate"] == 0.0 and m["test_recall/Porosity"] == 1.0
    assert m["n_test"] == 8 and m["n_test_good"] == 2


def test_recipe_matched_pairs_only_same_recipe_on_test():
    eps, category, split, recipe = _toy()
    scores = {e: float(i) for i, e in enumerate(eps)}
    m = ab.recipe_matched(scores, category, split, recipe)
    # TEST Good with recipe r2: e5. Warping with r2: e6, e7 (e8 has r9, Porosity excluded).
    assert (m["recipe_matched_n_defect"], m["recipe_matched_n_good"]) == (2, 1)
    assert m["recipe_matched_auc"] == 1.0


def test_recipe_matched_is_nan_without_pairs():
    eps, category, split, recipe = _toy()
    recipe = {e: ("x" if category[e] == "Good" else "y") for e in eps}
    m = ab.recipe_matched({e: 0.0 for e in eps}, category, split, recipe)
    assert np.isnan(m["recipe_matched_auc"])


def test_nearest_good_recipe_is_zero_for_train_recipes():
    eps, category, split, _ = _toy()
    vec = {e: np.array([float(i % 3), 1.0]) for i, e in enumerate(eps)}
    d = ab.nearest_good_recipe_scores(vec, category, split)
    assert d["e0"] == 0.0 and d["e1"] == 0.0


def test_summarize_ignores_nan_seeds():
    s = ab.summarize([{"a": 1.0, "b": np.nan}, {"a": 3.0, "b": 2.0}])
    assert s["a"] == (2.0, 1.0, 2) and s["b"] == (2.0, 0.0, 1)
