import numpy as np
import pandas as pd
import pytest

from quantlab.pipeline.ml_selection import mature_targets, rank01


def sample():
    rows = pd.DataFrame({
        "date": ["2024-05-31"] * 3 + ["2024-04-30"] * 2,
        "code": ["a", "b", "c", "a", "b"],
        "fwd_20": [.02, .03, .35, .09, .09],
        "vol_20": [.1, .2, .3, .4, .5],
    })
    rows["_target"] = rows.groupby("date")["fwd_20"].rank(pct=True) - .5
    end = rows[["date", "code"]].assign(
        label_end=["2024-06-26", "2024-06-27", "2024-07-01", "2024-05-31", "2024-05-31"])
    return rows, end


def test_moving_an_unmatured_outcome_cannot_change_its_peers():
    rows, end = sample()
    good = mature_targets(rows, end, "2024-06-28")
    assert good["code"].tolist() == ["a", "b", "a", "b"]
    np.testing.assert_allclose(good["_target"], [0., .5, .25, .25])
    np.testing.assert_allclose(good["vol_20"], [.1, .2, .4, .5])
    # Reproduce the original failure. Dropping the third row after ranking
    # would have left a different label for both stocks.
    assert not np.allclose(rows["_target"].iloc[:2], good["_target"].iloc[:2])
    rows.loc[2, "fwd_20"] = -.75
    rows.loc[:2, "_target"] = rank01(rows["fwd_20"].iloc[:3]) - .5
    pd.testing.assert_frame_equal(good, mature_targets(rows, end, "2024-06-28"))


def test_maturity_is_strict_and_undefined_or_infinite_observations_are_removed():
    rows, end = sample()
    rows.loc[3, "fwd_20"] = np.inf
    end.loc[4, "label_end"] = None
    x = mature_targets(rows, end, "2024-06-27")
    assert len(x) == 1 and x["_target"].iloc[0] == .5
    assert mature_targets(rows, end, "2024-05-01").empty


def test_complete_cohorts_keep_the_original_training_ranks():
    rows, end = sample()
    x = mature_targets(rows, end.iloc[::-1], "2024-12-31")
    pd.testing.assert_series_equal(x["_target"], rows["_target"])


def test_key_multiplication_and_backwards_label_clocks_are_rejected():
    rows, end = sample()
    with pytest.raises(ValueError):
        mature_targets(rows, pd.concat([end, end.iloc[:1]]), "2024-12-31")
    end.loc[0, "label_end"] = "2024-05-31"
    with pytest.raises(ValueError, match="dates"):
        mature_targets(rows, end, "2024-12-31")
