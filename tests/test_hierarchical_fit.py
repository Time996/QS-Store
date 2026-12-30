from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from quantlab.crossmarket.contextual import mature_styles, peers, targets
from quantlab.crossmarket.hierarchical_fit import indices, verify
from quantlab.crossmarket.hierarchy import EXPERTS, HEADS, INPUTS, forecast, train, unpack
from quantlab.crossmarket.perception import MISSING, N_PATH, STEPS, WIDTH


def test_attribute_peer_mean_excludes_future_and_self():
    size = np.array([.9, .9, .9, -.9])
    values = np.array([[.6, -1.], [.3, .8], [0., np.nan], [1., .2]])
    x = peers(size, size, values)
    np.testing.assert_allclose(x[0], [.3/10., .8/9.])
    np.testing.assert_array_equal(x[-1], [0., 0.])
    values[0] = 200.
    np.testing.assert_array_equal(x[0], peers(size, size, values)[0])
    with pytest.raises(ValueError):
        peers(size, size*np.nan, values)


def test_mature_only_before_today_and_trailing_window():
    clocks = np.array([25, 26, 30, 31, 40])
    dates = np.array([5, 10, 30])
    x = np.array([[.1], [-.2], [np.nan]])
    trend = mature_styles(clocks, dates, x, lookback=1)
    np.testing.assert_allclose(trend[:, 0], np.tanh([0., .8, .8, -1.6, -1.6]))
    x[-1] = 25.
    np.testing.assert_array_equal(trend, mature_styles(clocks, dates, x, lookback=1))
    with pytest.raises(ValueError):
        mature_styles(clocks[::-1], dates, x)


def test_targets_preserve_unknown_and_relative_labels():
    x = pd.DataFrame(dict(t=[1, 1, 2, 3], r20=[.4, -.08, .08, np.nan],
                          y5=[1., -1., 0., .1], y20=[1., -1., 0., np.nan]))
    result = targets(x)
    np.testing.assert_allclose(result[:, 2], [2., -2., 0., np.nan])
    np.testing.assert_allclose(result[:, 3], [0., 1., 0., np.nan])
    assert np.isfinite(result[-1, 0])


def test_ablations_remove_exact_inputs():
    raw = torch.full((3, INPUTS), 77, dtype=torch.int8)
    raw[:, :5] = MISSING
    x, a, c = unpack(raw, "full")
    assert x.shape[1] == len(STEPS)
    assert torch.count_nonzero(x[:, 0, :6]) == 0
    for change, sl in (("no_tape", slice(N_PATH, WIDTH-4)),
                       ("no_events", slice(WIDTH-4, WIDTH)),
                       ("no_context", slice(INPUTS-c.shape[1], INPUTS))):
        changed = raw.clone()
        changed[:, sl] = -16
        for first, second in zip(unpack(raw, change), unpack(changed, change), strict=True):
            torch.testing.assert_close(first, second)
    brief = unpack(raw, "short")[0]
    torch.testing.assert_close(brief[:, :2], x[:, :2])
    assert torch.count_nonzero(brief[:, 2:]) == 0 and torch.count_nonzero(x[:, 2:]) > 0
    with pytest.raises(ValueError):
        unpack(raw[:, :-1], "full")


def test_real_forward_backward_and_head_semantics():
    rng = np.random.default_rng(3)
    x = rng.integers(-127, 128, size=(48, INPUTS), dtype=np.int8)
    y = rng.uniform(-1., 1., size=(len(x), 4)).astype("float32")
    y[:, -1] = y[:, -1] > .5
    model = train(x, y, np.arange(len(x))//24, 19, "full", epochs=1)
    full = forecast(model, x, "full")
    single = forecast(model, x, "single")
    np.testing.assert_allclose(single[:, 0], full[:, 1], atol=1.e-6)
    assert full.shape == (len(x), len(HEADS)+len(STEPS)+EXPERTS)
    assert np.all((full[:, 3] > 0) & (full[:, 3] < 1))
    for segment in (full[:, 4:4+len(STEPS)], full[:, -EXPERTS:]):
        np.testing.assert_allclose(segment.sum(axis=1), np.ones(len(x)), atol=1.e-6)
    # Evaluation of one name is independent of other names in its inference minibatch.
    np.testing.assert_allclose(full[0], forecast(model, x[:1], "full")[0], atol=1.e-6)
    x[1:] = -127
    np.testing.assert_allclose(full[0], forecast(model, x, "full")[0], atol=1.e-6)
    bad = y.copy()
    bad[-1, 1] = np.nan
    with pytest.raises(ValueError):
        train(x, bad, np.arange(len(x)), 19, "full", epochs=1)


def test_time_split_and_receipt(tmp_path):
    m = SimpleNamespace(dates=pd.bdate_range("2019-01-01", "2021-01-01"))
    keys = pd.DataFrame(dict(t=np.arange(len(m.dates))))
    fit, predict, receipt = indices(m, keys, 2020)
    assert fit.max()+20 < predict.min()
    assert receipt["latest_label"] < receipt["first_test"]
    (tmp_path/"full_19.json").write_text('{"source": {}, "fold": {}}')
    with pytest.raises(ValueError):
        verify(tmp_path, "full_19", {}, receipt)
