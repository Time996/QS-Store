from datetime import date

import numpy as np
import pandas as pd
import pytest

from quantlab.brokerage import Audit, Tariff, charges, effective, rates, round_trip
from quantlab.timing.execution import Assumptions, cost


@pytest.mark.parametrize(("day", "transfer", "tax"), [
    ("2022-04-28", .2, 10.), (date(2022, 4, 29), .1, 10.),
    (pd.Timestamp("2023-08-25"), .1, 10.), ("2023-08-28", .1, 5.),
    ("2023-08-27T16:00:00+00:00", .1, 5.),
])
def test_tariff_changes(day, transfer, tax):
    assert rates(day) == (transfer, tax)
    cfg = Assumptions()
    for v in (2000., -8700., -154000., 1.e6):
        charged = charges(v, 1.e8, day, cfg)
        assert charged.transfer == pytest.approx(abs(v) * transfer / 10000.)
        assert charged.stamp == pytest.approx(max(-v, 0.) * tax / 10000.)
        assert charged.total == pytest.approx(cost(v, 1.e8, tax, effective(cfg, day)))
    assert cfg.commission_bp == 2.5 and cfg.slippage_bp == 5.


def test_ticket_floor_and_round_trip():
    pair = round_trip(100000., 1.e8, "2026-01-05")
    assert pair.loc["buy", "explicit"] == 16
    assert pair.loc["sell", "explicit"] == 66
    assert pair.loc["both", "explicit"] == 82
    assert pair.loc["both", "total"] > 182.
    split = round_trip(100000., 1.e8, "2026-01-05", 10)
    assert split.loc["both", "explicit"] == pytest.approx(152.)
    assert split.loc["both", "commission"] == 100.
    assert charges(0., np.nan, "2026-01-05", Assumptions()).total == 0.


def test_auditor_rebuilds_day_without_rate_drift():
    cfg = Assumptions()
    audit = Audit(cfg, Tariff(), 2.)
    for d in ("2022-04-28", "2022-04-29", "2023-08-28", "2026-12-10"):
        today = audit.terms(d)
        assert today.slippage_bp == 5 + rates(d)[0]
        for v in (0., -10000., 100000.):
            audit.fill(v, 1.e8, d, 2. * cost(v, 1.e8, rates(d)[1], today))
    mix = audit.totals()
    assert audit.tickets == 8 and mix["floor_hits"] == 4
    assert mix["floor_cost"] == pytest.approx(28.)
    assert mix["commission"] == pytest.approx(160.)
    assert mix["stamp"] == pytest.approx(60.)
    with pytest.raises(ArithmeticError):
        audit.fill(100., 1.e8, "2026-12-10", 5.)


def test_invalid_inputs_fail_closed():
    for day in (None, pd.NaT, "2012-01-01"):
        with pytest.raises(ValueError):
            rates(day)
    for args in ((-1., 5.), (35., 5.), (1., -1.), (np.nan, 5.)):
        with pytest.raises(ValueError):
            Tariff(*args)
    for amount, adv, tickets in ((1., 0., 1), (1., 1., 0), (1., 1., 1.2), (np.nan, 1., 1)):
        with pytest.raises(ValueError):
            round_trip(amount, adv, "2023-11-01", tickets)


def test_extra_ranking_does_not_move_old_exit_rule():
    from quantlab.crossmarket.accounts import METHODS, allocation

    frame = pd.DataFrame(dict(sid=[0, 1], network=[-.2, .2], fusion=[-.7, -.5],
                              turnover_control=[.9, 0.], other=[1., -1.]))
    state = np.array([False, True, False])
    previous, before = allocation(frame, 3, state)
    current, after = allocation(frame, 3, state, extra=("other",))
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(previous, current[:len(METHODS)])
    np.testing.assert_array_equal(current[-1], [.9, .1, 0.])
    with pytest.raises(ValueError):
        allocation(frame, 3, state, extra=("half",))
