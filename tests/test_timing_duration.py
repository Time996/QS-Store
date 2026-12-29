import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quantlab.timing.duration import age, targets


class DurationTests(unittest.TestCase):
    def test_recovery_begins_new_window_even_after_gap(self):
        idx = pd.bdate_range("2021-01-01", periods=9)
        x = pd.Series([.55, .10, np.nan, .55, np.nan, .55, .11, .55, .55], index=idx)
        np.testing.assert_allclose(age(x), [np.nan, np.nan, np.nan, 0., 1., 2., 3., 0., 1.])
        with self.assertRaises(ValueError):
            age(x.iloc[::-1])

    def test_targets_expire_on_sixth_session_and_respect_alert(self):
        idx = pd.bdate_range("2021-01-01", periods=320)
        prices = pd.DataFrame(dict(close=10.+np.arange(len(idx))*.01, factor=1.), index=idx)
        weight = pd.Series(.55, index=idx)
        weight.iloc[289] = .10
        weight.iloc[303] = .11
        with patch("quantlab.timing.duration.rules", return_value=pd.DataFrame({"failure":weight})):
            signals = targets(prices, weight)
            prices.iloc[300:, 0] *= 2
            changed = targets(prices, weight)
        self.assertTrue(signals.front5.iloc[290:295].eq(.55).all())
        self.assertTrue(signals.front5.iloc[295:303].eq(.275).all())
        self.assertAlmostEqual(signals.park5.iloc[295], .1)
        self.assertAlmostEqual(signals.boost5.iloc[303], .11)
        self.assertAlmostEqual(signals.boost5.iloc[304], .75)
        pd.testing.assert_frame_equal(signals.iloc[:301], changed.iloc[:301])
        self.assertFalse(signals.inverse_vol.iloc[301:].equals(changed.inverse_vol.iloc[301:]))


if __name__ == "__main__":
    unittest.main()
