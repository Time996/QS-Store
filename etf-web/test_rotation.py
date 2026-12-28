import json
import unittest
import pandas as pd
import numpy as np
from rotation import trading_days, allocation, OUT


class RotationTest(unittest.TestCase):
    def test_quarter_end(self):
        frame=pd.DataFrame({'a':[.1,.02,.05]},index=['2023-12-29','2023-12-31','2024-01-02'])
        self.assertAlmostEqual(trading_days(frame).iloc[-1,0],1.02*1.05-1)

    def test_weights(self):
        w=allocation(8,np.arange(6),np.arange(6))
        np.testing.assert_allclose(w,[0,.2,.2,.2,.2,.2,0,0])

    def test_archive(self):
        data=json.loads((OUT/'rotation.json').read_text())
        for row in data['history']:
            self.assertTrue(row['trained']<row['date']<row['entry']<row['exit'])
        self.assertEqual(len(data['robustness']),140)
        for row in data['stats']:
            if row['bp']==7.5:
                r=np.array([x[row['name']] for x in data['history']])
                self.assertAlmostEqual(np.prod(1+r)-1,row['total'])
                self.assertAlmostEqual((r.mean()+1-1.015**(20/252))*np.sqrt(252/20)/r.std(ddof=1),row['sharpe'])


if __name__=='__main__':
    unittest.main()
