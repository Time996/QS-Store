import json
import unittest

import numpy as np
import pandas as pd

from quantlab.crossmarket.index_data import ANCHOR, fund_returns, index_returns, field
from quantlab.crossmarket.index_review import metrics,paired
from quantlab.crossmarket.private_nav import compare, verify


class ReferenceTests(unittest.TestCase):
    def test_anchor_required_and_no_weekend_padding(self):
        dates=pd.DatetimeIndex(["2020-01-02","2020-01-03"])
        rows=[dict(tradeDate=d,indexCode="000852",close=c)
              for d,c in zip(["20191231","20200102","20200103"],[100.,103.,110.])]
        r,_=index_returns({"code":"200","data":rows},"000852",dates)
        self.assertAlmostEqual(r.iloc[0],.03)
        rows[0]["tradeDate"]="20200101"
        with self.assertRaises(ValueError):
            index_returns({"code":"200","data":rows},"000852",dates)

    def test_quarter_end_weekend_only_and_no_js_eval(self):
        days=pd.DatetimeIndex([ANCHOR,"2022-12-30","2022-12-31","2023-01-03"])
        changes=[0.,1.,.1,1.]
        values=np.cumprod(1+np.array(changes)*.01)
        def text(dates):
            rows=[dict(x=d.tz_localize("Asia/Shanghai").value//10**6,y=v,equityReturn=z,unitMoney="")
                  for d,v,z in zip(dates,values,changes)]
            return 'var fS_code="000478";var fS_name="ETF";var Data_netWorthTrend='+json.dumps(rows)+';'
        r,meta=fund_returns(text(days),"000478",days[[1,3]])
        self.assertEqual(meta["offcalendar"],1)
        self.assertAlmostEqual(r.iloc[-1],1.001*1.01-1)
        with self.assertRaises(ValueError):
            fund_returns(text(days),"000478",days[[1,3]].insert(1,pd.Timestamp("2023-01-02")))
        with self.assertRaises(ValueError):
            field("var fS_name=eval('test')","fS_name")

    def test_relative_wealth_and_joint_intervals(self):
        t=pd.bdate_range("2021-01-01",periods=280)
        b=pd.Series(np.sin(np.arange(len(t)))*.02,index=t)
        s=.6*b+.0004
        f=metrics(s,b)
        self.assertAlmostEqual(1+f["annual_relative"],(1+f["annual"])/(1+f["benchmark_annual"]))
        self.assertAlmostEqual(f["beta"],.6)
        self.assertEqual(f["days"],280)
        sample=paired([("a","b",s,b)],trials=99)
        self.assertLess(sample.sim_lo.iloc[0],sample.sim_hi.iloc[0])
        with self.assertRaises(ValueError):
            metrics(s.iloc[::-1],b)

    def test_private_common_valuation_grid(self):
        t=pd.bdate_range("2022-01-03",periods=20)
        sim=pd.DataFrame({"a":np.repeat(.001,20)},index=t)
        b=pd.DataFrame({"H00905":np.zeros(20),"H00852":np.zeros(20)},index=t)
        f=pd.DataFrame(dict(manager="test",product="p1",benchmark="H00905",date=t[[0,5,15]],
                            net_nav=[1.,1.01,1.02]))
        row=compare(f,sim,b).iloc[0]
        self.assertEqual(row.market_days,15)
        self.assertEqual(row.max_gap,10)
        self.assertAlmostEqual(row.relative_annual,(1.001**15/1.02)**(252/15)-1)
        with self.assertRaises(ValueError):
            verify(pd.concat([f,f]))
        with self.assertRaises(ValueError):
            verify(f.assign(product="=TEST"))
        with self.assertRaises(ValueError):
            compare(f.assign(date=[t[0],pd.Timestamp("2022-01-08"),t[-1]]),sim,b)
