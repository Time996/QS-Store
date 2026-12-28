"""Recompute 002130 trades from the daily summaries included in the research pack."""
import pandas as pd
from .wall_study import REPORT, evaluate
from .wall_report import render


def run():
    panel=pd.read_csv(REPORT/'coverage.csv',index_col='date')
    prices=pd.read_csv(REPORT/'prices.csv',index_col='date')
    evaluate(prices,panel[panel.usable])
    render()


if __name__=='__main__':
    run()
