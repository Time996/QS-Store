"""Download a dated snapshot for the fixed stock pool, without touching quant.db."""
import json
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"


def download(root):
    stocks = json.loads((root / "config/universe.json").read_text(encoding="utf8"))["stocks"]
    frames = []
    for stock in stocks:
        code = stock["symbol"]
        key = ("sh" if code.startswith("6") else "sz") + code
        for attempt in range(3):
            try:
                r = requests.get(URL, params={"param": f"{key},day,,,640,qfq"}, timeout=12)
                r.raise_for_status()
                data = r.json()["data"][key]
                bars = data.get("qfqday") or data["day"]
                frame = pd.DataFrame([row[:6] for row in bars],
                                     columns=["date","open","close","high","low","volume"])
                if frame.empty or frame.date.duplicated().any():
                    raise ValueError("invalid date coverage")
                frames.append(frame.assign(code=code))
                print(code, len(frame), frame.date.max(), flush=True)
                break
            except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
                if attempt == 2:
                    print(code, exc, flush=True)
                time.sleep(1)
        time.sleep(.25)
    if len(frames) != len(stocks):
        raise RuntimeError("股票池下载不完整，保留原文件")
    path = root / "data/research/daily.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(path, index=False)


if __name__ == "__main__":
    download(Path(__file__).resolve().parents[1])
