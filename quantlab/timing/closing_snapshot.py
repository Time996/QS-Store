"""Check two end-of-session sources. Keep raw responses, observations and timestamps private."""
from __future__ import annotations

import argparse
from calendar import monthrange
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import re

from ..intraday.sources import digest
from . import CORE, ROOT

LOCAL = timezone(timedelta(hours=8))
SEALED = date(2026, 12, 21), date(2026, 12, 25)
NAMES = ",".join("sz"+code for code in CORE)
URLS = {"qq": "https://qt.gtimg.cn/q="+NAMES, "sn": "https://hq.sinajs.cn/list="+NAMES}
PRIVATE = ROOT.parent / "prospective"
CALENDAR = "https://www.szse.cn/api/report/exchange/onepersistenthour/monthList?month="


def eligible(day):
    if (day.weekday() >= 5 or SEALED[0] <= day <= SEALED[1]):
        raise ValueError("Weekend or reserved date")


def local_time(value):
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise ValueError("Missing observation time zone")
    return instant.astimezone(LOCAL)


def check_clock(now):
    if now.tzinfo is None:
        raise ValueError("Missing collection time zone")
    now = now.astimezone(LOCAL)
    eligible(now.date())
    if now.time() < time(16):
        raise ValueError("Only collect completed trading days after 16:00 Shanghai")
    return now.date()


def month_sessions(source, month):
    """Exchange calendar only. It carries no prices, scores or trading outcomes."""
    first = date.fromisoformat(month+"-01")
    days = monthrange(first.year, first.month)[1]
    calendar = json.loads(source)["data"]
    valid = set()
    if len(calendar) != days:
        raise ValueError("Incomplete exchange calendar")
    for offset, record in enumerate(calendar):
        day = first + timedelta(days=offset)
        if record["jyrq"] != day.isoformat() or record["jybz"] not in ("0", "1"):
            raise ValueError("Wrong exchange calendar")
        if record["jybz"] == "1":
            if day.weekday() >= 5:
                raise ValueError("Unexpected weekend session")
            valid.add(day)
    return sorted(valid)


def exchange_clock(folder, day, *, download=False):
    eligible(day)
    # Some forward dates need only two months. Require complete, contiguous calendar
    # coverage for the prior 20 and the following six trading sessions.
    now = day.replace(day=1)
    periods = [(now - timedelta(days=1)).strftime("%Y-%m"), now.strftime("%Y-%m"),
               (now + timedelta(days=32)).strftime("%Y-%m")]
    days = []
    checks = {}
    for month in periods:
        path = folder / (month+".json")
        if (month != periods[1] and not path.is_file() and not download):
            continue
        if not path.is_file() and download:
            import requests
            r = requests.get(CALENDAR+month, timeout=15)
            r.raise_for_status()
            month_sessions(r.content, month)
            folder.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as f:
                f.write(r.content)
        days.extend(month_sessions(path.read_bytes(), month))
        checks[month] = digest(path)
    if day not in days:
        raise ValueError("No exchange session for quote")
    at = days.index(day)
    if at < 20 or at+6 >= len(days):
        raise ValueError("Insufficient session dates")
    return days[at-20:at+7], checks


def fetch(folder):
    """Use current snapshots only. No date override or rolling multi-day endpoints."""
    import requests

    day = check_clock(datetime.now(LOCAL))
    target = folder/day.isoformat()
    target.mkdir(parents=True, exist_ok=False)
    for key, url in URLS.items():
        with requests.get(url, headers={"Referer": "https://finance.sina.com.cn/"}, timeout=15) as response:
            response.raise_for_status()
            now = datetime.now(LOCAL)
            if day != check_clock(now):
                raise ValueError("Collection crossed midnight")
            data = dict(time=now.isoformat(), date=response.headers.get("Date"), url=url,
                        payload=response.content.decode("gb18030"))
            validate_source(key, data, day)
            with (target / (key+".json")).open("x", encoding="utf8") as fh:
                json.dump(data, fh, ensure_ascii=False)
    return target


def validate_source(source, record, day):
    at = local_time(record["time"])
    if day != check_clock(at) or record["url"] != URLS[source] or not record["date"]:
        raise ValueError("Source, timestamp or date mismatch")
    header = parsedate_to_datetime(record["date"])
    if (header.tzinfo is None or abs((at-header).total_seconds()) > 300
            or header.astimezone(LOCAL).date() != day):
        raise ValueError("Stale HTTP clock")
    return at


def positive(v):
    x = Decimal(v)
    if not x.is_finite() or x <= 0:
        raise ValueError("Nonpositive quote")
    return x


def fen(v):
    x = positive(v)*100
    if x != int(x):
        raise ValueError("Invalid share tick")
    return int(x)


@dataclass(frozen=True)
class Close:
    code: str
    open: float
    previous: float
    close: float
    high: float
    low: float
    shares: int
    amount: float
    time_qq: str
    time_sn: str
    share_difference: int
    amount_difference: float


def rows(key, payload):
    prefix, sep = ("v_", "~") if key == "qq" else ("var hq_str_", ",")
    result = {}
    for item in payload.strip().splitlines():
        row = re.fullmatch(prefix+r'sz(\d{6})="([^"]*)";?', item.strip())
        if not row or row[1] in result or row[1] not in CORE:
            raise ValueError("Unexpected or repeated quote")
        result[row[1]] = row[2].split(sep)
    return result


def match(code, a, b, clocks):
    """QQ quotes are in rounded 100-share lots, Sina quantities are individual shares."""
    if (len(a) < 37 or len(b) < 33 or code != a[2] or not a[1] or a[1] != b[0]
            or b[32] != "00" or "ST" in a[1].upper() or "退" in a[1]):
        raise ValueError("Missing, suspended or abnormal stock")
    prints = []
    for stamp, fmt, at in ((a[30], "%Y%m%d%H%M%S", clocks["qq"]),
                           (b[30]+" "+b[31], "%Y-%m-%d %H:%M:%S", clocks["sn"])):
        t = datetime.strptime(stamp, fmt).replace(tzinfo=LOCAL)
        if t.date() != at.date() or t.time() < time(15) or t > at:
            raise ValueError("Wrong or incomplete session")
        prints.append(t.isoformat())
    quotes = [fen(a[i]) for i in (5, 4, 3, 33, 34)]
    opening, prior, closing, high, low = quotes
    if (quotes != [fen(v) for v in b[1:6]] or low > min(opening, closing)
            or high < max(opening, closing)):
        raise ValueError("Different or impossible prices")
    price, lots, amount = a[35].split("/")
    shares, money = int(b[8]), positive(b[9])
    gap = abs(int(lots)*100-shares)
    delta = abs(positive(amount)-money)
    if (shares <= 0 or gap > 50 or delta > Decimal(".5") or fen(price) != closing
            or int(lots) != int(a[6]) or int(lots) != int(a[36])
            or not low*shares <= money*100 <= high*shares):
        raise ValueError("Inconsistent activity or turnover units")
    return Close(code, *(v / 100. for v in quotes), shares, float(money), *prints, gap, float(delta))


def inspect(folder, day):
    eligible(day)
    bundles, clocks, checks = {}, {}, {}
    for key in URLS:
        path = folder / (key+".json")
        record = json.loads(path.read_text(encoding="utf8"))
        clocks[key] = validate_source(key, record, day)
        bundles[key] = rows(key, record["payload"])
        checks[key] = digest(path)
    if abs((clocks["qq"]-clocks["sn"]).total_seconds()) > 300:
        raise ValueError("Sources not collected together")
    accepted, invalid = {}, {}
    for code in CORE:
        try:
            accepted[code] = match(code, bundles["qq"].get(code, []), bundles["sn"].get(code, []), clocks)
        except (ValueError, InvalidOperation, OverflowError) as e:
            invalid[code] = str(e)
    return dict(day=day.isoformat(), fetched_at=max(clocks.values()).isoformat(), sources=checks,
                closes={k: asdict(v) for k, v in accepted.items()}, rejected=invalid)


def summary(snapshot):
    observations = list(snapshot["closes"].values())
    return dict(day=snapshot["day"], expected=len(CORE), verified=len(observations),
                rejected=len(snapshot["rejected"]),
                max_difference_shares=max((v["share_difference"] for v in observations), default=None),
                max_difference_yuan=max((v["amount_difference"] for v in observations), default=None))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=PRIVATE)
    p.add_argument("--collect", action="store_true", help="Read today's public closing data into a new directory")
    args = p.parse_args()
    path = fetch(args.folder) if args.collect else args.folder
    record = inspect(path, date.fromisoformat(path.name))
    days, _ = exchange_clock(path.parent/"calendar", date.fromisoformat(path.name), download=args.collect)
    print(json.dumps(summary(record), ensure_ascii=False))
    print("Slow input through", days[0], "entry", days[21], "five sessions later", days[-1])
