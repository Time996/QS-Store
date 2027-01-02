"""Title-only CNINFO disclosure calendar. Offline features never request the network."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import requests

from ..intraday import START, END
from . import CORE, PRIMARY

URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
TYPES = ("category_ndbg_szsh;category_bndbg_szsh;category_yjdbg_szsh;category_sjdbg_szsh;"
         "category_yjygjxz_szsh;category_yjkbjxz_szsh;")
SCOPES = {"reports": (TYPES, ""), "corrections": ("", "更正")}
CONTRACT = dict(source=URL, start=START.isoformat(), end=END.isoformat(), scopes=SCOPES)

# Lookup aliases for the existing timing sample, not contemporaneous index membership.
# The resolved security code and organisation ID must match on every returned item.
ALIASES = {
    "002130": "沃尔核材", "002281": "光迅科技", "002463": "沪电股份", "002475": "立讯精密",
    "300308": "中际旭创", "300502": "新易盛", "600479": "千金药业", "000708": "中信特钢",
    "600182": "佳通", "000751": "锌业股份", "002132": "恒星科技", "601163": "三角轮胎",
    "000969": "安泰科技", "300002": "神州泰岳", "000758": "中色股份", "600993": "马应龙",
    "002400": "省广集团", "002254": "泰和新材", "300261": "雅本化学", "603906": "龙蟠科技",
    "600285": "羚锐制药", "600477": "杭萧钢构", "300618": "寒锐钴业", "000090": "天健集团",
    "300735": "光弘科技", "002607": "中公教育", "600171": "上海贝岭", "300339": "润和软件",
    "300857": "协创数据", "300476": "胜宏科技", "002195": "岩山科技", "300442": "润泽科技",
    "300458": "全志科技", "300223": "北京君正", "002080": "中材科技", "002436": "兴森科技",
}


def _path(folder, code):
    if not isinstance(code, str) or not re.fullmatch(r"(?:00|30|60|68)[0-9]{4}", code):
        raise ValueError("Unexpected mainland stock code")
    return Path(folder) / f"filings-{code}.json"


def _digest(data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def _fetch(session, code, org, category, term, page, start=START.isoformat(), end=END.isoformat()):
    body = dict(pageNum=page, pageSize=30, column="sse" if code.startswith("6") else "szse",
                tabName="fulltext", plate="", stock=f"{code},{org}" if org else "",
                searchkey=term, secid="", category=category, trade="", seDate=f"{start}~{end}",
                sortName="time", sortType="desc", isHLtitle="true")
    response = session.post(URL, data=body, timeout=30, allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200 or "application/json" not in response.headers.get("Content-Type", ""):
        raise ValueError("CNINFO did not return a search result")
    found = response.json()
    total = int(found["totalAnnouncement"])
    rows = found["announcements"] or []
    if total < 0 or len(rows) != min(30, total - (page - 1)*30):
        raise ValueError("Incomplete disclosure page")
    return total, rows


def _record(code, org, row):
    if (row["secCode"], row["orgId"]) != (code, org):
        raise ValueError("Unexpected issuer in search results")
    stamp = pd.Timestamp(row["announcementTime"], unit="ms", tz="UTC").tz_convert("Asia/Shanghai")
    if not START <= stamp.date() <= END:
        raise ValueError("Outside the frozen research window")
    title = re.sub(r"</?em>", "", row["announcementTitle"]).strip()
    return dict(id=str(row["announcementId"]), day=stamp.date().isoformat(), title=title)


def _snapshot(code, label, request):
    # Labels only discover a stable issuer ID. All history is fetched by code + ID.
    for year, term in ((2025, label), (2024, label), (2025, code)):
        _, found = request(code, None, "category_ndbg_szsh;", term, 1, f"{year}-01-01", f"{year}-05-31")
        identities = {r["orgId"] for r in found if r["secCode"] == code}
        if identities:
            break
    if len(identities) != 1:
        raise ValueError(f"Check the historical issuer alias for {code}")
    org = identities.pop()
    pages = {}
    for scope, (category, word) in SCOPES.items():
        total, data = request(code, org, category, word, 1)
        if total > 600 or (scope == "reports" and not total):
            raise ValueError("Unexpected disclosure count")
        for page in range(2, (total + 29)//30 + 1):
            check, rows = request(code, org, category, word, page)
            if check != total:
                raise ValueError("Disclosure index changed during collection")
            data.extend(rows)
        pages[scope] = dict(total=total, rows=[_record(code, org, row) for row in data])
    return dict(contract=CONTRACT, code=code, org=org, pages=pages)


def _validated(snapshot, code):
    if (snapshot["code"] != code or _digest(snapshot["contract"]) != _digest(CONTRACT)
            or not snapshot["org"] or set(snapshot["pages"]) != set(SCOPES)):
        raise ValueError("Wrong disclosure snapshot")
    records = {}
    for scope, page in snapshot["pages"].items():
        rows = page["rows"]
        if (len(rows) != page["total"] or len({r["id"] for r in rows}) != len(rows)
                or (scope == "reports" and not rows)):
            raise ValueError("Missing or duplicate disclosure page")
        for row in rows:
            if (not row["id"].isdigit() or not row["title"].strip()
                    or not START <= pd.Timestamp(row["day"]).date() <= END
                    or records.setdefault(row["id"], row) != row):
                raise ValueError("Invalid or conflicting filing")
    return sorted(records.values(), key=lambda r: (r["day"], r["id"]))


def _load(folder, code):
    doc = json.loads(_path(folder, code).read_text(encoding="utf8"))
    if doc["sha256"] != _digest(doc["data"]):
        raise ValueError("Changed disclosure snapshot")
    return _validated(doc["data"], code)


def collect(labels, folder):
    """Explicit, sequential public search. Stop on errors, never replace an existing capture."""
    Path(folder).mkdir(exist_ok=True, parents=True)
    last = 0.
    with requests.Session() as session:
        session.headers["Referer"] = "https://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search"

        def request(*args):
            nonlocal last
            time.sleep(max(0., last + 2 - time.monotonic()))
            last = time.monotonic()
            return _fetch(session, *args)

        for code, label in labels.items():
            path = _path(folder, code)
            if not path.exists():
                data = _snapshot(code, label, request)
                _validated(data, code)
                doc = dict(data=data, sha256=_digest(data))
                with path.open("x", encoding="utf8") as f:
                    json.dump(doc, f, ensure_ascii=False, sort_keys=True)
            print(code, len(_load(folder, code)), flush=True)


KINDS = ("regular", "revision", "forecast", "flash", "forecast_revision", "flash_revision")
AGES = ("regular", "forecast", "flash")
COLUMNS = tuple("filing_" + name for name in (*KINDS, *(name + "_age" for name in AGES)))
REPORT = re.compile(
    r"(?P<year>20[0-9]{2})年?(?P<period>第?[一三13]季(?:度)?(?:季度)?|半年度?|中期|年度?)(?:报告|报)"
)
FORECAST = re.compile(r"业绩(?:预告|预盈|预亏|预增|预减|预降|预损|续亏|扭亏|预计)")
REVISION = re.compile(r"更正|修正|修订|更新|补充后|补充公告|补充说明|勘误")
EXCLUDE = re.compile(r"英文|外文|H股公告|问询|监管|致歉|说明会|预约|延期|推迟|审计报告|董事会决议|独立意见")


def _classify(title):
    """One title can disclose a flash report and revise a forecast at once."""
    title = re.sub(r"\s+", "", unicodedata.normalize("NFKC", title))
    title = re.sub(r"2O(?=[0-9]{2}年)", "20", title)
    if EXCLUDE.search(title):
        return []
    # A cancellation marker can be appended by the archive later. Never erase the original.
    title = re.sub(r"\((?:已取消|更新前|补充前|修订前|更正前|修正前|原版)\)", "", title)
    flash = title.find("业绩快报")
    forecast = FORECAST.search(title)
    if flash >= 0 or forecast:
        labels = []
        if flash >= 0:
            part = title[:forecast.start()] if forecast and flash < forecast.start() else title
            labels.append(("flash_revision" if REVISION.search(part) else "flash", None))
        if forecast:
            part = title[:flash] if flash > forecast.start() else title
            labels.append(("forecast_revision" if REVISION.search(part) else "forecast", None))
        return labels
    match = REPORT.search(title)
    if not match:
        return []
    if REVISION.search(title):
        return [("revision", None)]
    if not re.fullmatch(r"(?:全文|正文|摘要|及其摘要|及摘要|中文版|\((?:中文版|全文|正文|摘要)\))*", title[match.end():]):
        return []
    term = match["period"]
    if re.search("[一1]", term):
        quarter = 1
    elif re.search("[三3]", term):
        quarter = 3
    else:
        quarter = 2 if term.startswith(("半", "中")) else 4
    return [("regular", (int(match["year"]), quarter))]


def _events(rows):
    """First observed release per reporting period, then separate dated amendments."""
    seen = set()
    events = set()
    for row in sorted(rows, key=lambda r: r["day"]):
        for kind, period in _classify(row["title"]):
            if kind == "regular":
                if period in seen:
                    continue
                seen.add(period)
            events.add((pd.Timestamp(row["day"]), kind))
    return sorted(events)


def _clock(dates, events):
    out = np.zeros((len(dates), len(COLUMNS)))
    for day, kind in events:
        if day < dates[0] and dates[0] > pd.Timestamp("2010-01-04"):
            raise ValueError("Use the complete exchange calendar before subsetting")
        # A date-only filing may be after the close. Never use the same session.
        i = dates.searchsorted(day, side="right")
        if i < len(dates):
            out[i, KINDS.index(kind)] = 1.
    session = np.arange(len(dates))
    for j, kind in enumerate(AGES, len(KINDS)):
        last = np.maximum.accumulate(np.where(out[:, KINDS.index(kind)] == 1, session, -1))
        out[:, j] = np.where(last >= 0, session - last, np.nan)
    # Pre-coverage periods must not masquerade as a long stretch of observed silence.
    observed = np.maximum.accumulate(out[:, :len(KINDS)].any(axis=1))
    out[~observed] = np.nan
    return out


def build(dates, codes, folder):
    """Use a complete exchange calendar. An exchange session need not be tradable in the name."""
    dates = pd.DatetimeIndex(dates)
    codes = list(codes)
    if (not codes or len(codes) != len(set(codes)) or not len(dates) or dates.tz is not None
            or not dates.is_monotonic_increasing or not dates.is_unique or not dates.equals(dates.normalize())
            or dates[0].date() < START or dates[-1].date() > END):
        raise ValueError("Unexpected disclosure calendar, codes or cutoff")
    values = [_clock(dates, _events(_load(folder, code))) for code in codes]
    index = pd.MultiIndex.from_product((codes, dates), names=["code", "date"])
    return pd.DataFrame(np.vstack(values), index=index, columns=COLUMNS)


def coverage(dates, codes, folder):
    """Public counts and a combined reproducibility checksum, without per-filing records."""
    codes = sorted(codes)
    panel = build(dates, codes, folder)
    snapshots = {code: _load(folder, code) for code in codes}
    combined = _digest(dict(contract=CONTRACT, records=snapshots,
                            dates=pd.DatetimeIndex(dates).strftime("%Y-%m-%d").tolist()))
    rows = []
    groups = {
        "all": codes,
        "primary": [code for code in codes if code == PRIMARY],
        "other_core": [code for code in codes if code in CORE and code != PRIMARY],
        "vintage": [code for code in codes if code not in CORE],
    }
    for name, members in groups.items():
        if not members:
            continue
        selected = panel.loc[panel.index.get_level_values("code").isin(members)]
        records = [(code, row) for code in members for row in snapshots[code]]
        labels = [(code, _classify(row["title"])) for code, row in records]
        periods = {(code, period) for code, items in labels for kind, period in items if kind == "regular"}
        flags = selected.iloc[:, :len(KINDS)]
        rows.append(dict(group=name, stocks=len(members), titles=len(records),
                         unclassified=sum(not items for _, items in labels), report_periods=len(periods),
                         sessions=len(selected), observed_sessions=int(flags.iloc[:, 0].count()),
                         event_sessions=int(flags.eq(1).any(axis=1).sum()),
                         **{kind: int(flags["filing_" + kind].sum()) for kind in KINDS}))
    return pd.DataFrame(rows), combined


def compare_dates(reference, codes, folder):
    """Aggregate only. Never backdate financial values using a filing's earlier title."""
    codes = list(codes)
    ref = reference.loc[reference.stock_code.isin(codes), ["stock_code", "stat_date", "pub_date"]].copy()
    for column in ("stat_date", "pub_date"):
        ref[column] = pd.to_datetime(ref[column])
    ref = ref[ref.stat_date.between(str(START), str(END)) & ref.pub_date.between(str(START), str(END))]
    earliest = {}
    for code in codes:
        for row in _load(folder, code):
            for kind, period in _classify(row["title"]):
                if kind == "regular" and period[0] >= START.year:
                    year, quarter = period
                    end = pd.Timestamp(year, quarter * 3, 1) + pd.offsets.MonthEnd(0)
                    earliest.setdefault((code, end), pd.Timestamp(row["day"]))
    first = pd.DataFrame([(c, p, d) for (c, p), d in earliest.items()],
                         columns=["stock_code", "stat_date", "first_date"])
    if first.empty:
        raise ValueError("No dated reports to compare")
    joint = first.merge(ref, on=["stock_code", "stat_date"], how="outer", validate="one_to_one")
    return dict(official=len(first), reference=len(ref), same=int((joint.first_date == joint.pub_date).sum()),
                later_reference=int((joint.first_date < joint.pub_date).sum()),
                earlier_reference=int((joint.first_date > joint.pub_date).sum()),
                reference_only=int(joint.first_date.isna().sum()), official_only=int(joint.pub_date.isna().sum()))
