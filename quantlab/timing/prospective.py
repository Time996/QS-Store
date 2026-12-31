"""One immutable-by-convention, local-only research forecast per verified market close."""
from __future__ import annotations

import argparse
from datetime import date, datetime, time
import json
from pathlib import Path

from ..intraday.sources import digest
from . import CORE, ROOT
from . import closing_snapshot as source, closing_model as model


def clock(snapshot, days, stamp):
    if len(days) != 27 or sorted(set(days)) != days or days[20].isoformat() != snapshot["day"]:
        raise ValueError("Invalid exchange schedule")
    for key in (days[0], days[20], days[21], days[-1]):
        source.eligible(key)
    observed = source.local_time(snapshot["fetched_at"])
    deadline = datetime.combine(days[21], time(9, 15), tzinfo=source.LOCAL)
    if (stamp.tzinfo is None or observed.date() != days[20] or observed > stamp or stamp >= deadline):
        raise ValueError("Cannot backdate a forecast or write after the opening auction started")


def build(root, folder):
    """A reproduction has no issue time. Only issue() can create a forward observation."""
    day = date.fromisoformat(folder.name)
    snapshot = source.inspect(folder, day)
    days, months = source.exchange_clock(folder.parent/"calendar", day)
    series = model.history(root)
    data = {k: model.examples(d, "joint") for k, d in series.items()}
    fit = model.fit(data, day.year)
    decisions = []
    for code in CORE:
        if code in snapshot["rejected"]:
            decisions.append(dict(code=code, status="unavailable", reason=snapshot["rejected"][code]))
            continue
        try:
            now = model.point(series[code], snapshot["closes"][code], days[0], day, "joint")
        except ValueError as exc:
            decisions.append(dict(code=code, status="unavailable", reason=str(exc)))
            continue
        score = round(float(fit.score(now).iloc[0]), 12)
        decisions.append(dict(code=code, status=model.decision(score), score=score))
    artifact = dict(schema=1, scope="research_only", test="next_1006_to_fifth_1006",
                    day=str(day), background=str(days[0]), entry=str(days[21]), maturity=str(days[-1]),
                    fetched_at=snapshot["fetched_at"], inputs=snapshot["sources"], calendar=months,
                    sessions=digest(root/"sessions.parquet"),
                    code={k.name: digest(k) for k in (Path(model.__file__), Path(source.__file__), Path(__file__))},
                    fit_counts=fit.counts, last_label=str(fit.last_outcome.date()), features=list(fit.columns),
                    records=decisions)
    return artifact, days


def private_log(folder):
    return folder / "forecast.json"


def issue(root, folder):
    path = private_log(folder)
    if path.exists():
        raise FileExistsError("An observation already exists. Use --verify instead.")
    result, days = build(root, folder)
    stamp = datetime.now(source.LOCAL)
    clock(result, days, stamp)
    result["created_at"] = stamp.isoformat()
    document = json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    with path.open("x", encoding="utf8") as f:
        f.write(document)
    return result


def verify(root, folder):
    record = json.loads(private_log(folder).read_text(encoding="utf8"))
    calculated, days = build(root, folder)
    clock(record, days, source.local_time(record["created_at"]))
    if record != dict(calculated, created_at=record["created_at"]):
        raise ValueError("Observation, data or code changed since issue")
    return record


def aggregate(record):
    issued = [x["status"] for x in record["records"]]
    return {**{k: record[k] for k in ("day", "background", "created_at", "last_label", "entry", "maturity")},
            "n": len(issued), "missing": issued.count("unavailable"), "state": "unscored"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--folder", type=Path, required=True, help="Local YYYY-MM-DD folder with both snapshots")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--issue", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = (issue if args.issue else verify)(args.root, args.folder)
    print(json.dumps(aggregate(result), ensure_ascii=False))
