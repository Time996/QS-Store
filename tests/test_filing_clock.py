import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from quantlab.timing.filing_clock import (
    COLUMNS, CONTRACT, _classify, _digest, _events, _fetch, _record, _snapshot, _validated, build,
    compare_dates, coverage,
)


CODE = "002130"
ORG = "issuer"


def record(ident, day, title):
    return {"id": str(ident), "day": day, "title": title}


def save(folder, rows, more=()):
    data = dict(contract=CONTRACT, code=CODE, org=ORG, pages={
        "reports": {"total": len(rows), "rows": rows},
        "corrections": {"total": len(more), "rows": list(more)},
    })
    path = Path(folder) / f"filings-{CODE}.json"
    path.write_text(json.dumps({"data": data, "sha256": _digest(data)}), encoding="utf8")
    return path


def result_row(ident=1, code=CODE):
    stamp = pd.Timestamp("2024-05-01 00:00", tz="Asia/Shanghai").value // 1_000_000
    return dict(secCode=code, orgId=ORG, announcementId=str(ident), announcementTime=stamp,
                announcementTitle="2024年第一季度报告<em>更正</em>公告")


class FilingClock(unittest.TestCase):
    def test_periods_variants_and_archive_markers(self):
        for suffix in ("", "（已取消）", "（更新前）", "（更正前）"):
            self.assertEqual(_classify("甲公司 2019年第三季度报告全文" + suffix), [("regular", (2019, 3))])
        self.assertEqual(_classify("2023年度报告摘要"), [("regular", (2023, 4))])
        self.assertEqual(_classify("2023年半年度报告"), [("regular", (2023, 2))])
        self.assertEqual(_classify("2O12年半年度报告"), [("regular", (2012, 2))])
        self.assertEqual(_classify("2024年一季度报告"), [("regular", (2024, 1))])
        self.assertEqual(_classify("2023年年度报告（补充后）"), [("revision", None)])
        self.assertEqual(_classify("关于2023年年度报告的补充更正公告"), [("revision", None)])
        for title in ("关于举行2023年度业绩说明会的公告", "2023年年度报告（英文版）",
                      "年度业绩预告问询函", "2024年第一季度报告延期公告", "2023年年度报告审计意见"):
            self.assertEqual(_classify(title), [])

    def test_announcement_direction_is_discarded_and_types_do_not_overwrite(self):
        for title in ("2024年业绩预告", "2024年业绩预增公告", "2024年业绩预亏公告"):
            self.assertEqual(_classify(title), [("forecast", None)])
        self.assertEqual(_classify("2020年度业绩快报及业绩预告修正公告"),
                         [("flash", None), ("forecast_revision", None)])
        self.assertEqual(_classify("关于修正2024年度业绩预告区间的公告"), [("forecast_revision", None)])
        self.assertEqual(_classify("2024年度业绩快报修正公告"), [("flash_revision", None)])

    def test_strict_next_session_first_period_only_and_future_revision(self):
        dates = pd.to_datetime(["2024-04-25", "2024-04-26", "2024-04-29", "2024-04-30",
                                "2024-05-06", "2024-05-07", "2024-05-08"])
        rows = [record(1, "2024-04-26", "2024年第一季度报告全文"),
                record(2, "2024-04-27", "2024年第一季度报告正文"),
                record(3, "2024-04-28", "2024年半年度业绩预告"),
                record(4, "2024-04-30", "2024年半年度业绩预告修正公告"),
                record(5, "2024-05-08", "2024年半年度业绩快报")]
        with TemporaryDirectory() as folder:
            save(folder, rows)
            base = build(dates, [CODE], folder)
            rows[0]["title"] += "（已取消）"
            revision = record(6, "2024-05-06", "2024年第一季度报告全文（更新后）")
            save(folder, rows + [revision], [revision])
            new = build(dates, [CODE], folder)
        self.assertEqual(base.index.names, ["code", "date"])
        self.assertEqual(list(base.columns), list(COLUMNS))
        self.assertTrue(base.iloc[:2].isna().all().all())
        self.assertEqual(base.iloc[2].filing_regular, 1)
        self.assertEqual(base.iloc[2].filing_forecast, 1)
        self.assertEqual(base.iloc[3].filing_regular_age, 1)
        self.assertEqual(base.filing_regular.sum(), 1)
        self.assertEqual(base.iloc[4].filing_forecast_revision, 1)
        self.assertEqual(base.iloc[4].filing_forecast_age, 2)
        self.assertTrue(base.filing_flash_age.isna().all())
        self.assertEqual(base.filing_flash.sum(), 0)
        pd.testing.assert_frame_equal(base.iloc[:5], new.iloc[:5], check_exact=True)
        self.assertEqual(new.iloc[5].filing_revision, 1)
        self.assertEqual(new.iloc[5].filing_regular_age, 3)

    def test_local_date_and_identity(self):
        self.assertEqual(_record(CODE, ORG, result_row()), record(1, "2024-05-01", "2024年第一季度报告更正公告"))
        for row in (result_row(code="000001"), dict(result_row(), orgId="wrong"),
                    dict(result_row(), announcementTime=pd.Timestamp("2027-01-01").value // 1_000_000)):
            with self.assertRaises(ValueError):
                _record(CODE, ORG, row)

    def test_fake_pages_verify_counts_ids_and_duplicate_scope(self):
        def fake(code, org, category, word, page, *bounds):
            if org is None or word:
                return 1, [result_row()]
            return 31, [result_row(i) for i in (range(1, 31) if page == 1 else [31])]

        data = _snapshot(CODE, "example", fake)
        self.assertEqual(len(_validated(data, CODE)), 31)
        self.assertEqual(_events(_validated(data, CODE)), [(pd.Timestamp("2024-05-01"), "revision")])
        page = data["pages"]["reports"]
        page["rows"][-1]["id"] = "1"
        with self.assertRaises(ValueError):
            _validated(data, CODE)
        page["rows"].pop()
        with self.assertRaises(ValueError):
            _validated(data, CODE)

    def test_identity_lookup_never_takes_unspecified_match(self):
        def lookup(code, org, category, word, page, *bounds):
            if org is None and word != CODE:
                return 1, [result_row(code="000001")]
            return 1, [result_row()]

        self.assertEqual(_snapshot(CODE, "alias", lookup)["org"], ORG)
        with self.assertRaises(ValueError):
            _snapshot(CODE, "alias", lambda *args: (2, [result_row(), dict(result_row(), orgId="other")]))

    def test_reject_truncated_page_and_parallel_snapshot_drift(self):
        from unittest.mock import Mock

        session = Mock()
        response = session.post.return_value
        response.status_code = 200
        response.headers = {"Content-Type": "application/json"}
        response.json.return_value = {"totalAnnouncement": 31, "announcements": [result_row()]}
        with self.assertRaises(ValueError):
            _fetch(session, CODE, ORG, "", "更正", 1)
        body = session.post.call_args.kwargs["data"]
        self.assertEqual(body["seDate"], "2010-01-01~2026-12-10")
        self.assertEqual(body["stock"], f"{CODE},{ORG}")
        self.assertEqual(body["pageSize"], 30)

        def changing(code, org, category, word, page, *bounds):
            return (31 if page == 1 else 32), [result_row()]

        with self.assertRaises(ValueError):
            _snapshot(CODE, "alias", changing)

    def test_aggregate_day_counts_collapse_periods_without_losing_future_cutoff(self):
        dates = pd.to_datetime(["2025-04-25", "2025-04-28", "2025-04-29"])
        rows = [record(1, "2025-04-26", "2024年年度报告"),
                record(2, "2025-04-26", "2025年第一季度报告"),
                record(3, "2025-04-27", "2025年第一季度报告摘要"),
                record(4, "2025-04-29", "2025年半年度业绩预告")]
        with TemporaryDirectory() as folder:
            save(folder, rows)
            totals, fingerprint = coverage(dates, [CODE], folder)
            save(folder, rows[::-1])
            self.assertEqual(coverage(dates, [CODE], folder)[1], fingerprint)
        self.assertEqual(totals.group.tolist(), ["all", "primary"])
        self.assertEqual(totals.iloc[0].report_periods, 2)
        self.assertEqual(totals.iloc[0].event_sessions, 1)
        self.assertEqual(totals.iloc[0].regular, 1)
        self.assertEqual(totals.iloc[0].forecast, 0)
        self.assertTrue({"code", "day", "title", "id"}.isdisjoint(totals.columns))

    def test_reference_audit_never_replaces_first_publication(self):
        ref = pd.DataFrame(dict(stock_code=[CODE]*3,
                                stat_date=["2023-12-31", "2024-03-31", "2024-06-30"],
                                pub_date=["2024-04-25", "2024-04-28", "2024-08-28"]))
        rows = [record(1, "2024-04-25", "2023年年度报告"),
                record(2, "2024-04-26", "2024年一季度报告"),
                record(3, "2024-04-28", "2024年一季度报告（更新）"),
                record(4, "2024-10-22", "2024年三季度报告")]
        with TemporaryDirectory() as folder:
            save(folder, rows)
            result = compare_dates(ref, [CODE], folder)
            self.assertEqual(result, dict(official=3, reference=3, same=1, later_reference=1,
                                          earlier_reference=0, reference_only=1, official_only=1))
            with self.assertRaises(pd.errors.MergeError):
                compare_dates(pd.concat([ref, ref]), [CODE], folder)

    def test_offline_build_detects_tampering_and_refuses_bad_dates(self):
        dates = pd.to_datetime(["2024-05-06", "2024-05-07"])
        with TemporaryDirectory() as folder, patch("requests.Session.post", side_effect=AssertionError):
            path = save(folder, [record(1, "2024-05-06", "2024年第一季度报告")])
            self.assertEqual(build(dates, [CODE], folder).iloc[-1].filing_regular, 1)
            for invalid in (dates[::-1], dates[[0, 0]], pd.to_datetime(["2027-01-01"])):
                with self.assertRaises(ValueError):
                    build(invalid, [CODE], folder)
            with self.assertRaises(ValueError):
                build(dates, [CODE, CODE], folder)
            with self.assertRaises(FileNotFoundError):
                build(dates, ["000001"], folder)
            path.write_text(path.read_text(encoding="utf8").replace("2024-05-06", "2024-05-07"), encoding="utf8")
            with self.assertRaises(ValueError):
                build(dates, [CODE], folder)
