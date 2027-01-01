"""Exercise refresh status with synthetic dates, without an external probe or sync."""
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

from quantlab import refresh

DAY = "2020-06-19"
OLD = "2020-06-18"


class Clock(date):
    @classmethod
    def today(cls):
        return cls(2020, 6, 20)


class RefreshStatusTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        logs = self.root / "logs"
        self.status = self.root / "reports" / "refresh_status.json"
        self.snapshot = self.status.with_name("data_freshness.json")
        self.current = dict.fromkeys(refresh.local_dates(self.root), DAY)
        self.api = Mock()
        self.step = Mock(return_value={"returncode": 0})
        for p in (patch.multiple(refresh, ROOT=self.root, LOCK=logs / "lock", LOGS=logs,
                                 REFRESH_STATUS=self.status, date=Clock, _run=self.step),
                  patch.dict(sys.modules, {"baostock": self.api}), patch("builtins.print")):
            p.start()
            self.addCleanup(p.stop)

    def test_probe_failure_never_uses_local_or_saved_dates(self):
        self.api.login.side_effect = OSError("offline")
        with patch.object(refresh, "local_dates", return_value=self.current):
            refresh.write_freshness(DAY, self.root)
            self.assertEqual(refresh.freshness(root=self.root)["expected_source"], "stored")
            self.assertEqual(refresh.main(["status", "--probe"]), 2)
            self.assertEqual(refresh.main(["run"]), 2)
        actual = json.loads(self.snapshot.read_text(encoding="utf8"))
        self.assertIsNone(actual["expected_date"])
        self.assertEqual(actual["expected_source"], "probe_failed")
        self.assertTrue(all(actual["stale"].values()))
        self.step.assert_not_called()

    def test_remote_probe_keeps_origin_and_rejects_incomplete_responses(self):
        self.api.login.return_value.error_code = "0"
        reply = self.api.query_history_k_data_plus.return_value
        reply.next.side_effect = [True, False, True, False]
        reply.get_row_data.return_value = [DAY]
        reply.error_code = "1"
        self.assertIsNone(refresh.latest_available_trading_date(self.root))
        reply.error_code = "0"
        with patch.object(refresh, "local_dates", return_value=self.current):
            result = refresh.run_refresh()
        self.assertEqual(result["skipped"], "already current")
        saved = json.loads(self.snapshot.read_text(encoding="utf8"))
        self.assertEqual((saved["expected_source"], saved["expected_date"]), ("baostock", DAY))
        self.step.assert_not_called()

    def test_stale_index_or_fullmarket_prevents_skip_and_zero_exit(self):
        for key in ("legacy_index", "legacy_fullmarket"):
            with self.subTest(key=key), patch.object(refresh, "local_dates", return_value={**self.current, key: OLD}):
                self.assertEqual(refresh.main(["run", "--as-of", DAY]), 2)
                result = json.loads(self.status.read_text(encoding="utf8"))
                self.assertTrue(result["steps"])
                self.assertEqual(result["required_stale_keys"], [key])
                self.assertEqual(result["errors"][0]["cmd"], ["freshness"])
        self.api.login.assert_not_called()

    def test_only_requested_sources_gate_partial_run(self):
        with patch.object(refresh, "local_dates", return_value={"data_lake_daily": DAY, "fullA_v2": OLD}):
            result = refresh.run_refresh(DAY, skip_legacy=True, skip_fullmarket=True, skip_reports=True, skip_fullA=True)
        self.assertEqual(result["required_keys"], ["data_lake_daily"])
        self.assertEqual(result["stale_keys"], ["fullA_v2"])
        self.assertEqual(result["errors"], [])
        self.step.assert_not_called()

    def test_success_requires_refreshed_dates_and_successful_steps(self):
        initial = {**self.current, "legacy_fullmarket": OLD, "data_lake_daily": None}
        final = {**initial, "legacy_fullmarket": DAY}
        for rc in (0, 1):
            self.step.return_value = {"returncode": rc}
            with self.subTest(rc=rc), patch.object(refresh, "local_dates", side_effect=[initial, final]):
                result = refresh.run_refresh(DAY, skip_legacy=True, skip_data_lake=True, skip_reports=True)
                self.assertEqual(result["required_keys"], ["legacy_fullmarket"])
                self.assertEqual(result["required_stale_keys"], [])
                self.assertEqual(bool(result["errors"]), bool(rc))

    def test_cached_snapshot_cannot_substitute_for_a_missing_dashboard(self):
        with patch.object(refresh, "local_dates", return_value=self.current):
            refresh.write_freshness(DAY, self.root)
        (self.root / "data").mkdir()
        self.assertEqual(refresh.main([]), 0)
        self.assertIn("dashboard_report", json.loads(self.snapshot.read_text(encoding="utf8"))["stale_keys"])
        self.assertFalse((self.root / "data" / "quant.db").exists())

    def test_busy_lock_does_not_confirm_pending_update_or_overwrite_status(self):
        refresh.LOCK.parent.mkdir()
        refresh.LOCK.write_text("busy", encoding="utf8")
        with patch.object(refresh, "local_dates", return_value={**self.current, "legacy_index": OLD}):
            self.assertEqual(refresh.main(["run", "--as-of", DAY]), 2)
        self.step.assert_not_called()
        self.assertTrue(refresh.LOCK.exists())
        self.assertFalse(self.status.exists())
        self.assertFalse(self.snapshot.exists())
