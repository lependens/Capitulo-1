"""Fecha inicial por trabajo y respuesta HTTP 400 que no bloquea la estación (6/12/2026)."""
import csv
import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from siar_sync_v3.core import Station
from siar_sync_v3.jobs_v3 import JobStore
from siar_sync_v3.live_provider_v3 import LiveSiarProvider
from siar_sync_v3.planner_guard import Limits
from siar_sync_v3.queue_v3 import enqueue
from siar_sync_v3.runtime import CANONICAL_COLUMNS, RuntimeLedger
from siar_sync_v3.v3_storage_guard import V3StorageGuard
from siar_sync_v3.worker_v3 import WorkerV3

NOW = datetime(2025, 6, 1, tzinfo=timezone.utc)


def response(rows):
    return Mock(status_code=200, content=json.dumps({"datos": rows}).encode())


class _Live(unittest.TestCase):
    def setUp(self):
        for p in (
            patch("siar_worker.obtener_token_siar", return_value="fixture"),
            patch("siar_worker.esperar_cuota", return_value={}),
            patch("siar_sync_v3.live_provider_v3.time.sleep"),
            patch.dict("os.environ", {"SIAR_NIF": "fixture", "SIAR_PASSWORD": "fixture"}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def run_worker(self, root, station, target, side_effect, **kwargs):
        with (root / f"{station.code}_datos_completos.csv").open("w", newline="") as f:
            csv.writer(f).writerow(CANONICAL_COLUMNS)
        guard = V3StorageGuard(root, approved_root=root, protected_roots=["/srv"])
        with patch("siar_worker._siar_get", side_effect=side_effect) as get:
            with RuntimeLedger(root / "state.sqlite") as ledger:
                result = WorkerV3(guard, ledger, LiveSiarProvider()).run(
                    station, requested_target=target, now=NOW,
                    limits=Limits(500, 500, 500, 500), **kwargs)
                gaps = dict(ledger.connection.execute(
                    "SELECT gap_status, COUNT(*) FROM runtime_gaps GROUP BY 1").fetchall())
                first = ledger.connection.execute(
                    "SELECT MIN(observation_date) FROM runtime_gaps").fetchone()[0]
        return result, get, gaps, first


class StartFloorTests(_Live):
    def test_days_before_start_are_not_planned(self):
        with tempfile.TemporaryDirectory() as tmp:
            station = Station("IBXX", "Fixture", date(2025, 1, 1), None)
            result, get, gaps, first = self.run_worker(
                Path(tmp), station, date(2025, 1, 20), [response([])],
                start_floor=date(2025, 1, 11))
            self.assertEqual(get.call_count, 1)
            self.assertEqual(get.call_args.kwargs["params"]["FechaInicial"], "2025-01-11")
            self.assertEqual(gaps, {"CONFIRMED_NO_DATA": 10})
            self.assertEqual(first, "2025-01-11")

    def test_start_after_closure_does_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            station = Station("IBXX", "Fixture", date(2024, 1, 1), date(2024, 6, 30))
            result, get, gaps, _ = self.run_worker(
                Path(tmp), station, date(2025, 1, 20), [], start_floor=date(2025, 1, 1))
            self.assertEqual(get.call_count, 0)
            self.assertEqual(result["safe_target"], "2024-06-30")


class Http400Tests(_Live):
    def test_rejected_range_does_not_block_later_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            station = Station("IBXX", "Fixture", date(2025, 1, 1), None)
            rejected = Mock(status_code=400, content=b"{}")
            result, get, gaps, _ = self.run_worker(
                Path(tmp), station, date(2025, 3, 11), [rejected, response([])])
            self.assertEqual(get.call_count, 2)
            self.assertEqual(gaps, {"PENDING_RETRY": 60, "CONFIRMED_NO_DATA": 10})
            self.assertEqual(result["failed"], 60)


class JobStartTests(unittest.TestCase):
    def test_job_keeps_start_and_ignores_earlier_pending_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            station = Station("IBXX", "Fixture", date(1997, 1, 1), None)
            with RuntimeLedger(Path(tmp) / "state.sqlite") as ledger:
                conn = ledger.connection
                ids = enqueue(conn, [station], ["IBXX"], date(2025, 1, 20), now=NOW,
                              start=date(2000, 1, 1))
                again = enqueue(conn, [station], ["IBXX"], date(2025, 1, 20), now=NOW,
                                start=date(2000, 1, 1))
                self.assertEqual(ids, again)
                other = enqueue(conn, [station], ["IBXX"], date(2025, 1, 20), now=NOW)
                self.assertNotEqual(ids, other)
                conn.execute("DELETE FROM v3_jobs WHERE job_id=?", (other[0],))
                conn.commit()
                ledger.record_response("IBXX", date(1997, 5, 1), range_start=date(1997, 5, 1),
                                       range_end=date(1997, 5, 1), requested_at=NOW,
                                       http_status=400, records_returned=None,
                                       valid_payload=False, evidence_ref="t", failure="HTTP_ERROR")
                worker = Mock()
                worker.run.return_value = {"safe_target": "2025-01-20", "requested": 0,
                                           "stored": 0, "no_data": 0, "failed": 0}
                result = JobStore(conn).run_due(
                    ids[0], worker=worker, station=station, now=NOW + timedelta(hours=1),
                    resume_at_if_quota=NOW + timedelta(days=1), limits=Limits(1, 1, 1, 1))
                self.assertEqual(worker.run.call_args.kwargs["start_floor"], date(2000, 1, 1))
                state = conn.execute("SELECT state, start_date FROM v3_jobs WHERE job_id=?",
                                     (ids[0],)).fetchone()
                self.assertEqual(tuple(state), ("COMPLETED", "2000-01-01"))

    def test_start_after_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            station = Station("IBXX", "Fixture", date(1997, 1, 1), None)
            with RuntimeLedger(Path(tmp) / "state.sqlite") as ledger:
                with self.assertRaises(ValueError):
                    enqueue(ledger.connection, [station], ["IBXX"], date(2000, 1, 1), now=NOW,
                            start=date(2001, 1, 1))


if __name__ == "__main__":
    unittest.main()
