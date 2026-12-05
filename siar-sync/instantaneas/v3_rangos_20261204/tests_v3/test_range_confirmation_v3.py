"""Rangos vacíos confirmados, ritmo de cuota por minuto y espera creciente tras fallos (2026-12-04)."""
import csv
import json
import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from siar_sync_v3.core import Station
from siar_sync_v3.live_provider_v3 import LiveSiarProvider
from siar_sync_v3.planner_guard import Limits
from siar_sync_v3.runtime import CANONICAL_COLUMNS, RuntimeLedger, classify_response
from siar_sync_v3.v3_storage_guard import V3StorageGuard
from siar_sync_v3.worker_v3 import WorkerV3


def response(rows, status=200, message=None):
    payload = {"datos": rows}
    if message is not None:
        payload["MensajeRespuesta"] = message
    return Mock(status_code=status, content=json.dumps(payload).encode())


class _Base(unittest.TestCase):
    def setUp(self):
        for p in (
            patch("siar_worker.obtener_token_siar", return_value="fixture"),
            patch("siar_worker.esperar_cuota", return_value={}),
            patch("siar_sync_v3.live_provider_v3.time.sleep"),
            patch.dict("os.environ", {"SIAR_NIF": "fixture", "SIAR_PASSWORD": "fixture"}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _run(self, root, start, days, side_effect):
        with (root / "IBXX_datos_completos.csv").open("w", newline="") as f:
            csv.writer(f).writerow(CANONICAL_COLUMNS)
        guard = V3StorageGuard(root, approved_root=root, protected_roots=["/srv"])
        with patch("siar_worker._siar_get", side_effect=side_effect) as get:
            ledger = RuntimeLedger(root / "state.sqlite")
            with ledger:
                result = WorkerV3(guard, ledger, LiveSiarProvider()).run(
                    Station("IBXX", "Fixture", start, None),
                    requested_target=start + timedelta(days=days - 1),
                    now=datetime(2025, 6, 1, tzinfo=timezone.utc),
                    limits=Limits(120, 120, 120, 120))
                gaps = ledger.connection.execute(
                    "SELECT gap_status, COUNT(*) FROM runtime_gaps GROUP BY 1").fetchall()
                events = ledger.connection.execute(
                    "SELECT observation_date, range_start, range_end, result_code "
                    "FROM runtime_query_events ORDER BY observation_date").fetchall()
        return result, get, dict((r[0], r[1]) for r in gaps), events


class RangeConfirmationTests(_Base):
    def test_classify_range_confirmation(self):
        self.assertEqual(classify_response(http_status=200, records_returned=0, valid_payload=True,
                                           date_specific=False, range_confirmed=True), "ZERO_ROWS")
        self.assertEqual(classify_response(http_status=200, records_returned=0, valid_payload=True,
                                           date_specific=False), "INCOMPLETE_RANGE")
        self.assertEqual(classify_response(http_status=200, records_returned=0, valid_payload=False,
                                           date_specific=False, range_confirmed=True), "INVALID_RESPONSE")

    def test_empty_range_confirms_every_day_with_one_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = date(2025, 1, 1)
            result, get, gaps, events = self._run(
                Path(tmp), start, 30, [response([], message=None)])
            self.assertEqual(get.call_count, 1)
            self.assertEqual(result["no_data"], 30)
            self.assertEqual(result["failed"], 0)
            self.assertEqual(gaps, {"CONFIRMED_NO_DATA": 30})
            self.assertEqual(len(events), 30)
            for _, rs, re_, code in events:
                self.assertEqual((rs, re_, code), ("2025-01-01", "2025-01-30", "ZERO_ROWS"))
            evidence = list((Path(tmp) / "evidence").iterdir())
            self.assertEqual(len(evidence), 1)

    def test_empty_range_with_null_message_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            body = Mock(status_code=200, content=b'{"datos": [], "MensajeRespuesta": null}')
            result, get, gaps, _ = self._run(Path(tmp), date(2025, 1, 1), 5, [body])
            self.assertEqual(get.call_count, 1)
            self.assertEqual(gaps, {"CONFIRMED_NO_DATA": 5})

    def test_partial_range_keeps_one_day_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = date(2025, 1, 1)
            result, get, gaps, events = self._run(Path(tmp), start, 3, [
                response([{"Fecha": "2025-01-02", "Estacion": "IBXX", "TempMedia": 10}]),
                response([]), response([])])
            self.assertEqual(get.call_count, 3)
            self.assertEqual(result["stored"], 1)
            self.assertEqual(gaps.get("CONFIRMED_NO_DATA"), 2)
            singles = [e for e in events if e[3] == "ZERO_ROWS"]
            self.assertTrue(all(e[1] == e[2] == e[0] for e in singles))

    def test_range_with_message_is_not_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, get, gaps, _ = self._run(
                Path(tmp), date(2025, 1, 1), 5, [response([], message="Error de prueba")])
            self.assertEqual(get.call_count, 1)
            self.assertNotIn("CONFIRMED_NO_DATA", gaps)
            self.assertEqual(result["failed"], 1)


class MinutePacingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = str(Path(self.tmp.name) / "controls.sqlite")
        self.clock = [6000.0]
        self.accesos = 0

        def fake_accesos(_token):
            self.accesos += 1
            return {"MaxAccesosMinuto": 5, "NumAccesosMinutoActual": 1,
                    "MaxAccesosDia": 7200, "NumAccesosDiaActual": 100,
                    "MaxRegistrosMinuto": 100, "RegistrosAcumuladosMinuto": 1,
                    "MaxRegistrosDia": 10000, "RegistrosAcumuladosDia": 100}

        def next_minute():
            self.clock[0] = (self.clock[0] // 60 + 1) * 60 + 1

        for p in (
            patch("siar_worker.obtener_token_siar", return_value="fixture"),
            patch("siar_worker.obtener_accesos", side_effect=fake_accesos),
            patch("siar_worker._sleep_until_next_minute", side_effect=next_minute),
            patch("siar_sync_v3.live_provider_v3.time.sleep"),
            patch("siar_sync_v3.live_provider_v3.time.time", side_effect=lambda: self.clock[0]),
            patch.dict("os.environ", {"SIAR_NIF": "fixture", "SIAR_PASSWORD": "fixture"}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_one_accesos_reading_serves_three_requests_per_minute(self):
        provider = LiveSiarProvider(self.db)
        with patch("siar_worker._siar_get", return_value=response([])):
            for i in range(6):
                provider(  "IBXX", date(2025, 1, 1) + timedelta(days=i))
        self.assertEqual(self.accesos, 2)

    def test_records_are_settled_with_rows_received(self):
        provider = LiveSiarProvider(self.db)
        rows = [{"Fecha": (date(2025, 1, 1) + timedelta(days=i)).isoformat(), "Estacion": "IBXX"}
                for i in range(60)]
        with patch("siar_worker._siar_get", return_value=response([])):
            provider.prepare_range("IBXX", date(2025, 5, 1), date(2025, 6, 29))
        self.assertIsNotNone(provider.range_confirmation("IBXX", date(2025, 6, 1)))
        with patch("siar_worker._siar_get", return_value=response(rows)):
            provider.prepare_range("IBXX", date(2025, 1, 1), date(2025, 3, 1))
        self.assertIsNone(provider.range_confirmation("IBXX", date(2025, 6, 1)))
        self.assertEqual(self.accesos, 1)  # the empty range reserved records but spent none
        with patch("siar_worker._siar_get", return_value=response([])):
            provider.prepare_range("IBXX", date(2025, 7, 1), date(2025, 8, 29))
        self.assertEqual(self.accesos, 2)  # 60 received rows left too little record room


class BackoffTests(unittest.TestCase):
    def test_retry_wait_grows_after_each_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            day = date(2025, 1, 1)
            now = datetime(2025, 2, 1, tzinfo=timezone.utc)
            with RuntimeLedger(Path(tmp) / "state.sqlite") as ledger:
                waits = []
                for _ in range(3):
                    ledger.record_response("IB01", day, range_start=day, range_end=day,
                                           requested_at=now, http_status=None,
                                           records_returned=None, valid_payload=False,
                                           evidence_ref="test", failure="TRANSPORT_ERROR")
                    nxt = ledger.connection.execute(
                        "SELECT next_retry_at_utc FROM runtime_gaps").fetchone()[0]
                    nxt = datetime.fromisoformat(nxt)
                    waits.append((nxt - now).total_seconds())
                    now = nxt
            self.assertEqual(waits, [60, 120, 240])


if __name__ == "__main__":
    unittest.main()
