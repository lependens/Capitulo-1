"""SIAR provider for the V3 worker.

Credentials come from the process environment, as supplied by Docker Compose.
Do not log the token, the SIAR request URL, or exception details from requests.

Quota policy (2026-12-04): Info/ACCESOS itself costs one request and one
record, so it is read once per clock minute and the requests/records spent
since then are counted locally. A range answered with an explicitly empty,
valid list confirms every day of that range (it costs one request and zero
records); partial ranges keep the one-day fallback for missing days.
"""
import os
import json
import time
from types import SimpleNamespace
import re
from datetime import date

import siar_worker

from .provider_v3 import _parse_siar_response
from .worker_v3 import ConfirmedEmpty, InvalidSiarResponse, QuotaExceeded

from .controls_v3 import CollectionHold, quota_values, record_quota, settings


class SiarConnectionError(RuntimeError):
    """An authentication or network error with no secret-bearing details."""


class LiveSiarProvider:
    """Fetch station ranges/days using the V2.3 authentication and HTTP transport."""

    # Requests kept free in every minute besides the ACCESOS reading itself.
    MINUTE_REQUEST_MARGIN = 1

    def __init__(self, controls_path=None):
        self._token = None
        self.controls_path = controls_path
        self._quota_minute = None
        self._quota_info = None
        self._spent_requests = 0
        self._spent_records = 0
        self._range_rows = {}
        self._range_empty = None

    def _authenticate(self):
        nif = os.environ.get("SIAR_NIF")
        password = os.environ.get("SIAR_PASSWORD")
        if not nif or not password:
            raise SiarConnectionError("faltan credenciales SIAR")
        try:
            token = siar_worker.obtener_token_siar(nif, password)
        except Exception:
            raise SiarConnectionError("no se pudo autenticar con SIAR") from None
        if not isinstance(token, str) or not token.strip():
            raise SiarConnectionError("SIAR no devolvió un token válido")
        self._token = token

    def check_pause(self):
        if self.controls_path and settings(self.controls_path)["paused"]:
            raise CollectionHold("PAUSED")

    def refresh_quota(self):
        if self._token is None:
            self._authenticate()
        info = siar_worker.obtener_accesos(self._token)
        if not isinstance(info, dict) or "error" in info or "error_token" in info:
            self._token = None
            raise SiarConnectionError("no se pudo comprobar la cuota")
        record_quota(self.controls_path, info)
        return info

    def _controlled_quota(self, expected):
        """Reserve one request and at most "expected" records, pacing per minute."""
        while True:
            self.check_pause()
            minute = int(time.time() // 60)
            if self._quota_info is None or self._quota_minute != minute:
                info = self.refresh_quota()
                self._quota_info = info
                self._quota_minute = int(time.time() // 60)
                self._spent_requests = 0
                self._spent_records = 0
            info = self._quota_info
            config = settings(self.controls_path)
            if config["paused"]:
                raise CollectionHold("PAUSED")
            left = config["records_left"]
            if left is not None:
                left -= self._spent_records
            requests_left = config["requests_left"]
            if requests_left is not None:
                requests_left -= self._spent_requests
            if (requests_left is not None and requests_left <= 0) or (left is not None and left < expected):
                raise QuotaExceeded("límite diario SIAR")
            if config["reserve"] and (left is None or left - expected < config["reserve"]):
                raise CollectionHold("QUOTA_RESERVE")
            minute_requests = quota_values(info, "MaxAccesosMinuto", "NumAccesosMinutoActual")
            if minute_requests is not None and int(info.get("NumAccesosMinutoActual") or 0) < 1:
                # SIAR sometimes omits the ACCESOS reading itself from the counter.
                minute_requests -= 1
            minute_records = quota_values(info, "MaxRegistrosMinuto", "RegistrosAcumuladosMinuto")
            if ((minute_requests is None
                 or minute_requests - self._spent_requests > self.MINUTE_REQUEST_MARGIN)
                    and (minute_records is None
                         or minute_records - self._spent_records > expected)):
                self._spent_requests += 1
                self._spent_records += expected
                return info
            siar_worker._sleep_until_next_minute()

    def _settle_records(self, expected, actual):
        """Replace the worst-case record reservation with the rows received."""
        if self.controls_path and self._quota_info is not None:
            self._spent_records = max(0, self._spent_records - expected + max(0, actual))

    def _request(self, station_code, start, end):
        if self._token is None:
            self._authenticate()
        try:
            expected = (end - start).days + 1
            if self.controls_path:
                info = self._controlled_quota(expected)
            else:
                info = siar_worker.esperar_cuota(self._token, expected_records=expected)
        except (CollectionHold, QuotaExceeded):
            raise
        except siar_worker.SiarDailyLimitError:
            raise QuotaExceeded("límite diario SIAR") from None
        except Exception:
            raise SiarConnectionError("no se pudo comprobar la cuota") from None
        if not isinstance(info, dict) or "error" in info or "error_token" in info:
            self._token = None
            raise SiarConnectionError("no se pudo comprobar la cuota")
        try:
            return siar_worker._siar_get(
                f"{siar_worker.API_BASE}/Datos/{siar_worker.TIPO_DATOS}/{siar_worker.AMBITO}",
                params={"token": self._token, "Id": station_code,
                        "FechaInicial": start.isoformat(), "FechaFinal": end.isoformat(),
                        "DatosCalculados": "true"}, timeout=60,
            )
        except Exception:
            raise SiarConnectionError("falló la conexión con SIAR") from None
        finally:
            time.sleep(siar_worker.API_PAUSE_SECONDS)

    def prepare_range(self, station_code, start, end):
        """Fetch at most sixty consecutive planned days and validate every row."""
        if not isinstance(station_code, str) or not re.fullmatch(r"[A-Z0-9]{2,12}", station_code):
            raise InvalidSiarResponse("código de estación inválido")
        if type(start) is not date or type(end) is not date or not 0 <= (end-start).days <= 59:
            raise InvalidSiarResponse("intervalo inválido")
        self._range_rows = {}
        self._range_empty = None
        if start == end:
            return
        expected = (end - start).days + 1
        response = self._request(station_code, start, end)
        if response.status_code in (401, 403):
            self._token = None
        if response.status_code != 200:
            _parse_siar_response(response, station_code, start)
        body = response.content
        if not isinstance(body, bytes) or len(body) > 512 * 1024:
            raise InvalidSiarResponse("cuerpo HTTP inválido")
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise InvalidSiarResponse("clave JSON duplicada")
                result[key] = value
            return result
        try:
            data = json.loads(body.decode("utf-8"), object_pairs_hook=unique)
        except (UnicodeError, ValueError):
            raise InvalidSiarResponse("JSON inválido") from None
        if not isinstance(data, dict) or data.get("MensajeRespuesta") or any(str(k).lower().startswith("error") for k in data):
            raise InvalidSiarResponse("respuesta SIAR inválida")
        keys = [k for k in ("datos", "Datos") if k in data]
        if len(keys) != 1 or not isinstance(data[keys[0]], list):
            raise InvalidSiarResponse("datos ausentes o ambiguos")
        self._settle_records(expected, len(data[keys[0]]))
        if not data[keys[0]]:
            # Explicit, valid empty list for the whole range: same evidence
            # standard as a one-day empty answer, applied to every day in it.
            try:
                empty = ConfirmedEmpty(200, body)
            except ValueError:
                raise InvalidSiarResponse("respuesta vacía no verificable") from None
            self._range_empty = (station_code, start, end, empty)
            return
        staged = {}
        for row in data[keys[0]]:
            if not isinstance(row, dict) or not isinstance(row.get("Fecha"), str):
                raise InvalidSiarResponse("fecha de registro inválida")
            try:
                day = date.fromisoformat(row["Fecha"].split("T", 1)[0])
            except ValueError:
                raise InvalidSiarResponse("fecha de registro inválida") from None
            if not start <= day <= end or day in staged:
                raise InvalidSiarResponse("fecha duplicada o fuera del intervalo")
            one = SimpleNamespace(status_code=200, content=json.dumps({"datos":[row]}).encode())
            staged[day] = _parse_siar_response(one, station_code, day)
        self._range_rows = staged

    def range_confirmation(self, station_code, day):
        """Return (ConfirmedEmpty, start, end) if an empty range covers the day."""
        held = getattr(self, "_range_empty", None)
        if held is None:
            return None
        station, start, end, empty = held
        if station != station_code or type(day) is not date or not start <= day <= end:
            return None
        return empty, start, end

    def __call__(self, station_code, day):
        if not isinstance(station_code, str) or not re.fullmatch(r"[A-Z0-9]{2,12}", station_code):
            raise InvalidSiarResponse("código de estación inválido")
        if type(day) is not date:
            raise InvalidSiarResponse("fecha inválida")
        cached = getattr(self, "_range_rows", {})
        if day in cached:
            return cached.pop(day)
        # Missing dates inside a range that returned other rows still need
        # their own explicit answer; they are never inferred from that range.
        response = self._request(station_code, day, day)
        if response.status_code in (401, 403):
            self._token = None
        parsed = _parse_siar_response(response, station_code, day)
        self._settle_records(1, len(parsed) if isinstance(parsed, list) else 0)
        return parsed
