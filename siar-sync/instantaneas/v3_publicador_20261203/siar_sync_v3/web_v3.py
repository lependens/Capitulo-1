import subprocess
import sys
from functools import lru_cache
from pydantic import Field
from .controls_v3 import configure, drop_queued, settings
"""Local-only V3 API for catalogue, queue and job status."""
import json
import csv
from datetime import date, datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .catalog import parse_catalog_payload
from . import demo_web
from .demo_web import demo_real_communities, demo_community_stations
from .queue_v3 import enqueue
from .runtime import RuntimeLedger

ROOT = Path("/home/josep/siar-sync-v3-data")
demo_web.CATALOG_DEMO_PATH = ROOT / "catalog/estaciones_siar.json"
demo_web.CCAA_DEMO_DIR = ROOT / "catalog/territorio"
app = FastAPI(title="SIAR Sync V3")


class Selection(BaseModel):
    stations: list[str]
    target: date


@app.get("/api/communities")
def communities():
    return demo_real_communities()


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(Path(__file__).with_name("v3_interface.html").read_text(encoding="utf-8"))


@app.get("/api/stations")
def stations(code: str):
    data = demo_community_stations(code)
    data["message"] = "Datos de V3 y cat�logo SIAR. Las comunidades propuestas por prefijo son provisionales."
    with RuntimeLedger(ROOT / "ledger/state.sqlite") as ledger:
        for station in data["stations"]:
            station_code = station["code"]
            csv_path = ROOT / "csv" / (station_code + "_datos_completos.csv")
            if csv_path.is_symlink():
                raise HTTPException(status_code=409, detail="CSV no v�lido")
            station["saved"] = 0
            station["first_observation"] = None
            station["last_observation"] = None
            if csv_path.exists():
                stat = csv_path.stat()
                saved, first, last = csv_coverage(csv_path, stat.st_ino, stat.st_mtime_ns, stat.st_size)
                station.update(saved=saved, first_observation=first, last_observation=last)
            rows = ledger.connection.execute(
                "SELECT gap_status,COUNT(*) FROM gap_ledger WHERE station_code=? GROUP BY gap_status",
                (station_code,),
            ).fetchall()
            quality = dict(rows)
            runtime = dict(ledger.connection.execute(
                "SELECT gap_status,COUNT(*) FROM runtime_gaps WHERE station_code=? GROUP BY gap_status",
                (station_code,),
            ).fetchall())
            station["confirmed"] = ledger.connection.execute(
                "SELECT COUNT(*) FROM ("
                "SELECT observation_date FROM gap_ledger WHERE station_code=? AND gap_status='CONFIRMED_NO_DATA' "
                "UNION SELECT observation_date FROM runtime_gaps WHERE station_code=? AND gap_status='CONFIRMED_NO_DATA')",
                (station_code, station_code),
            ).fetchone()[0]
            station["pending"] = runtime.get("PENDING_RETRY", 0)
            last = ledger.connection.execute(
                "SELECT MAX(observation_date) FROM runtime_query_events WHERE station_code=?",
                (station_code,),
            ).fetchone()[0]
            station["last_queried"] = max(filter(None, (last, station.get("audit_end"))), default=None)
    return data


@lru_cache(maxsize=2048)
def csv_coverage(path, inode, modified, size):
    # Atomic replacement changes the inode and invalidates the cached extent.
    first = last = None
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            count += 1
            if not any((value or "").strip() for key, value in row.items()
                       if key not in (None, "Fecha", "Estacion")):
                continue
            try:
                day = date.fromisoformat((row.get("Fecha") or "").strip()).isoformat()
            except ValueError:
                continue
            first = min(first, day) if first else day
            last = max(last, day) if last else day
    return count, first, last


class ControlChange(BaseModel):
    paused: bool | None = None
    reserve: int | None = Field(default=None, ge=0, le=2147483647)


class QueueRemoval(BaseModel):
    ids: list[int] = Field(default_factory=list, max_items=500)
    all_queued: bool = False


@app.get("/api/controls")
def controls():
    return settings(ROOT / "ledger/state.sqlite")


@app.post("/api/controls")
def change_controls(change: ControlChange):
    configure(ROOT / "ledger/state.sqlite", paused=change.paused, reserve=change.reserve)
    return controls()


@app.post("/api/quota/refresh")
def refresh_quota():
    command = (
        "from siar_sync_v3.scheduler_service_v3 import ROOT, load_credentials; "
        "from siar_sync_v3.live_provider_v3 import LiveSiarProvider; "
        "load_credentials(); LiveSiarProvider(ROOT / 'ledger/state.sqlite').refresh_quota()"
    )
    try:
        subprocess.run([sys.executable, "-c", command], cwd=Path(__file__).resolve().parents[1],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=90)
    except (OSError, subprocess.SubprocessError):
        raise HTTPException(status_code=503, detail="No se pudo actualizar la cuota de SIAR") from None
    return controls()


@app.post("/api/jobs/remove")
def remove_jobs(selection: QueueRemoval):
    with RuntimeLedger(ROOT / "ledger/state.sqlite") as ledger:
        return {"removed": drop_queued(ledger.connection, selection.ids, selection.all_queued)}


@app.get("/api/jobs")
def jobs():
    with RuntimeLedger(ROOT / "ledger/state.sqlite") as ledger:
        rows = ledger.connection.execute(
            "SELECT job_id,station_code,target_date,state,resume_at_utc,reason "
            "FROM v3_jobs LEFT JOIN v3_job_wait_reason USING(job_id) ORDER BY CASE WHEN state IN ('RUNNING','QUEUED','WAITING_QUOTA') "
            "THEN 0 ELSE 1 END, job_id DESC LIMIT 500"
        ).fetchall()
        return {"jobs": [dict(row) for row in rows]}


@app.get("/api/publication")
def publication_status():
    import os
    import sqlite3
    from contextlib import closing
    path = ROOT / "ledger" / "publication_status.json"
    status = {"phase": "sin_ejecucion"}
    try:
        if path.is_file() and not path.is_symlink():
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict): status = {k: value.get(k) for k in ("phase", "pid", "started", "updated")}
        if status.get("phase") in ("preparando", "subiendo", "verificando"):
            try:
                pid = int(status.get("pid"))
                if pid <= 1: raise ValueError("pid inv�lido")
                os.kill(pid, 0)
            except (ValueError, TypeError, ProcessLookupError): status["phase"] = "interrumpida"
            except PermissionError: status["phase"] = "desconocido"
    except (OSError, ValueError, TypeError):
        status = {"phase": "desconocido"}
    try:
        with closing(sqlite3.connect("file:" + str(ROOT / "ledger/state.sqlite") + "?mode=ro", uri=True, timeout=1)) as db:
            status["pending"] = db.execute("SELECT COUNT(*) FROM v3_publication WHERE state='PENDING'").fetchone()[0]
    except sqlite3.Error:
        status["pending"] = None
    return status

@app.get("/api/activity")
def activity():
    """Return recent ledger events only; never expose tokens or response bodies."""
    with RuntimeLedger(ROOT / "ledger/state.sqlite") as ledger:
        rows = ledger.connection.execute(
            "SELECT station_code,observation_date,requested_at_utc,http_status,result_code "
            "FROM runtime_query_events ORDER BY event_id DESC LIMIT 60"
        ).fetchall()
    return {"events": [dict(row) for row in rows]}


@app.post("/api/jobs")
def submit(selection: Selection):
    now = datetime.now(timezone.utc)
    data = json.loads((ROOT / "catalog/estaciones_siar.json").read_bytes())
    payload = json.dumps(data["estaciones"], ensure_ascii=False).encode()
    snapshot = parse_catalog_payload(payload, source_version="SIAR-catalogue", retrieved_at=now)
    try:
        with RuntimeLedger(ROOT / "ledger/state.sqlite") as ledger:
            ids = enqueue(ledger.connection, snapshot.stations, selection.stations, selection.target, now=now)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"jobs": ids}
