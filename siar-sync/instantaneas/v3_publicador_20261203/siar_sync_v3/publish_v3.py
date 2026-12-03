"""Publish V3 CSV snapshots using the isolated V2.3 Git publisher."""
import csv
import json
from datetime import datetime, timezone
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

import siar_worker

from .runtime import RuntimeLedger
from .v3_storage_guard import V3StorageGuard

ROOT = Path("/home/josep/siar-sync-v3-data")
REPO = ROOT / "publication"


def _publication_status(phase, started=None):
    try:
        folder = ROOT / "ledger"
        payload = {"phase": phase, "pid": os.getpid(), "updated": datetime.now(timezone.utc).isoformat(), "started": started}
        fd, tmp = tempfile.mkstemp(prefix=".publication-status-", dir=folder)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f: json.dump(payload, f)
            os.replace(tmp, folder / "publication_status.json")
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    except OSError:
        pass

def publish_pending(token):
    started = datetime.now(timezone.utc).isoformat()
    _publication_status("preparando", started)
    try: result = _publish_pending(token, started)
    except Exception:
        _publication_status("error", started)
        raise
    _publication_status("sin_pendientes" if result == "sin publicaciones pendientes" else "completada", started)
    return result

def _publish_pending(token, started):
    if not token:
        raise ValueError("falta GITHUB_TOKEN")
    if REPO.is_symlink() or not (REPO / ".git").is_dir():
        raise ValueError("repositorio de publicaci�n no v�lido")
    guard = V3StorageGuard(ROOT / "csv", approved_root=ROOT / "csv", protected_roots=["/home/josep/Capitulo-1"])
    with guard.locked(), RuntimeLedger(ROOT / "ledger/state.sqlite") as ledger:
        pending = ledger.connection.execute(
            "SELECT station_code,observation_date FROM v3_publication WHERE state='PENDING'"
        ).fetchall()
        if not pending:
            return "sin publicaciones pendientes"
        status = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True, check=True)
        for line in status.stdout.splitlines():
            if len(line) < 4 or line[3:].startswith('"') or not line[3:].startswith("datos_siar_v3/"):
                raise ValueError("repositorio de publicaci�n tiene cambios ajenos")
            if line[0] not in (" ", "?"):
                raise ValueError("hay cambios preparados previamente en Git")
        folder = REPO / "datos_siar_v3"
        if folder.is_symlink():
            raise ValueError("directorio de publicaci�n no v�lido")
        folder.mkdir(mode=0o700, exist_ok=True)
        paths = []
        digests = {}
        for source in sorted((ROOT / "csv").glob("*_datos_completos.csv")):
            if not re.fullmatch(r"[A-Z0-9]{2,12}_datos_completos\.csv", source.name) or source.is_symlink():
                raise ValueError("CSV de publicaci�n no v�lido")
            data = source.read_bytes()
            target = folder / source.name
            if target.is_symlink():
                raise ValueError("destino de publicaci�n no v�lido")
            # Conservar tambi�n cambios externos al libro de publicaciones;
            # solo evitar la escritura cuando el destino es id�ntico.
            if not target.is_file() or target.read_bytes() != data:
                fd, temporary = tempfile.mkstemp(prefix=".siar-", dir=folder)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, target)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
            paths.append("datos_siar_v3/" + source.name)
            digests[source.name] = hashlib.sha256(data).hexdigest()
        if not paths:
            raise ValueError("no hay archivos para publicar")
        _publication_status("subiendo", started)
        original = siar_worker.REPO_PATH
        try:
            siar_worker.REPO_PATH = str(REPO)
            ok, _ = siar_worker.push_to_github(token, relative_paths=paths)
        finally:
            siar_worker.REPO_PATH = original
        if not ok:
            raise RuntimeError("la publicaci�n GitHub no se ha completado")
        _publication_status("verificando", started)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        for name, digest in digests.items():
            blob = subprocess.run(["git", "show", "HEAD:datos_siar_v3/" + name], cwd=REPO, capture_output=True, check=True).stdout
            if hashlib.sha256(blob).hexdigest() != digest:
                raise RuntimeError("el commit no coincide con los CSV publicados")
        # Verificar todas las fechas de una estaci�n en una sola lectura del CSV.
        pending_by_station = {}
        for station, day in pending:
            pending_by_station.setdefault(station, set()).add(day)
        for station, days in pending_by_station.items():
            name = station + "_datos_completos.csv"
            if name not in digests:
                raise RuntimeError("falta el CSV de una publicaci�n pendiente")
            with (ROOT / "csv" / name).open(encoding="utf-8-sig", newline="") as stream:
                present = {row["Fecha"].strip() for row in csv.DictReader(stream)}
            if not days.issubset(present):
                raise RuntimeError("falta la fila pendiente en el CSV")
        with ledger.connection:
            for station, day in pending:
                ledger.connection.execute(
                    "UPDATE v3_publication SET state='PUBLISHED',git_commit=? "
                    "WHERE station_code=? AND observation_date=? AND state='PENDING'",
                    (commit, station, day),
                )
        return "publicaci�n completada"
