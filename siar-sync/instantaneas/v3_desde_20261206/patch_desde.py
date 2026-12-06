"""Fecha de inicio por trabajo, rango HTTP 400 sin bloqueo, selección por comunidad (6/12/2026)."""
import sys
from pathlib import Path

base = Path(sys.argv[1])


def L(n, s=""):
    return " " * n + s + "\n"


def sub_once(text, old, new, label):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: esperado 1 coincidencia, hay {n}")
    return text.replace(old, new)


def patch(name, pairs):
    p = base / name
    t = p.read_text(encoding="utf-8")
    for label, old, new in pairs:
        t = sub_once(t, old, new, f"{name}/{label}")
    p.write_text(t, encoding="utf-8")


# ---------------- planner_ledger.py ----------------
patch("planner_ledger.py", [
    ("firma",
     "def plan_from_ledger(connection, station, *, observed_dates, cursor_provenance, limits, requested_target, now, initial_scan_authorized=False):",
     "def plan_from_ledger(connection, station, *, observed_dates, cursor_provenance, limits, requested_target, now, initial_scan_authorized=False, start_floor=None):"),
    ("suelo",
     L(8, "observed_dates=tuple(observed_dates)"),
     L(8, "if start_floor is not None and start_floor > station.installed_on:")
     + L(12, "# Job-level first date: earlier days are outside this job, not missing.")
     + L(12, "from dataclasses import replace")
     + L(12, "station = replace(station, installed_on=start_floor)")
     + L(12, "entries = [(day, entry) for day, entry in entries if day >= start_floor]")
     + L(12, "observed_dates = [day for day in observed_dates if day >= start_floor]")
     + L(8, "observed_dates=tuple(observed_dates)")),
])

# ---------------- worker_v3.py ----------------
patch("worker_v3.py", [
    ("firma",
     "    def run(self, station, *, requested_target, now, limits):\n",
     "    def run(self, station, *, requested_target, now, limits, start_floor=None):\n"),
    ("suelo tras cierre",
     L(8, "csv_path = self.guard.csv_path(station.code)"),
     L(8, "if start_floor is not None and station.closed_on is not None and start_floor > station.closed_on:")
     + L(12, "# Nothing of this station falls on or after the requested first date.")
     + L(12, 'return {"safe_target": min(requested_target, station.closed_on).isoformat(),')
     + L(20, '"requested": 0, "stored": 0, "no_data": 0, "failed": 0}')
     + "\n"
     + L(8, "csv_path = self.guard.csv_path(station.code)")),
    ("plan con suelo",
     L(16, "initial_scan_authorized=True,") + L(12, ")"),
     L(16, "initial_scan_authorized=True,") + L(16, "start_floor=start_floor,") + L(12, ")")),
    ("HTTP 400 no bloquea",
     L(24, 'if failure != "QUOTA" and isinstance(self.provider, LiveSiarProvider):'),
     L(24, 'if (failure == "HTTP_ERROR" and http_status == 400')
     + L(32, "and isinstance(self.provider, LiveSiarProvider)):")
     + L(28, "# SIAR rejects this request (e.g. dates before the API archive).")
     + L(28, "# Keep the station moving: if the whole planned range was rejected,")
     + L(28, "# its other days share that answer and retry later with back-off.")
     + L(28, "if day == planned_range.start and planned_range.end > day:")
     + L(32, "rest = day + timedelta(days=1)")
     + L(32, "while rest <= planned_range.end:")
     + L(36, "self.ledger.record_response(")
     + L(40, "station.code, rest, range_start=day, range_end=planned_range.end,")
     + L(40, "requested_at=event_now, http_status=400, records_returned=None,")
     + L(40, 'valid_payload=False, evidence_ref=f"fixture/{station.code}/{rest.isoformat()}",')
     + L(40, 'failure="HTTP_ERROR",')
     + L(36, ")")
     + L(36, "failed += 1")
     + L(36, "rest += timedelta(days=1)")
     + L(32, "break")
     + L(28, "day += timedelta(days=1)")
     + L(28, "continue")
     + "\n"
     + L(24, 'if failure != "QUOTA" and isinstance(self.provider, LiveSiarProvider):')),
])

# ---------------- jobs_v3.py ----------------
patch("jobs_v3.py", [
    ("columna",
     L(8, 'connection.execute(') + L(12, '"CREATE TABLE IF NOT EXISTS v3_job_wait_reason "'),
     L(8, 'if "start_date" not in [r[1] for r in connection.execute("PRAGMA table_info(v3_jobs)")]:')
     + L(12, '# Optional first date of a job (NULL: station installation date).')
     + L(12, 'connection.execute("ALTER TABLE v3_jobs ADD COLUMN start_date TEXT")')
     + L(8, 'connection.execute(') + L(12, '"CREATE TABLE IF NOT EXISTS v3_job_wait_reason "')),
    ("select",
     L(16, "SELECT station_code, target_date, state, resume_at_utc") + L(16, "FROM v3_jobs WHERE job_id=?"),
     L(16, "SELECT station_code, target_date, state, resume_at_utc, start_date") + L(16, "FROM v3_jobs WHERE job_id=?")),
    ("target",
     L(12, 'target = date.fromisoformat(row["target_date"])'),
     L(12, 'target = date.fromisoformat(row["target_date"])')
     + L(12, 'start = date.fromisoformat(row["start_date"]) if row["start_date"] else None')),
    ("run",
     L(16, "limits=limits,") + L(12, ")") + L(8, "except Exception:"),
     L(16, "limits=limits,") + L(16, '**({"start_floor": start} if start else {}),') + L(12, ")") + L(8, "except Exception:")),
    ("pendientes",
     L(12, '"WHERE station_code=? AND observation_date<=? "')
     + L(12, '"AND gap_status=\'PENDING_RETRY\'",')
     + L(12, "(station.code, target.isoformat()),"),
     L(12, '"WHERE station_code=? AND observation_date<=? AND observation_date>=? "')
     + L(12, '"AND gap_status=\'PENDING_RETRY\'",')
     + L(12, '(station.code, target.isoformat(), start.isoformat() if start else "0000-00-00"),')),
])

# ---------------- queue_v3.py ----------------
patch("queue_v3.py", [
    ("firma", "def enqueue(connection, stations, codes, target, *, now):",
     "def enqueue(connection, stations, codes, target, *, now, start=None):"),
    ("valida",
     L(4, "if any(target < by_code[code].installed_on for code in requested):"),
     L(4, "if start is not None and (type(start) is not date or start > target):")
     + L(8, 'raise ValueError("fecha inicial inválida o posterior a la final")')
     + L(4, "if any(target < by_code[code].installed_on for code in requested):")),
    ("activo",
     L(16, '"AND state IN (\'QUEUED\',\'RUNNING\',\'WAITING_QUOTA\')",')
     + L(16, "(code, target.isoformat()),"),
     L(16, '"AND state IN (\'QUEUED\',\'RUNNING\',\'WAITING_QUOTA\') AND COALESCE(start_date,\'\')=?",')
     + L(16, '(code, target.isoformat(), start.isoformat() if start else ""),')),
    ("insert",
     L(16, '"INSERT INTO v3_jobs(station_code,target_date,state,resume_at_utc,updated_at_utc) "')
     + L(16, "\"VALUES (?,?,'QUEUED',NULL,?)\", (code, target.isoformat(), stamp),"),
     L(16, '"INSERT INTO v3_jobs(station_code,target_date,state,resume_at_utc,updated_at_utc,start_date) "')
     + L(16, "\"VALUES (?,?,'QUEUED',NULL,?,?)\", (code, target.isoformat(), stamp,")
     + L(16, " start.isoformat() if start else None),")),
    ("cli",
     L(4, 'parser.add_argument("estaciones", nargs="+", help="códigos de estación")'),
     L(4, 'parser.add_argument("--desde", help="fecha inicial AAAA-MM-DD (por defecto, instalación)")')
     + L(4, 'parser.add_argument("estaciones", nargs="+", help="códigos de estación")')),
    ("cli llamada",
     "ids = enqueue(ledger.connection, stations, codes, date.fromisoformat(args.hasta), now=now)",
     "ids = enqueue(ledger.connection, stations, codes, date.fromisoformat(args.hasta), now=now,\n"
     "                      start=date.fromisoformat(args.desde) if args.desde else None)"),
])

# ---------------- web_v3.py ----------------
patch("web_v3.py", [
    ("modelo", L(4, "target: date") + "\n",
     L(4, "target: date") + L(4, "start: date | None = None") + "\n"),
    ("jobs api", '"SELECT job_id,station_code,target_date,state,resume_at_utc,reason "',
     '"SELECT job_id,station_code,start_date,target_date,state,resume_at_utc,reason "'),
    ("submit", "ids = enqueue(ledger.connection, snapshot.stations, selection.stations, selection.target, now=now)",
     "ids = enqueue(ledger.connection, snapshot.stations, selection.stations, selection.target, now=now,\n"
     "                              start=selection.start)"),
])

# ---------------- v3_interface.html ----------------
patch("v3_interface.html", [
    ("cabecera", "<th>Seleccionar</th><th>Código</th>",
     '<th><label title="Seleccionar todas las estaciones de la comunidad"><input type="checkbox" id="select-all-stations"> Todas</label></th><th>Código</th>'),
    ("desde",
     '<p><label>Fecha final <input type="text" id="target"',
     '<p><label>Consultar desde <select id="start-mode"><option value="date" selected>la fecha indicada</option>'
     '<option value="install">la instalación de cada estación</option></select></label> '
     '<input type="text" id="start" value="01/01/2000" placeholder="dd/mm/aaaa" inputmode="numeric" maxlength="10" '
     'title="SIAR no sirve por la API datos anteriores a 1999"></p>\n'
     '<p><label>Fecha final <input type="text" id="target"'),
    ("marcar todas",
     "let dr=document.createElement('tr');",
     "cb.addEventListener('change',syncAllStations);let dr=document.createElement('tr');"),
    ("fin load", "cell(dr,v);byId('data').append(dr)}}",
     "cell(dr,v);byId('data').append(dr)}syncAllStations()}\n"
     "function syncAllStations(){const boxes=[...byId('stations').querySelectorAll('input[type=checkbox]')],all=byId('select-all-stations');"
     "all.checked=boxes.length>0&&boxes.every(b=>b.checked);all.indeterminate=!all.checked&&boxes.some(b=>b.checked)}\n"
     "byId('select-all-stations').addEventListener('change',e=>{for(const b of byId('stations').querySelectorAll('input[type=checkbox]'))b.checked=e.target.checked;syncAllStations()});\n"
     "byId('start-mode').addEventListener('change',()=>{byId('start').disabled=byId('start-mode').value!=='date'});\n"
     "byId('community').addEventListener('change',()=>{byId('select-all-stations').checked=false});"),
    ("envío",
     "target=fechaISO(byId('target').value);if(!stations.length||!target){byId('message').textContent='Selecciona estaciones y una fecha válida en formato dd/mm/aaaa.';return}",
     "target=fechaISO(byId('target').value),byDate=byId('start-mode').value==='date',start=byDate?fechaISO(byId('start').value):null;"
     "if(!stations.length||!target||(byDate&&!start)){byId('message').textContent='Selecciona estaciones y fechas válidas en formato dd/mm/aaaa.';return}"
     "if(start&&start>target){byId('message').textContent='La fecha inicial es posterior a la final.';return}"),
    ("cuerpo", "body:JSON.stringify({stations,target})", "body:JSON.stringify({stations,target,start})"),
    ("tabla trabajos", "fecha(j.target_date),j.reason===",
     "(j.start_date?fecha(j.start_date)+' → ':'instalación → ')+fecha(j.target_date),j.reason==="),
])
print("parche aplicado")
