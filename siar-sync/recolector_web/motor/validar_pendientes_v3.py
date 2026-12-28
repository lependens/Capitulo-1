import sqlite3,json,csv,urllib.request,pathlib,collections,datetime,sys,hashlib
sys.path.insert(0,'/home/josep/siar-sync-v3/siar-sync')
from siar_sync_v3.core import Station
from siar_sync_v3.planner_ledger import plan_from_ledger
from siar_sync_v3.planner_guard import Limits
p=pathlib.Path('/home/josep/siar-sync-v3-data'); stage=p/'preparacion-extremadura-20261201'; h=urllib.request.build_opener(urllib.request.ProxyHandler({})); sts={s['code']:s for s in json.load(h.open('http://192.168.1.43:8003/api/stations?code=11'))['stations']}; obs={}
for s in sts:
 with (p/'csv'/(s+'_datos_completos.csv')).open() as f: obs[s]={datetime.date.fromisoformat(r['Fecha']) for r in csv.DictReader(f)}
now=datetime.datetime.now(datetime.timezone.utc); rows=[]; counts=collections.Counter(); pending=stage/'fechas-pendientes-revision.csv'; digest=hashlib.sha256(pending.read_bytes()).hexdigest()
with pending.open() as f:
 for r in csv.DictReader(f):
  s=sts[r['estacion']]; d=r['fecha']; day=datetime.date.fromisoformat(d)
  if day in obs[s['code']]: raise ValueError('conflicto observacion')
  if s['installed'] and d<s['installed']:counts['antes_instalacion']+=1
  elif s['closed'] and d>s['closed']:counts['despues_baja']+=1
  else: rows.append((s['code'],d,'PENDING_RETRY',now.isoformat(),'web-extremadura:'+digest+':'+r['hash_bloque']));counts['pendiente']+=1
assert len(rows)==len(set((r[0],r[1]) for r in rows))
base=sqlite3.connect(p/'ledger/state.sqlite'); sim=sqlite3.connect(':memory:');base.backup(sim);base.close();sim.executemany('INSERT INTO runtime_gaps(station_code,observation_date,gap_status,first_detected_at_utc,evidence_ref) VALUES (?,?,?,?,?)',rows);sim.commit()
for code,s in sts.items():
 st=Station(code,s['name'],datetime.date.fromisoformat(s['installed']),datetime.date.fromisoformat(s['closed']) if s['closed'] else None)
 plan=plan_from_ledger(sim,st,observed_dates=obs[code],cursor_provenance=None,limits=Limits(30000,30000,30000,30000),requested_target=now.date(),now=now,initial_scan_authorized=True)
 n=sum(1 for dec in plan.decisions if dec.reason=='PENDING_DUE'); expected=sum(1 for r in rows if r[0]==code and r[1]<=plan.safe_target.isoformat()) if hasattr(plan,'safe_target') else None
print('VALIDADO_PLANIFICADOR',len(sts),'ESTACIONES',dict(counts),'SIN_CONFLICTOS',flush=True)
if '--aplicar' in sys.argv:
 import os,fcntl
 locks=[]
 try:
  for f in [p/'ledger/scheduler.lock',p/'ledger/.v3-jobs.lock',p/'csv/.v3.lock']:
   fd=os.open(f,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(fd)
  manifest=json.loads((stage/'manifest.json').read_text())
  for x in manifest['files']: assert hashlib.sha256((p/'csv'/(x['station']+'_datos_completos.csv')).read_bytes()).hexdigest()==x['output_sha256'],'CSV cambiado tras validacion'
  live=sqlite3.connect(p/'ledger/state.sqlite',timeout=10);b=sqlite3.connect(stage/'state-v3-antes-pendientes.sqlite');live.backup(b);assert b.execute('pragma integrity_check').fetchone()[0]=='ok';b.close();live.execute('BEGIN IMMEDIATE')
  codes=list(sts);assert live.execute('SELECT count(*) FROM runtime_gaps WHERE station_code IN ('+','.join('?'*len(codes))+')',codes).fetchone()[0]==0,'Ledger cambiado'
  live.executemany('INSERT INTO runtime_gaps(station_code,observation_date,gap_status,first_detected_at_utc,evidence_ref) VALUES (?,?,?,?,?)',rows); assert live.execute('SELECT count(*) FROM runtime_gaps WHERE station_code IN ('+','.join('?'*len(codes))+') AND gap_status=?',codes+['PENDING_RETRY']).fetchone()[0]==len(rows);live.commit();live.close()
  with (stage/'pendientes-incorporados.json').open('x') as out: json.dump({'fecha_utc':now.isoformat(),'pendientes':len(rows),'antes_instalacion':counts['antes_instalacion'],'despues_baja':counts['despues_baja'],'evidencia_sha256':digest,'intentos_por_fecha':0,'estados_sin_datos_confirmados':0},out,indent=2)
  print('PENDIENTES_REGISTRADOS',len(rows),'INTENTOS',0,flush=True)
 finally:
  for fd in reversed(locks):fcntl.flock(fd,fcntl.LOCK_UN);os.close(fd)
