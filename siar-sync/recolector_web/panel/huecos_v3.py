"""Planificar Andalucía a partir de observaciones y ausencias confirmadas de V3."""
import csv,fcntl,hashlib,json,os,re,sqlite3,time
from contextlib import contextmanager
from datetime import date,timedelta,datetime,timezone
from pathlib import Path

CSV_ROOT=Path('/home/josep/siar-sync-v3-data/csv')
LEDGER=Path('/home/josep/siar-sync-v3-data/ledger/state.sqlite')
COLUMNS=('Fecha','TempMedia','TempMax','HorMinTempMax','TempMin','HorMinTempMin','HumedadMedia','HumedadMax','HorMinHumMax','HumedadMin','HorMinHumMin','VelViento','DirViento','VelVientoMax','HorMinVelMax','DirVientoVelMax','Radiacion','Precipitacion','TempSuelo1','TempSuelo2','EtPMon','PePMon','Estacion')

@contextmanager
def read_lock(root,stop=None):
 fd=os.open(root/'.v3.lock',os.O_RDWR|os.O_NOFOLLOW)
 try:
  while True:
   try:fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB);break
   except BlockingIOError:
    if stop and stop.exists():raise RuntimeError('Parada solicitada mientras se esperaba la lectura de V3')
    time.sleep(1)
  try:yield
  finally:fcntl.flock(fd,fcntl.LOCK_UN)
 finally:os.close(fd)

def coverage(code,csv_root=CSV_ROOT,ledger=LEDGER,stop=None):
 if not re.fullmatch(r'[A-Z0-9]{2,12}',code):raise ValueError('Estación inválida')
 observed=set();empty=set();digest=None
 with read_lock(csv_root,stop):
  path=csv_root/(code+'_datos_completos.csv')
  if path.is_symlink():raise ValueError('CSV V3 enlazado')
  if path.exists():
   fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
   with os.fdopen(fd,'rb') as h:raw=h.read()
   digest=hashlib.sha256(raw).hexdigest();r=csv.DictReader(raw.decode('utf-8-sig').splitlines())
   if tuple(r.fieldnames or ())!=COLUMNS:raise ValueError('Cabecera V3 incorrecta: '+code)
   seen=set()
   for row in r:
    if None in row or any(v is None for v in row.values()) or row['Estacion'].strip().upper()!=code:raise ValueError('Fila V3 inválida: '+code)
    day=date.fromisoformat(row['Fecha'].strip())
    if day in seen:raise ValueError('Fecha duplicada en V3: '+code)
    seen.add(day)
    if any(row[k].strip() for k in COLUMNS[1:-1]):observed.add(day)
    else:empty.add(day)
  if not ledger.is_file() or ledger.is_symlink():raise ValueError('Libro V3 no disponible')
  db=sqlite3.connect('file:'+str(ledger)+'?mode=ro',uri=True,timeout=10)
  try:
   db.execute('BEGIN');legacy=dict(db.execute('select observation_date,gap_status from gap_ledger where station_code=?',(code,)));runtime=dict(db.execute('select observation_date,gap_status from runtime_gaps where station_code=?',(code,)));legacy.update(runtime)
  finally:db.rollback();db.close()
 confirmed=set();inconsistent=[]
 for ds,status in legacy.items():
  day=date.fromisoformat(ds)
  if status=='CONFIRMED_NO_DATA':confirmed.add(day)
  elif status=='RECOVERED' and day not in observed:inconsistent.append(ds)
 if inconsistent:print('AVISO_V3',code,'recuperados_sin_valores',len(inconsistent),'primera_fecha',inconsistent[0],flush=True)
 return observed,confirmed,digest,empty,{date.fromisoformat(x) for x in inconsistent}

def runs(days,max_days=366):
 result=[]
 for day in sorted(days):
  if result and day==result[-1][1]+timedelta(days=1) and (result[-1][1]-result[-1][0]).days+1<max_days:result[-1]=(result[-1][0],day)
  else:result.append((day,day))
 return result

def insert_pending(db,code,a,b,priority=0):
 db.execute("INSERT INTO web_tasks(station,start,end,priority,status) VALUES(?,?,?,?,?) ON CONFLICT(station,start,end) DO UPDATE SET status='PENDING',attempts=0,error=NULL,priority=excluded.priority WHERE web_tasks.status='SKIPPED_V3'",(code,a.isoformat(),b.isoformat(),priority,'PENDING'))

def plan(cfg,db,root,csv_root=CSV_ROOT,ledger=LEDGER):
 if cfg['community']!='01':raise ValueError('El cruce solo se aplica a Andalucía')
 summary={'community':'01','created_utc':datetime.now(timezone.utc).isoformat(),'criterion':'CSV V3 con valores y ausencias confirmadas; fechas sin valores o pendientes siguen consultables','stations':[]}
 for st in cfg['stations']:
  code=st['code'];a=max(date.fromisoformat(cfg['start']),date.fromisoformat(st['installed']));b=min(date.fromisoformat(cfg['end']),date.fromisoformat(st['closed']) if st['closed'] else date.fromisoformat(cfg['end']))
  if b<a:continue
  observed,confirmed,digest,empty,inconsistent=coverage(code,csv_root,ledger,root/'stop.request');days={a+timedelta(days=i) for i in range((b-a).days+1)};obs=days&observed;conf=days&confirmed-obs
  accounted=set()
  for lo,hi in db.execute("select start,end from web_tasks where station=? and status in ('DONE','FAILED','PENDING')",(code,)):
   lo=max(a,date.fromisoformat(lo));hi=min(b,date.fromisoformat(hi))
   if hi>=lo:accounted.update(lo+timedelta(days=i) for i in range((hi-lo).days+1))
  needed=days-obs-conf-accounted
  with db:
   for lo,hi in runs(needed):insert_pending(db,code,lo,hi)
  summary['stations'].append({'station':code,'period_days':len(days),'observed_v3':len(obs),'confirmed_no_data_v3':len(conf),'previously_planned':len(accounted-(obs|conf)),'new_days_to_query':len(needed),'new_blocks':len(runs(needed)),'csv_sha256':digest,'empty_rows_v3':len(empty&days),'recovered_without_values':len(inconsistent&days)})
  print('PLAN_V3',code,'ya_en_v3',len(obs),'ausencias_confirmadas',len(conf),'nuevos_dias',len(needed),flush=True)
 summary['totals']={k:sum(x[k] for x in summary['stations']) for k in ('period_days','observed_v3','confirmed_no_data_v3','previously_planned','new_days_to_query','new_blocks','recovered_without_values')}
 tmp=root/'plan_v3.tmp';tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2));os.replace(tmp,root/'plan_v3.json');return summary

def recheck(db,root,station,start,end,csv_root=CSV_ROOT,ledger=LEDGER):
 a=date.fromisoformat(start);b=date.fromisoformat(end);observed,confirmed,_,_,_=coverage(station,csv_root,ledger,root/'stop.request');days={a+timedelta(days=i) for i in range((b-a).days+1)};missing=days-observed-confirmed
 if missing==days:return False
 with db:
  if not missing:db.execute("update web_tasks set status='SKIPPED_V3',error=NULL where station=? and start=? and end=? and status='PENDING'",(station,start,end))
  else:
   db.execute("update web_tasks set status='SPLIT_V3',error=NULL where station=? and start=? and end=? and status='PENDING'",(station,start,end))
   for lo,hi in runs(missing):insert_pending(db,station,lo,hi)
 print('REPLAN_V3',station,start,end,'omitidos',len(days)-len(missing),'por_consultar',len(missing),flush=True);return True
