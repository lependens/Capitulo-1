import csv,json,hashlib,sqlite3,os,sys,fcntl,tempfile,shutil,datetime
from pathlib import Path
ROOT=Path('/home/josep/siar-sync-v3-data');LOT=Path(sys.argv[1]).resolve();assert (ROOT/'preparaciones-web').resolve() in LOT.parents;dest=ROOT/'csv';info=json.loads((LOT/'informe.json').read_text());codes=[x['station'] for x in info['stations']];sha=lambda b:hashlib.sha256(b).hexdigest(); fs=[];rows=[];gaps=[]
for s in info['stations']:
 if s.get('conflicts') or s['state']=='ERROR':raise ValueError('Estación con error o conflicto')
 path=LOT/'csv'/(s['station']+'_datos_completos.csv');raw=path.read_bytes()
 if sha(raw)!=s['source_csv_sha256']:raise ValueError('CSV alterado')
 with path.open(encoding='utf8',newline='') as h:
  reader=csv.DictReader(h); r=list(reader)
  if len(r)!=s['rows'] or len({x['Fecha'] for x in r})!=len(r):raise ValueError('Filas inconsistentes')
  rows.extend((s['station'],x['Fecha'],s['source_csv_sha256'],'PENDING',None) for x in r)
 fs.append((path,dest/path.name,s['source_csv_sha256']))
with (LOT/'fechas-revision.csv').open() as h:
 for x in csv.DictReader(h):
  if x['periodo_catalogo']=='DENTRO':gaps.append((x['estacion'],x['fecha'],'PENDING_RETRY',datetime.datetime.now(datetime.timezone.utc).isoformat(),'siar-web:'+x['sha256_bloque']))
assert codes and len(codes)==len(set(codes)) and len(rows)==sum(x['rows'] for x in info['stations']) and len(set((x[0],x[1]) for x in gaps))==len(gaps)
assert not (set((x[0],x[1]) for x in rows)&set((x[0],x[1]) for x in gaps))
print('VERIFICADO',len(codes),len(rows),'FECHAS_A_REVISAR',len(gaps),flush=True)
if '--aplicar' not in sys.argv:sys.exit(0)
locks=[];created=[];db=None;committed=False
try:
 for p in (ROOT/'ledger/scheduler.lock',ROOT/'ledger/.v3-jobs.lock',dest/'.v3.lock'):
  fd=os.open(p,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(fd)
 db=sqlite3.connect(ROOT/'ledger/state.sqlite',timeout=10);backup=sqlite3.connect(LOT/'antes-importacion.sqlite');db.backup(backup);assert backup.execute('pragma integrity_check').fetchone()[0]=='ok';backup.close();db.execute('BEGIN IMMEDIATE')
 for table in ('gap_ledger','runtime_gaps','v3_publication','station_cursor'):
  assert db.execute('select count(*) from '+table+' where station_code in ('+','.join('?'*len(codes))+')',codes).fetchone()[0]==0,'Estado previo encontrado: '+table
 assert all(not target.exists() and not target.is_symlink() for _,target,_ in fs),'Ya existe CSV de destino'
 journal=LOT/'importacion.json';assert not journal.exists();journal.write_text(json.dumps({'status':'PREPARANDO','created':[str(x[1]) for x in fs]},indent=2));
 for source,target,digest in fs:
  fd,tmp=tempfile.mkstemp(prefix='.import-',dir=dest)
  try:
   with os.fdopen(fd,'wb') as out,source.open('rb') as inp:shutil.copyfileobj(inp,out);out.flush();os.fsync(out.fileno())
   assert sha(Path(tmp).read_bytes())==digest;os.link(tmp,target,follow_symlinks=False);created.append(target)
  finally:os.unlink(tmp)
 db.executemany('INSERT INTO runtime_gaps(station_code,observation_date,gap_status,first_detected_at_utc,evidence_ref) VALUES (?,?,?,?,?)',gaps)
 db.executemany('INSERT INTO v3_publication(station_code,observation_date,raw_sha256,state,git_commit) VALUES (?,?,?,?,?)',rows);db.commit();committed=True
 journal.write_text(json.dumps({'status':'INCORPORADO_LOCAL_PENDIENTE_GITHUB','stations':len(codes),'rows':len(rows),'pending_review':len(gaps)},indent=2));print('IMPORTADO_LOCAL',len(created),len(rows),'PENDIENTES_REVISION',len(gaps),flush=True)
except Exception:
 if db:db.rollback()
 if not committed:
  for p in created:
   try:p.unlink()
   except OSError:pass
 raise
finally:
 if db:db.close()
 for fd in reversed(locks):fcntl.flock(fd,fcntl.LOCK_UN);os.close(fd)
