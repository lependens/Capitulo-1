import pathlib,sqlite3,json,os,fcntl,hashlib,shutil,tempfile,datetime,sys
sys.path.insert(0,'/home/josep/siar-sync-v3/siar-sync')
from siar_sync_v3.verified_observations import read_verified_observations
p=pathlib.Path('/home/josep/siar-sync-v3-data'); stage=p/'preparacion-extremadura-20261201'; dest=p/'csv'; m=json.loads((stage/'manifest.json').read_text()); files=m['files']; locks=[]; created=[]
try:
 for f in [p/'ledger/scheduler.lock',p/'ledger/.v3-jobs.lock',dest/'.v3.lock']:
  fd=os.open(f,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(fd)
 codes=[x['station'] for x in files];db=sqlite3.connect(p/'ledger/state.sqlite',timeout=10);db.execute('BEGIN IMMEDIATE')
 assert not any((dest/(x+'_datos_completos.csv')).exists() or (dest/(x+'_datos_completos.csv')).is_symlink() for x in codes),'Destino ocupado'
 assert db.execute('SELECT count(*) FROM runtime_gaps WHERE station_code IN ('+','.join('?'*len(codes))+')',codes).fetchone()[0]==0,'Ledger existente'
 db.rollback(); backup=sqlite3.connect(stage/'state-v3-antes.sqlite');db.backup(backup);assert backup.execute('pragma integrity_check').fetchone()[0]=='ok';backup.close()
 for x in files:
  f=stage/'csv'/(x['station']+'_datos_completos.csv');assert hashlib.sha256(f.read_bytes()).hexdigest()==x['output_sha256'];assert len(read_verified_observations(stage/'csv',x['station'],x['output_sha256']))==x['rows']
 for x in files:
  f=stage/'csv'/(x['station']+'_datos_completos.csv');target=dest/f.name;fd,tmp=tempfile.mkstemp(prefix='.extremadura-import-',dir=dest)
  try:
   with os.fdopen(fd,'wb') as out, f.open('rb') as src: shutil.copyfileobj(src,out);out.flush();os.fsync(out.fileno())
   assert hashlib.sha256(pathlib.Path(tmp).read_bytes()).hexdigest()==x['output_sha256'];os.link(tmp,target,follow_symlinks=False);created.append(target)
  finally: os.unlink(tmp)
 d=os.open(dest,os.O_RDONLY|os.O_DIRECTORY);os.fsync(d);os.close(d)
 for x in files: assert len(read_verified_observations(dest,x['station'],x['output_sha256']))==x['rows']
 report={'fecha_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'csv_cargados':len(files),'filas':sum(x['rows'] for x in files),'manifiesto':str(stage/'manifest.json'),'revision_pendiente':str(stage/'fechas-pendientes-revision.csv'),'v3_ledger_modificado':False,'archivos':[{'station':x['station'],'sha256':x['output_sha256']} for x in files]}
 with (stage/'incorporacion-v3.json').open('x') as out: json.dump(report,out,indent=2);out.flush();os.fsync(out.fileno())
 print('IMPORTADO',report['csv_cargados'],'FILAS',report['filas'],'VALIDADOS',flush=True)
except Exception as e:
 for f in created:
  try: f.unlink()
  except OSError: pass
 print('ERROR',repr(e),'RETIRADOS',len(created),flush=True);raise
finally:
 for fd in reversed(locks): fcntl.flock(fd,fcntl.LOCK_UN);os.close(fd)
