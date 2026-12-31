import sys,os,json,hashlib,sqlite3,csv,fcntl,subprocess,tempfile
from pathlib import Path
sys.path.insert(0,'/home/josep/siar-sync-v3/siar-sync')
import siar_worker
from siar_sync_v3.scheduler_service_v3 import load_credentials
ROOT=Path('/home/josep/siar-sync-v3-data');LOT=Path(sys.argv[1]).resolve();assert (ROOT/'preparaciones-web').resolve() in LOT.parents;REPO=ROOT/'publication';info=json.loads((LOT/'informe.json').read_text());codes=[x['station'] for x in info['stations']]; locks=[]
def git(*args):return subprocess.run(['git',*args],cwd=REPO,check=True,capture_output=True).stdout
try:
 for p in (ROOT/'ledger/scheduler.lock',ROOT/'ledger/.v3-jobs.lock',ROOT/'csv/.v3.lock'):
  fd=os.open(p,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(fd)
 if git('branch','--show-current').strip()!=b'main' or git('status','--porcelain').strip():raise ValueError('Publicación no está limpia en main')
 db=sqlite3.connect(ROOT/'ledger/state.sqlite',timeout=10);pending=db.execute("select station_code,observation_date,raw_sha256 from v3_publication where state='PENDING' and station_code in ("+','.join('?'*len(codes))+')',codes).fetchall();assert len(pending)==sum(x['rows'] for x in info['stations'])
 pending_by_station={}
 for station,day,digest in pending:pending_by_station.setdefault(station,[]).append((day,digest))
 folder=REPO/'datos_siar_v3';folder.mkdir(exist_ok=True);paths=[];digests={}
 for item in info['stations']:
  code=item['station'];name=code+'_datos_completos.csv';source=ROOT/'csv'/name
  if source.is_symlink():raise ValueError('CSV enlazado')
  raw=source.read_bytes();digest=hashlib.sha256(raw).hexdigest();assert digest==item['source_csv_sha256']
  with source.open(encoding='utf8',newline='') as h:days={r['Fecha'] for r in csv.DictReader(h)}
  assert all(day in days and h==digest for day,h in pending_by_station[code]);target=folder/name
  if target.exists() or target.is_symlink():raise ValueError('Destino de publicación ya existe: '+name)
  fd,tmp=tempfile.mkstemp(prefix='.manual-',dir=folder)
  try:
   with os.fdopen(fd,'wb') as out:out.write(raw);out.flush();os.fsync(out.fileno())
   os.link(tmp,target,follow_symlinks=False)
  finally:os.unlink(tmp)
  paths.append('datos_siar_v3/'+name);digests[name]=digest
 provenance={'source':'SIAR web, recolección manual automatizada sin API','scope':info['name'],'snapshot_sha256':info['snapshot_sha256'],'dates_pending_review':sum(x.get('missing',0) for x in info['stations']),'rows':len(pending),'excluded_soil_extra':'Valores de suelo web excluidos de la copia V3; originales preservados en SQLite','stations':[{'station':x['station'],'rows':x['rows'],'csv_sha256':x['source_csv_sha256'],'excluded_soil_rows':x['soil_values_excluded_rows']} for x in info['stations']]}
 auditdir=LOT/'auditoria-web';sample=json.loads((auditdir/'muestra.json').read_text());checks={}
 for code in codes:
  result=json.loads((auditdir/(code+'.json')).read_text());assert len(result)==3 and all(x['status']=='PASS' for x in result);assert [x['date'] for x in result]==[x['Fecha'] for x in sample['rows'][code]];checks[code]=[{'date':x['date'],'status':x['status']} for x in result]
 with (LOT/'fechas-revision.csv').open() as f: review=sum(1 for x in csv.DictReader(f) if x['periodo_catalogo']=='DENTRO')
 provenance['dates_pending_review']=review
 provenance['dates_without_values_or_missing_from_block']=sum(x.get('missing',0) for x in info['stations'])
 provenance['web_audit']={'seed':sample['seed'],'stations':len(checks),'dates':sum(map(len,checks.values())),'results':checks,'detail_location_server':str(auditdir)}
 failed=json.loads((LOT/'bloques-fallidos.json').read_text())
 provenance['scope_note']=info.get('scope_note')
 provenance['failed_blocks_total_community']=len(failed)
 provenance['failed_blocks']=[{'station':x['station'],'start':x['start'],'end':x['end'],'attempts':x['attempts'],'error_type':x['error'].split(':',1)[0] if x.get('error') else None,'included_in_batch':x['station'] in codes} for x in failed]
 provenance['failed_blocks_note']='Estos intervalos no se interpretan como ausencias confirmadas y requieren reintento; pueden afectar a estaciones con otros periodos importados.'
 original=Path('/home/josep/siar-sync-v3-data/preparaciones-web/20261202T195659Z/10/informe.json')
 fullinfo=json.loads(original.read_text())
 provenance['other_stations']=[{'station':x['station'],'rows':x['rows'],'already_in_v3':x['same'],'dates_without_values':x['missing']} for x in fullinfo['stations'] if x['station'] not in codes]
 provenance['other_stations_note']='Las estaciones que no se incluyen en el lote se consignan aquí; las fechas vacías no son confirmaciones de ausencia.'
 prov=folder/'procedencia';prov.mkdir(exist_ok=True);record=prov/(LOT.parent.name+'-'+LOT.name+'-siar-web.json')
 with record.open('x',encoding='utf8') as out:json.dump(provenance,out,ensure_ascii=False,indent=2);out.write('\n')
 paths.append('datos_siar_v3/procedencia/'+record.name);pdigest=hashlib.sha256(record.read_bytes()).hexdigest()
 load_credentials();token=os.environ.get('GITHUB_TOKEN');assert token
 siar_worker.REPO_PATH=str(REPO);ok,msg=siar_worker.push_to_github(token,relative_paths=paths)
 if not ok:raise RuntimeError('Publicación fallida; pendientes conservados: '+str(msg)[:200])
 commit=git('rev-parse','HEAD').decode().strip()
 for name,digest in digests.items():assert hashlib.sha256(git('show','HEAD:datos_siar_v3/'+name)).hexdigest()==digest
 assert hashlib.sha256(git('show','HEAD:datos_siar_v3/procedencia/'+record.name)).hexdigest()==pdigest
 with db:
  for code in codes:db.execute("update v3_publication set state='PUBLISHED',git_commit=? where station_code=? and state='PENDING'",(commit,code))
  assert db.execute("select count(*) from v3_publication where git_commit=? and station_code in ("+','.join('?'*len(codes))+')',[commit]+codes).fetchone()[0]==len(pending)
 (LOT/'publicacion.json').write_text(json.dumps({'status':'PUBLISHED','commit':commit,'stations':len(codes),'rows':len(pending),'provenance':'datos_siar_v3/procedencia/'+record.name},indent=2))
 print('PUBLICADO',commit,'ESTACIONES',len(codes),'FILAS',len(pending),flush=True)
finally:
 os.environ.pop('GITHUB_TOKEN',None);os.environ.pop('SIAR_NIF',None);os.environ.pop('SIAR_PASSWORD',None)
 for fd in reversed(locks):fcntl.flock(fd,fcntl.LOCK_UN);os.close(fd)
