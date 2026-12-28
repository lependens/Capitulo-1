import csv,sqlite3,json,hashlib,datetime,os
from pathlib import Path
from extremadura_noche import COLUMNS,normalize
src=Path('/home/josep/siar-web-extremadura-anual-20261130'); base=Path('/home/josep/siar-sync-v3-data'); stage=base/'preparacion-extremadura-20261201';stage.mkdir(mode=0o700,exist_ok=False);(stage/'csv').mkdir(mode=0o700)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
a=sqlite3.connect('file:'+str(src/'progreso.sqlite')+'?mode=ro',uri=True);b=sqlite3.connect(stage/'progreso-origen.sqlite');a.backup(b);assert b.execute('pragma integrity_check').fetchone()[0]=='ok';a.close()
status=dict(b.execute('select status,count(*) from web_tasks group by status'));assert status.get('PENDING',0)==0 and status.get('FAILED',0)==0
catalog=json.loads(Path('/home/josep/siar-web-opt-ba206-20261201/extremadura_estaciones.json').read_text(encoding='utf8'))['stations']; assert len(catalog)==56
manifest=[]; omit=0;onlysoil=[]
for st in catalog:
 code=st['code'];f=src/(code+'_datos_web_v3.csv'); assert f.is_file() and not f.is_symlink();before=sha(f);out=stage/'csv'/(code+'_datos_completos.csv');seen=set();count=0
 with f.open(encoding='utf-8-sig',newline='') as h,out.open('x',encoding='utf8',newline='') as w:
  reader=csv.DictReader(h);assert tuple(reader.fieldnames)==COLUMNS;writer=csv.DictWriter(w,fieldnames=COLUMNS,lineterminator='\n');writer.writeheader()
  for row in reader:
   assert None not in row and all(v is not None for v in row.values());day=datetime.date.fromisoformat(row['Fecha']);assert day.isoformat()==row['Fecha'] and row['Estacion']==code and day not in seen;seen.add(day)
   if code=='BA206' and row['TempSuelo1']:
    omit+=1;row['TempSuelo1']=''
   if not any(row[k] for k in COLUMNS if k not in ('Fecha','Estacion')):
    onlysoil.append((code,day.isoformat()));continue
   writer.writerow(row);count+=1
  w.flush();os.fsync(w.fileno())
 assert before==sha(f);manifest.append({'station':code,'source_file':str(f),'source_sha256':before,'output_file':str(out),'output_sha256':sha(out),'rows':count})
print('CSV_READY',len(manifest),'rows',sum(x['rows'] for x in manifest),'soil_omitted',omit,'only_soil',len(onlysoil),flush=True)
missing=stage/'fechas-pendientes-revision.csv'; seen=set();counts={}
with missing.open('x',encoding='utf8',newline='') as h:
 w=csv.writer(h,lineterminator='\n');w.writerow(['estacion','fecha','tipo_evidencia','intervalo_inicio','intervalo_fin','hash_bloque'])
 for st,start,end,digest,data,rawmiss in b.execute('select station,start,end,sha256,data,missing from blocks order by station,start'):
  obj=json.loads(data); bydate={}
  for row in obj['rows']:
   norm=normalize(st,obj['headers'],row); bydate[norm[0]]=norm
  for day in json.loads(rawmiss):
   key=(st,day); assert key not in seen,('duplicado pendiente',key);seen.add(key)
   n=bydate.get(day);typ='FECHA_SIN_FILA' if n is None else 'FILA_SIN_VALORES'
   w.writerow([st,day,typ,start,end,digest]);counts[typ]=counts.get(typ,0)+1
 for st,day in onlysoil:
  if (st,day) not in seen:w.writerow([st,day,'SOLO_COLUMNA_EXCLUIDA','','','']);counts['SOLO_COLUMNA_EXCLUIDA']=counts.get('SOLO_COLUMNA_EXCLUIDA',0)+1
 h.flush();os.fsync(h.fileno())
result={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':status,'source_sqlite':str(src/'progreso.sqlite'),'snapshot_sha256':sha(stage/'progreso-origen.sqlite'),'pending':counts,'pending_file_sha256':sha(missing),'excluded_BA206_soil_values':omit,'files':manifest};(stage/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');print('STAGE',stage,'PENDING',counts,'MANIFEST',sha(stage/'manifest.json'),flush=True)
