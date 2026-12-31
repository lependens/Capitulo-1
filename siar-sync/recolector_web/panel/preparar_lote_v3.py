import sqlite3,json,csv,hashlib,datetime,os,sys,collections
from pathlib import Path
from decimal import Decimal,InvalidOperation
sys.path.insert(0,'/home/josep/siar-web-dashboard-v2')
from worker import normalize,canon
COMUNIDADES=sys.argv[1:]
if not COMUNIDADES or any(len(c)!=2 or not c.isdigit() for c in COMUNIDADES):sys.exit('Uso: preparar_lote_v3.py CODIGO [CODIGO...]')
BASE=Path('/home/josep/siar-web-comunidades'); V3=Path('/home/josep/siar-sync-v3-data/csv'); dest=Path('/home/josep/siar-sync-v3-data/preparaciones-web')/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');dest.mkdir(parents=True,exist_ok=False)
sha=lambda x:hashlib.sha256(x).hexdigest()
def read_target(code):
 f=V3/(code+'_datos_completos.csv')
 if f.is_symlink():raise ValueError('Destino enlazado')
 if not f.exists():return {},None
 raw=f.read_bytes();rows={};r=csv.DictReader(raw.decode('utf-8-sig').splitlines())
 if tuple(r.fieldnames or ())!=canon.COLUMNS:raise ValueError('Cabecera V3 desconocida')
 for row in r:
  if None in row or row.get('Estacion')!=code or row['Fecha'] in rows:raise ValueError('Conflicto en CSV V3')
  rows[row['Fecha']]=row
 return rows,sha(raw)
def eq(a,b):
 if a==b:return True
 if not a or not b:return False
 try:return Decimal(a)==Decimal(b)
 except InvalidOperation:return False
summary={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'PREPARACION_NO_IMPORTADA','communities':{},'note':'Copia de trabajo; requiere nueva verificación, tratamiento de conflictos y revisión del ledger antes de importar o publicar'}
for community in COMUNIDADES:
 src=BASE/community; folder=dest/community;folder.mkdir();config=json.loads((src/'config.json').read_text());(folder/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2));live=sqlite3.connect('file:'+str(src/'progreso.sqlite')+'?mode=ro',uri=True);db=sqlite3.connect(folder/'progreso-copia.sqlite');live.backup(db);live.close();assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
 stats=dict(db.execute('select status,count(*) from web_tasks group by status'));outdir=folder/'csv';outdir.mkdir();result=[]; missing_file=(folder/'fechas-revision.csv').open('x',encoding='utf8',newline='');mw=csv.writer(missing_file);mw.writerow(['estacion','fecha','evidencia','inicio_bloque','fin_bloque','sha256_bloque','periodo_catalogo'])
 for st in config['stations']:
  code=st['code'];values={};miss=0;soils=0;extras=set();blocks=0; issues=[]; conflicting=[]
  try:
   for start,end,digest,raw,missraw in db.execute("select b.start,b.end,b.sha256,b.data,b.missing from blocks b join web_tasks t on t.station=b.station and t.start=b.start and t.end=b.end where b.station=? and t.status='DONE' order by b.start",(code,)):
    blocks+=1
    if sha(raw.encode())!=digest:raise ValueError('hash de bloque incorrecto')
    data=json.loads(raw); bydate={};extras.update(data['headers'][20:])
    for r in data['rows']:
     row=normalize(code,data['headers'],r);day=row[0];bydate[day]=row
     if not start<=day<=end:raise ValueError('fecha fuera de bloque')
     if row[18] or row[19]:soils+=1
     row[18]=row[19]=''
     if not any(row[1:-1]):continue
     if day in values and values[day]!=row:raise ValueError('bloques contradictorios')
     values[day]=row
    for day in json.loads(missraw):
     r=bydate.get(day);e='FECHA_SIN_FILA' if r is None else 'FILA_SIN_VALORES'; inside=not ((st['installed'] and day<st['installed']) or (st['closed'] and day>st['closed']));mw.writerow([code,day,e,start,end,digest,'DENTRO' if inside else 'FUERA']);miss+=1
   targets,targethash=read_target(code);new=same=conflict=0
   for day,row in values.items():
    old=targets.get(day)
    if old is None:new+=1
    elif all(eq(row[i],old[k]) if k not in ('Fecha','Estacion') else row[i]==old[k] for i,k in enumerate(canon.COLUMNS)):same+=1
    else:conflict+=1;conflicting.append(day)
   f=outdir/(code+'_datos_completos.csv')
   if values:
    with f.open('x',encoding='utf8',newline='') as h:w=csv.writer(h);w.writerow(canon.COLUMNS);w.writerows(values[k] for k in sorted(values))
   result.append({'station':code,'blocks':blocks,'rows':len(values),'new':new,'same':same,'conflicts':conflict,'conflict_dates':conflicting,'missing':miss,'soil_values_excluded_rows':soils,'extra_headers':sorted(extras),'source_csv_sha256':sha(f.read_bytes()) if values else None,'target_sha256':targethash,'state':'REVISAR' if conflict or soils or extras else 'CANDIDATO'})
  except Exception as e:result.append({'station':code,'state':'ERROR','error':str(e),'blocks':blocks})
 missing_file.close();db.close();summary['communities'][community]={'name':config['name'],'task_status_at_snapshot':stats,'snapshot_sha256':sha((folder/'progreso-copia.sqlite').read_bytes()),'missing_sha256':sha((folder/'fechas-revision.csv').read_bytes()),'stations':result}
 (folder/'informe.json').write_text(json.dumps(summary['communities'][community],ensure_ascii=False,indent=2))
 print('PREPARADO',community,'ESTACIONES',len(result),'FILAS',sum(x.get('rows',0) for x in result),'CONFLICTOS',sum(x.get('conflicts',0) for x in result),'ERRORES',sum(x['state']=='ERROR' for x in result),flush=True)
(dest/'manifiesto.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print('LOTE',dest,flush=True)
