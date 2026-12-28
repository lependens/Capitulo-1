import csv,hashlib,json,os,sqlite3,sys
from pathlib import Path
from datetime import datetime,timezone,date
from decimal import Decimal,InvalidOperation
from worker import normalize,canon
ROOT=Path('/home/josep/siar-web-comunidades'); V3=Path('/home/josep/siar-sync-v3-data/csv')
COL=canon.COLUMNS
def numeric_equal(a,b):
 if a==b:return True
 if not a or not b:return False
 try:return Decimal(a)==Decimal(b)
 except InvalidOperation:return False
def load_csv(path,station):
 if path.is_symlink():raise ValueError('Archivo enlazado no permitido')
 raw=path.read_bytes();rows={};reader=csv.DictReader(raw.decode('utf-8-sig').splitlines())
 if tuple(reader.fieldnames or ())!=COL:raise ValueError('Cabeceras no canónicas')
 for r in reader:
  if None in r or any(v is None for v in r.values()) or r['Estacion']!=station:raise ValueError('Fila o estación incorrecta')
  day=date.fromisoformat(r['Fecha'])
  if day.isoformat()!=r['Fecha'] or r['Fecha'] in rows:raise ValueError('Fecha inválida o duplicada')
  rows[r['Fecha']]=r
 return raw,rows
def validate(code):
 root=ROOT/code; cfg=json.loads((root/'config.json').read_text());conn=sqlite3.connect('file:'+str(root/'progreso.sqlite')+'?mode=ro',uri=True,timeout=10);conn.execute('BEGIN'); result=[]
 for st in cfg['stations']:
  code=st['code'];f=root/(code+'_datos_web_v3.csv'); errors=[]; evidence={}; missing=set(); extras=set()
  blocks=conn.execute('SELECT start,end,sha256,data,missing FROM blocks WHERE station=? ORDER BY start',(code,)).fetchall()
  try:
   for start,end,digest,data,rawmiss in blocks:
    if hashlib.sha256(data.encode()).hexdigest()!=digest:raise ValueError('Hash de bloque incorrecto')
    block=json.loads(data);missing.update(json.loads(rawmiss));extras.update(h for h in block['headers'][20:] if not (h.startswith('Tª S. 10 cm') or h.startswith('Tª S. 30 cm')))
    for r in block['rows']:
     row=normalize(code,block['headers'],r);day=row[0]
     if not start<=day<=end:raise ValueError('Fecha fuera de bloque')
     if not any(row[1:-1]):continue
     if day in evidence and evidence[day]!=row:raise ValueError('Bloques con datos contradictorios')
     evidence[day]=row
   item={'code':code,'name':st['name'],'blocks':len(blocks),'missing':len(missing),'source_rows':0,'new':0,'same':0,'conflicts':0,'soil_rows':0,'status':'SIN_DATOS','issues':[]}
   if not f.exists():
    if blocks and evidence:raise ValueError('CSV todavía no disponible')
   else:
    raw,source=load_csv(f,code);item['source_sha256']=hashlib.sha256(raw).hexdigest();item['source_rows']=len(source)
    if len(source)!=len(evidence) or any(list(source.get(d,{}).values())!=v for d,v in evidence.items()):raise ValueError('CSV no coincide con los bloques; se volverá a validar')
    item['soil_rows']=sum(bool(r['TempSuelo1'] or r['TempSuelo2']) for r in source.values())
    target=V3/(code+'_datos_completos.csv');dest={}
    if target.exists() or target.is_symlink():
     traw,dest=load_csv(target,code);item['target_sha256']=hashlib.sha256(traw).hexdigest()
    for d,r in source.items():
     if d not in dest:item['new']+=1
     elif all(numeric_equal(r[k],dest[d][k]) if k not in ('Fecha','Estacion') else r[k]==dest[d][k] for k in COL):item['same']+=1
     else:item['conflicts']+=1
    if extras:item['issues'].append('Columnas adicionales conservadas en bloques y excluidas del CSV: '+', '.join(sorted(extras)))
    if item['conflicts']:item['issues'].append('Hay fechas con valores diferentes en V3')
    if item['soil_rows']:item['issues'].append('Valores de suelo: revisar equivalencia antes de incorporar')
    item['status']='REVISAR' if item['issues'] else ('PREPARADO' if item['new'] else 'SIN_NOVEDADES')
  except Exception as e:
   item={'code':code,'name':st['name'],'blocks':len(blocks),'status':'REVISAR','issues':[str(e)]}
  result.append(item)
 conn.rollback();conn.close();return {'created_utc':datetime.now(timezone.utc).isoformat(),'community':cfg['community'],'stations':result,'note':'Validación técnica automática; no verifica científicamente todos los valores. No se modifica SIAR Sync V3.'}
def main(code):
 if not code.isdigit() or len(code)!=2:raise ValueError('Código inválido')
 root=ROOT/code;report=validate(code);temp=root/'validacion.tmp';temp.write_text(json.dumps(report,ensure_ascii=False,indent=2));os.replace(temp,root/'validacion.json');print(code,len(report['stations']))
if __name__=='__main__':main(sys.argv[1])
