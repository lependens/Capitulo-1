import csv,hashlib,json,zipfile,xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
SOURCE=Path('/home/josep/siar-sync-v3/legacy/data/siar-derived/metadata/estaciones_listado.xlsx')
CATALOG=Path(__file__).parent/'extremadura_estaciones.json'
DATA=Path('/home/josep/siar-web-extremadura-anual-20261130')
def load_limits():
 ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
 root=ET.fromstring(zipfile.ZipFile(SOURCE).read('xl/worksheets/sheet1.xml')); entries={}
 for row in root.findall('.//m:row',ns)[1:]:
  vals={}
  for cell in row.findall('m:c',ns):
   key=''.join(c for c in cell.get('r','') if c.isalpha());t=cell.find('m:is/m:t',ns);v=cell.find('m:v',ns);vals[key]=t.text if t is not None else (v.text if v is not None else '')
  code=vals.get('B')
  if code in entries: raise ValueError('codigo duplicado en el inventario: '+code)
  entries[code]=vals
 stops={};unknown=[]; conflicts=[]
 for st in json.loads(CATALOG.read_text(encoding='utf8'))['stations']:
  if st['active']: continue
  code=st['code']; r=entries.get(code,{}); raw=(r.get('K') or '')[:10]
  if not raw: unknown.append(code);continue
  stop=date.fromisoformat(raw).isoformat();file=DATA/(code+'_datos_web_v3.csv')
  if file.exists():
   with file.open(encoding='utf-8-sig',newline='') as h:
    if any(row['Fecha']>stop for row in csv.DictReader(h)):
     conflicts.append(code);continue
  stops[code]=stop
 return stops,unknown,conflicts

def apply(db,stops):
 skipped=clipped=0
 for code,stop in stops.items():
  tasks=db.execute("select start,end,priority from web_tasks where station=? and status='PENDING' and end>?",(code,stop)).fetchall()
  for start,end,priority in tasks:
   if start>stop:
    db.execute("update web_tasks set status='OUTSIDE_BAJA',error=? where station=? and start=? and end=? and status='PENDING'",('Baja catalogo '+stop,code,start,end));skipped+=1
   else:
    db.execute("update web_tasks set status='CLIPPED_BAJA',error=? where station=? and start=? and end=? and status='PENDING'",('Baja catalogo '+stop,code,start,end));
    db.execute("insert or ignore into web_tasks(station,start,end,priority,status) values (?,?,?,?,?)",(code,start,stop,priority,'PENDING'));clipped+=1
 return skipped,clipped
