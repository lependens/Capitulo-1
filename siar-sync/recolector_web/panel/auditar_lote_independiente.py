import sqlite3,json,csv,datetime,collections,sys,hashlib
from decimal import Decimal
from pathlib import Path
p=Path(sys.argv[1]);db=sqlite3.connect('file:'+str(p/'progreso-copia.sqlite')+'?mode=ro',uri=True);db.execute('BEGIN');tot=collections.Counter(); examples=[]
for f in sorted((p/'csv').glob('*_datos_completos.csv')):
 station=f.name.replace('_datos_completos.csv',''); actual={}
 with f.open(encoding='utf8',newline='') as h:
  reader=csv.reader(h);header=next(reader);assert len(header)==23 and header[-1]=='Estacion'
  for row in reader:
   assert len(row)==23 and row[-1]==station and row[0] not in actual;actual[row[0]]=row
 source={}
 for a,b,digest,data in db.execute("select b.start,b.end,b.sha256,b.data from blocks b join web_tasks t on t.station=b.station and t.start=b.start and t.end=b.end where b.station=? and t.status='DONE'",(station,)):
  assert hashlib.sha256(data.encode()).hexdigest()==digest
  block=json.loads(data); assert len(block['headers'])>=20
  for r in block['rows']:
   date=datetime.datetime.strptime(r[0],'%d/%m/%Y').date().isoformat();v=[]
   for i,x in enumerate(r[1:20],1):
    x=x.strip()
    if x in ('','-','--','---'):y=''
    elif i in (3,5,8,10,14):
     parts=x.split(':');assert len(parts)==2 and 0<=int(parts[0])<=24 and 0<=int(parts[1])<60 and (int(parts[0])<24 or int(parts[1])==0);y=str(int(parts[0])*100+int(parts[1]))
    else:y=str(Decimal(x.replace(',','.')))
    v.append(y)
   row=[date]+v[:17]+['','']+[v[18],v[17],station]
   if any(row[1:-1]):
    if date in source and source[date]!=row:raise ValueError((station,date))
    source[date]=row
 for day in set(source)|set(actual):
  tot['dates']+=1
  if source.get(day)!=actual.get(day):tot['mismatch']+=1;examples.append((station,day))
 tot['stations']+=1;tot['rows']+=len(actual)
print('AUDITORIA_INDEPENDIENTE',dict(tot),'MUESTRAS_ERROR',examples[:5],flush=True);assert tot['mismatch']==0
