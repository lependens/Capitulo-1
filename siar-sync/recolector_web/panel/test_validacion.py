import tempfile,sqlite3,csv,json,hashlib
from pathlib import Path
import validar as v
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);v.ROOT=root/'source';v.V3=root/'v3';d=v.ROOT/'12';d.mkdir(parents=True);v.V3.mkdir()
 real=sqlite3.connect('file:/home/josep/siar-web-comunidades/12/progreso.sqlite?mode=ro',uri=True);start,end,data=real.execute("select start,end,data from blocks where station='C01' limit 1").fetchone();real.close();obj=json.loads(data);rr=next(r for r in obj['rows'] if any(v.normalize('C01',obj['headers'],r)[1:-1]));obj['rows']=[rr];data=json.dumps(obj,ensure_ascii=False,separators=(',',':'));row=v.normalize('C01',obj['headers'],rr)
 (d/'config.json').write_text(json.dumps({'community':'12','stations':[{'code':'C01','name':'fixture'}]}));db=sqlite3.connect(d/'progreso.sqlite');db.execute('create table blocks(station,start,end,sha256,data,missing)');db.execute('insert into blocks values(?,?,?,?,?,?)',('C01',start,end,hashlib.sha256(data.encode()).hexdigest(),data,'[]'));db.commit();db.close()
 def write(path,values):
  with path.open('w',newline='') as f:w=csv.writer(f);w.writerow(v.COL);w.writerow(values)
 src=d/'C01_datos_web_v3.csv';target=v.V3/'C01_datos_completos.csv';write(src,row);r=v.validate('12')['stations'][0];assert r['status']=='PREPARADO' and r['new']==1,r
 write(target,row);r=v.validate('12')['stations'][0];assert r['status']=='SIN_NOVEDADES' and r['same']==1,r
 changed=row.copy();changed[1]='12345';write(target,changed);r=v.validate('12')['stations'][0];assert r['status']=='REVISAR' and r['conflicts']==1,r
 changed=row.copy();changed[1]='12345';write(src,changed);r=v.validate('12')['stations'][0];assert r['status']=='REVISAR' and 'no coincide' in r['issues'][0],r
 db=sqlite3.connect(d/'progreso.sqlite');db.execute("update blocks set sha256='incorrecto'");db.commit();db.close();r=v.validate('12')['stations'][0];assert r['status']=='REVISAR' and 'Hash' in r['issues'][0],r
 print('PASS: nuevo, igual, conflicto, CSV alterado y hash incorrecto')
