import sys,sqlite3,json,time,os,fcntl
import huecos_v3
from pathlib import Path
from datetime import date,datetime,timedelta,timezone
from urllib.parse import urlparse
sys.path.insert(0,os.environ.get('SIAR_MOTOR','/home/josep/siar-web-opt-ba206-20261201'))
os.environ['PLAYWRIGHT_BROWSERS_PATH']='/home/josep/siar-auditoria-web-browsers'
from playwright.sync_api import sync_playwright
import extremadura_anual as annual
import extremadura_noche as canon
canon_original=canon.normalize
SUELO=(('Tª S. 10 cm','Temp suelo 10 cm'),('Tª S. 30 cm','Temp suelo 30 cm'))
def normalize(station,headers,row):
 if len(headers)<20 or len(headers)!=len(row): raise ValueError('columnas incoherentes')
 values=canon_original(station,headers[:20],row[:20]); seen=set()
 for heading,value in zip(headers[20:],row[20:]):
  index=18 if heading.startswith(SUELO[0]) else 19 if heading.startswith(SUELO[1]) else None
  if index is not None:
   if index in seen: raise ValueError('columna de suelo duplicada')
   values[index]=canon.number(value);seen.add(index)
 return values
annual.normalize=normalize
canon.normalize=normalize

PAUSA=60        # segundos entre consultas, tanto si aciertan como si fallan
MAX_FALLOS=5    # fallos seguidos, de cualquier tipo, que detienen el recolector
PARADA='parada_fallos.json'

class Vigia:
 """Envuelve el navegador y anota si SIAR responde que no se nos permite seguir."""
 def __init__(self,browser): self.browser=browser; self.bloqueo=None
 def new_page(self):
  page=self.browser.new_page(); page.on('response',self.mirar); return page
 def mirar(self,r):
  u=urlparse(r.url)
  if r.status in (401,403,429) and (u.hostname or '').endswith('mapa.gob.es') and r.request.resource_type in ('document','xhr','fetch'):
   self.bloqueo='HTTP '+str(r.status)+' en '+u.path

def siguiente(db,aplazados):
 """La primera pendiente que no acaba de fallar; si solo quedan esas, se vuelve a la primera."""
 filas=db.execute("SELECT station,start,end,attempts FROM web_tasks WHERE status='PENDING' ORDER BY priority,end DESC,station LIMIT ?",(len(aplazados)+1,)).fetchall()
 return next((f for f in filas if f[:3] not in aplazados),filas[0] if filas else None)

def anotar_fallos(db,aplazados):
 """Solo se llama tras un acierto: SIAR responde, luego los fallos son de esas consultas."""
 for key,message in aplazados.items():
  fila=db.execute("SELECT attempts FROM web_tasks WHERE station=? AND start=? AND end=? AND status='PENDING'",key).fetchone()
  if not fila: continue
  a,b=date.fromisoformat(key[1]),date.fromisoformat(key[2]); attempts=fila[0]+1; largo=(b-a).days+1>31
  estado='PENDING' if attempts<2 else 'SPLIT' if largo else 'FAILED'
  with db:
   db.execute('UPDATE web_tasks SET status=?,attempts=?,error=? WHERE station=? AND start=? AND end=?',(estado,attempts,message,*key))
   if estado=='SPLIT':
    for x,y in annual.ranges_backward(b,a,31): db.execute("INSERT OR IGNORE INTO web_tasks(station,start,end,priority,status) VALUES (?,?,?,?,?)",(key[0],x.isoformat(),y.isoformat(),2,'PENDING'))
  print('ANOTADO',*key,estado,flush=True)
 aplazados.clear()

def pausar(root):
 for _ in range(PAUSA):
  if (root/'stop.request').exists(): break
  time.sleep(1)

def parar(root,estado,motivo,fallos):
 temp=root/'parada.tmp'
 temp.write_text(json.dumps({'estado':estado,'motivo':motivo,'hora_utc':datetime.now(timezone.utc).isoformat(),'ultimos_fallos':fallos},ensure_ascii=False,indent=2))
 os.replace(temp,root/PARADA); print(estado,motivo,flush=True)
 return estado,motivo

def run(root):
 """Devuelve (estado, motivo). Si para por fallos o bloqueo, la cola queda como estaba."""
 root=Path(root); annual.ROOT=root
 if (root/PARADA).exists(): raise RuntimeError('Hay una parada sin revisar: '+PARADA)
 cfg=json.loads((root/'config.json').read_text()); db=sqlite3.connect(root/'progreso.sqlite'); db.execute('pragma journal_mode=WAL')
 db.execute('CREATE TABLE IF NOT EXISTS blocks (station TEXT,start TEXT,end TEXT,captured TEXT,sha256 TEXT,data TEXT,missing TEXT,PRIMARY KEY(station,start,end))')
 db.execute('CREATE TABLE IF NOT EXISTS failures (station TEXT,start TEXT,end TEXT,attempted TEXT,error TEXT,PRIMARY KEY(station,start,end))')
 db.execute('CREATE TABLE IF NOT EXISTS web_tasks (station TEXT,start TEXT,end TEXT,priority INTEGER,status TEXT,attempts INTEGER DEFAULT 0,error TEXT,PRIMARY KEY(station,start,end))')
 if cfg['community']=='01':
  huecos_v3.plan(cfg,db,root)
 else:
  with db:
   for s in cfg['stations']:
    begin=max(date.fromisoformat(cfg['start']),date.fromisoformat(s['installed']))
    end=min(date.fromisoformat(cfg['end']),date.fromisoformat(s['closed']) if s['closed'] else date.fromisoformat(cfg['end']))
    for a,b in annual.ranges_backward(end,begin,366): db.execute('INSERT OR IGNORE INTO web_tasks(station,start,end,priority,status) VALUES(?,?,?,?,?)',(s['code'],a.isoformat(),b.isoformat(),0,'PENDING'))
 print('START',cfg['community'],flush=True)
 seguidos=0; aplazados={}; fallos=[]; final=None
 with sync_playwright() as pw:
  browser=pw.chromium.launch(headless=True); vigia=Vigia(browser)
  try:
   while not (root/'stop.request').exists():
    row=siguiente(db,aplazados)
    if not row: break
    station,start,end,attempts=row; key=(station,start,end)
    if cfg['community']=='01' and huecos_v3.recheck(db,root,station,start,end):continue
    reloj=time.monotonic()
    try:
     annual.run_task(db,vigia,station,start,end)
     seguidos=0; fallos=[]; aplazados.pop(key,None); anotar_fallos(db,aplazados)
    except Exception as exc:
     if type(exc).__name__=='TargetClosedError': raise
     seguidos+=1; message=type(exc).__name__+': '+str(exc)[:400]; aplazados[key]=message
     fallos.append({'estacion':station,'desde':start,'hasta':end,'error':message})
     print('ERROR',seguidos,'de',MAX_FALLOS,station,start,end,message,flush=True)
    print('CONSULTA',station,start,end,'segundos',round(time.monotonic()-reloj,1),flush=True)
    if vigia.bloqueo: final=parar(root,'PARADO_BLOQUEO',vigia.bloqueo,fallos); break
    if seguidos>=MAX_FALLOS: final=parar(root,'PARADO_FALLOS',str(seguidos)+' fallos seguidos',fallos); break
    pausar(root)
  finally: browser.close()
 if final is None: final=('STOPPED' if (root/'stop.request').exists() else 'FINISHED','')
 print(final[0],datetime.now(timezone.utc).isoformat(),flush=True)
 db.close(); return final
if __name__=='__main__':
 root=Path(sys.argv[1])
 def state(status,error=''):
  temp=root/'estado.tmp';temp.write_text(json.dumps({'status':status,'error':error},ensure_ascii=False));os.replace(temp,root/'estado.json')
 cerrojo=open(root.parent/'.recolector.lock','w')
 try: fcntl.flock(cerrojo,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError: sys.exit('Ya hay otro recolector en marcha')
 state('RUNNING')
 try:
  state(*run(root))
 except Exception as exc:
  state('ERROR',type(exc).__name__+': '+str(exc)[:400]);raise
