from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from datetime import date,timedelta
from urllib.request import build_opener,ProxyHandler
from urllib.parse import urlparse,parse_qs
import json,sqlite3,subprocess,threading,os,sys,time,csv
BASE=Path('/home/josep/siar-web-dashboard-v2'); DATA=Path(os.environ.get('SIAR_PANEL_DATOS','/home/josep/siar-web-comunidades')); OLD=Path('/home/josep/siar-web-extremadura-anual-20261130'); V3='http://192.168.1.43:8003'; LOCK=threading.Lock(); DATA.mkdir(exist_ok=True)
DESDE='2004-01-01'; LISTA=Path(__file__).with_name('estaciones_permitidas.json')

def get(path):
 with build_opener(ProxyHandler({})).open(V3+path,timeout=60) as f:return json.load(f)
def root(code): return OLD if code=='11' else DATA/code
def current():
 p=DATA/'worker.json'
 if not p.exists():return None
 try:
  info=json.loads(p.read_text()); pid=int(info['pid']); cmd=Path('/proc')/str(pid)/'cmdline'; parts=cmd.read_bytes().split(b'\0')
  if any(x.decode(errors='ignore')==str(BASE/'worker.py') for x in parts) and (Path('/proc')/str(pid)/'stat').read_text().split(') ')[1][0]!='Z': return info
 except (ValueError,OSError,KeyError,json.JSONDecodeError):pass
 return None
def communities():
 items=get('/api/communities')['communities']
 for x in items:x['protected']=x['code'] in ('04','11')
 return items
def status(code):
 stations=get('/api/stations?code='+code)['stations']; running=current(); d=root(code); dbpath=d/'progreso.sqlite'; counts={}; per={}; failures=[]; progress={}
 if dbpath.exists():
  con=sqlite3.connect('file:'+str(dbpath)+'?mode=ro',uri=True,timeout=10)
  try:
   counts=dict(con.execute('select status,count(*) from web_tasks group by status'));progress=dict(con.execute("select status,cast(sum(julianday(end)-julianday(start)+1) as integer) from web_tasks where status in ('DONE','PENDING','FAILED','SKIPPED_V3') group by status"));per={x[0]:x[1:] for x in con.execute("select station,sum(status='DONE'),sum(status='PENDING'),sum(status='FAILED') from web_tasks group by station")};failures=con.execute("select station,start,end,substr(error,1,160) from web_tasks where status='FAILED' order by end desc limit 10").fetchall()
  finally:con.close()
 state={}
 try: state=json.loads((d/'estado.json').read_text())
 except (OSError,ValueError): pass
 out=[]
 for st in stations:
  d0,p,f=per.get(st['code'],(0,0,0)); first=last=None; path=d/(st['code']+'_datos_web_v3.csv')
  try:
   if path.is_file() and not path.is_symlink():
    with path.open(encoding='utf-8-sig',newline='') as stream:
     for row in csv.DictReader(stream):
      day=row.get('Fecha','')
      try: date.fromisoformat(day)
      except ValueError: continue
      if not first or day<first:first=day
      if not last or day>last:last=day
  except OSError: pass
  out.append({'code':st['code'],'name':st['name'],'closed':st['closed'],'installed':st['installed'],'done':d0,'pending':p,'failed':f,'first_observation':first,'last_observation':last})
 plan={}
 if code=='01':
  try:plan=json.loads((d/'plan_v3.json').read_text()).get('totals',{})
  except (OSError,ValueError,TypeError):pass
 return {'running':bool(running and running['code']==code),'running_other':running['code'] if running and running['code']!=code else None,'stopping':bool((d/'stop.request').exists() and running and running['code']==code),'totals':counts,'progress_days':progress,'stations':out,'failures':failures,'configured':(d/'config.json').exists(),'last_state':state,'protected':code in ('04','11'),'v3_cross':plan}
def permitidas(code,stations):
 lista=json.loads(LISTA.read_text(encoding='utf-8'))['comunidades'].get(code)
 if not lista:raise ValueError('Comunidad fuera de la lista de estaciones permitidas')
 elegidas=[s for s in stations if s['code'] in set(lista)]; faltan=sorted(set(lista)-{s['code'] for s in elegidas})
 if faltan:raise ValueError('Estaciones de la lista que no están en el catálogo: '+', '.join(faltan))
 return elegidas
def start(code):
 with LOCK:
  choices={x['code']:x for x in communities()}
  if code not in choices:raise ValueError('Comunidad no reconocida')
  if code in ('04','11'):raise ValueError('Esta comunidad está protegida porque ya dispone de datos')
  active=current()
  if active:raise ValueError('Ya hay una recolección en marcha: '+active['code'])
  d=root(code);d.mkdir(mode=0o700,parents=True,exist_ok=True); config=d/'config.json'
  if (d/'parada_fallos.json').exists():raise ValueError('El recolector se paró solo. Hay que mirar parada_fallos.json y retirarlo antes de reanudar')
  if not config.exists():
   stations=permitidas(code,get('/api/stations?code='+code)['stations'])
   if not stations or any(not s['installed'] for s in stations):raise ValueError('Faltan fechas de instalación en el catálogo; no se ha iniciado')
   end=(date.today()-timedelta(days=2)).isoformat(); data={'community':code,'name':choices[code]['name'],'start':DESDE,'end':end,'stations':stations,'mapping_note':'Catálogo territorial V3; clasificaciones provisionales'}
   tmp=d/'config.tmp';tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));os.replace(tmp,config)
  (d/'stop.request').unlink(missing_ok=True)
  with (d/'recolector.log').open('ab',buffering=0) as log:
   proc=subprocess.Popen(['/home/josep/siar-auditoria-web-venv/bin/python','-u',str(BASE/'worker.py'),str(d)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,close_fds=True)
  tmp=DATA/'worker.tmp';tmp.write_text(json.dumps({'pid':proc.pid,'code':code}));os.replace(tmp,DATA/'worker.json')
  return {'message':'Recolección iniciada o reanudada','pid':proc.pid}
def stop(code):
 with LOCK:
  active=current()
  if not active or active['code']!=code:raise ValueError('La comunidad seleccionada no está en marcha')
  (root(code)/'stop.request').touch();return {'message':'Parada solicitada: se guardará el bloque en curso'}
class Handler(BaseHTTPRequestHandler):
 def respond(self,obj,status=200,typ='application/json; charset=utf-8'):
  data=obj if isinstance(obj,bytes) else json.dumps(obj,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type',typ);self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
 def do_GET(self):
  try:
   u=urlparse(self.path)
   if u.path=='/':return self.respond((BASE/'index.html').read_bytes(),typ='text/html; charset=utf-8')
   if u.path=='/api/communities':return self.respond({'communities':communities()})
   if u.path=='/api/validation':
    code=parse_qs(u.query).get('code',[''])[0]; choices={x['code'] for x in communities()}
    if code not in choices:raise ValueError('Comunidad no reconocida')
    f=root(code)/'validacion.json'
    return self.respond(json.loads(f.read_text()) if f.exists() else {'stations':[],'note':'Todavía no hay validación automática para esta comunidad'})
   if u.path=='/api/status':
    code=parse_qs(u.query).get('code',['11'])[0]; choices={x['code'] for x in communities()}
    if code not in choices:raise ValueError('Comunidad no reconocida')
    return self.respond(status(code))
   return self.respond({'error':'No encontrado'},404)
  except Exception as e:return self.respond({'error':str(e)},503)
 def do_POST(self):
  try:
   host=self.headers.get('Host',''); origin=self.headers.get('Origin',''); expected='http://'+host
   if origin!=expected or self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.respond({'error':'Origen no permitido'},403)
   n=int(self.headers.get('Content-Length','0'));
   if not 0<n<1024:raise ValueError('Solicitud inválida')
   body=json.loads(self.rfile.read(n)); code=body.get('code','')
   if self.path=='/api/start':return self.respond(start(code))
   if self.path=='/api/stop':return self.respond(stop(code))
   return self.respond({'error':'No encontrado'},404)
  except ValueError as e:return self.respond({'error':str(e)},400)
  except Exception as e:return self.respond({'error':str(e)},503)
def validation_loop():
 while True:
  for config in DATA.glob('[0-9][0-9]/config.json'):
   try: subprocess.run(['/home/josep/siar-auditoria-web-venv/bin/python',str(BASE/'validar.py'),config.parent.name],timeout=300,check=True,stdout=subprocess.DEVNULL)
   except Exception as exc: print('VALIDACION_ERROR',config.parent.name,str(exc),flush=True)
  time.sleep(60)
if __name__=='__main__':
 if not os.getenv('SIAR_NO_VALIDATION'): threading.Thread(target=validation_loop,daemon=True).start()
 ThreadingHTTPServer(('192.168.1.43',int(os.getenv('SIAR_DASHBOARD_PORT','8096'))),Handler).serve_forever()
