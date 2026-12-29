"""Pruebas del recolector web sin red: parada por fallos, bloqueo, pausa y lista de estaciones."""
import importlib,json,os,sqlite3,sys,tempfile,types,unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

AQUI=Path(__file__).resolve().parent.parent
os.environ['SIAR_MOTOR']=str(AQUI/'motor')
os.environ['SIAR_PANEL_DATOS']=tempfile.mkdtemp()
sys.path.insert(0,str(AQUI/'panel'))

class Navegador:
 def close(self):pass
 def new_page(self):raise AssertionError('estas pruebas no abren páginas')
@contextmanager
def falso_playwright():
 yield types.SimpleNamespace(chromium=types.SimpleNamespace(launch=lambda headless:Navegador()))
modulo=types.ModuleType('playwright.sync_api');modulo.sync_playwright=falso_playwright
sys.modules['playwright']=types.ModuleType('playwright');sys.modules['playwright.sync_api']=modulo
import worker,server

class Base(unittest.TestCase):
 def preparar(self,estaciones,desde='2024-01-01',hasta='2025-12-31'):
  tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);root=Path(tmp.name)
  (root/'config.json').write_text(json.dumps({'community':'02','start':desde,'end':hasta,'stations':[{'code':c,'installed':'2000-01-01','closed':None} for c in estaciones]}))
  return root
 def correr(self,root,tarea,antes=None):
  self.consultas=[];self.pausas=0
  def run_task(db,browser,station,start,end):
   self.consultas.append((station,start,end));tarea(db,browser,station,start,end)
   with db:db.execute("UPDATE web_tasks SET status='DONE' WHERE station=? AND start=? AND end=?",(station,start,end))
  def dormir(_):self.pausas+=1
  with mock.patch.object(worker.annual,'run_task',run_task),mock.patch.object(worker.time,'sleep',dormir):return worker.run(root)
 def estados(self,root):
  db=sqlite3.connect(root/'progreso.sqlite')
  try:return db.execute('SELECT station,start,end,status,attempts,error FROM web_tasks ORDER BY 1,2,3').fetchall()
  finally:db.close()

class Parada(Base):
 def test_siar_caido_para_al_quinto_y_no_toca_la_cola(self):
  root=self.preparar(['Z01','Z02','Z03'])
  def cae(*_):raise TimeoutError('sin respuesta')
  estado,_=self.correr(root,cae)
  self.assertEqual(estado,'PARADO_FALLOS');self.assertEqual(len(self.consultas),5)
  self.assertEqual({(x[3],x[4],x[5]) for x in self.estados(root)},{('PENDING',0,None)})
  self.assertEqual(len(json.loads((root/worker.PARADA).read_text())['ultimos_fallos']),5)
 def test_fallos_de_distinto_tipo_cuentan_igual(self):
  root=self.preparar(['Z01','Z02']);errores=iter([TimeoutError('a'),ValueError('b'),RuntimeError('c'),OSError('d'),KeyError('e')])
  def falla(*_):raise next(errores)
  self.assertEqual(self.correr(root,falla)[0],'PARADO_FALLOS')
 def test_un_solo_bloque_que_falla_tambien_para(self):
  root=self.preparar(['Z01'],'2025-12-01','2025-12-31')
  def cae(*_):raise TimeoutError('x')
  self.assertEqual(self.correr(root,cae)[0],'PARADO_FALLOS');self.assertEqual(len(self.consultas),5)
  self.assertEqual(self.estados(root)[0][3:5],('PENDING',0))
 def test_cuatro_fallos_y_un_acierto_no_paran(self):
  root=self.preparar(['Z01','Z02','Z03']);n=[0]
  def intermitente(*_):
   n[0]+=1
   if n[0]<=4:raise TimeoutError('x')
  self.assertEqual(self.correr(root,intermitente)[0],'FINISHED');self.assertFalse((root/worker.PARADA).exists())
 def test_no_se_reanuda_sin_revisar(self):
  root=self.preparar(['Z01']);(root/worker.PARADA).write_text('{}')
  with self.assertRaises(RuntimeError):self.correr(root,lambda *_:None)
  self.assertEqual(self.consultas,[])

class FallosPropios(Base):
 def test_un_ano_malo_se_reintenta_y_luego_se_parte(self):
  root=self.preparar(['Z01','Z02','Z03','Z04'])
  def malo(db,b,s,a,e):
   if s=='Z01' and e=='2025-12-31':raise ValueError('hora web no reconocida')
  self.assertEqual(self.correr(root,malo)[0],'FINISHED')
  z=[x for x in self.estados(root) if x[0]=='Z01'];self.assertEqual([x[3] for x in z if x[2]=='2025-12-31' and x[1]<'2025-12'],['SPLIT'])
  self.assertEqual(sum(c[0]=='Z01' and c[2]=='2025-12-31' and c[1]<'2025-12' for c in self.consultas),2)
 def test_un_mes_malo_acaba_en_failed_solo_si_siar_responde(self):
  root=self.preparar(['Z01','Z02','Z03','Z04'],'2025-12-01','2025-12-31')
  def malo(db,b,s,a,e):
   if s=='Z01':raise ValueError('x')
  self.assertEqual(self.correr(root,malo)[0],'FINISHED')
  self.assertEqual({x[0]:x[3] for x in self.estados(root)},{'Z01':'FAILED','Z02':'DONE','Z03':'DONE','Z04':'DONE'})

class BloqueoYRitmo(Base):
 def respuesta(self,status,url='https://servicio.mapa.gob.es/siarweb/consultaDatos',tipo='document'):
  return types.SimpleNamespace(status=status,url=url,request=types.SimpleNamespace(resource_type=tipo))
 def test_403_o_429_para_a_la_primera(self):
  for codigo in (401,403,429):
   root=self.preparar(['Z01','Z02'])
   def bloquea(db,vigia,*_):vigia.mirar(self.respuesta(codigo));raise TimeoutError('x')
   self.assertEqual(self.correr(root,bloquea)[0],'PARADO_BLOQUEO');self.assertEqual(len(self.consultas),1)
   self.assertEqual({x[3] for x in self.estados(root)},{'PENDING'})
 def test_otras_respuestas_no_son_bloqueo(self):
  v=worker.Vigia(None)
  for r in (self.respuesta(200),self.respuesta(403,'https://otro.example/x'),self.respuesta(403,tipo='image')):v.mirar(r)
  self.assertIsNone(v.bloqueo)
 def test_pausa_de_60_s_tras_cada_consulta(self):
  root=self.preparar(['Z01','Z02'],'2025-12-01','2025-12-31');self.correr(root,lambda *_:None)
  self.assertEqual(worker.PAUSA,60);self.assertEqual(self.pausas,60*len(self.consultas));self.assertEqual(len(self.consultas),2)
 def test_de_lo_mas_reciente_a_lo_mas_antiguo(self):
  root=self.preparar(['Z02','Z01'],'2023-01-01');self.correr(root,lambda *_:None)
  fines=[c[2] for c in self.consultas];self.assertEqual(fines,sorted(fines,reverse=True));self.assertEqual(self.consultas[0][0],'Z01')

class Motor(unittest.TestCase):
 """Tabla falsa que tarda en responder, como la de SiAR desde el 28-12-2026."""
 def tabla(self,total,retraso=3):
  self.peticiones=1;yo=self;estado={'desde':1,'largo':50};visible={'info':'','filas':[['Cargando']]};espera=[retraso]
  def pintar():
   d=estado['desde'];h=min(total,d+estado['largo']-1);visible.update(info='Mostrando %d a %d de %d registros'%(d if total else 0,h,total),filas=[[str(i)] for i in range(d,h+1)] or [['Ningún dato']])
  class Loc:
   def __init__(self,sel):self.sel=sel
   first=property(lambda self:self)
   def count(self):return len(visible['filas']) if 'tr' in self.sel else 1
   def text_content(self,timeout=0):return visible['info']
   def evaluate_all(self,_):return [list(f) for f in visible['filas']]
   def all(self):return []
   def wait_for(self,**k):pass
   def select_option(self,v):estado['largo']=int(v);espera[0]=retraso;yo.peticiones+=1
   def click(self):estado['desde']+=estado['largo'];espera[0]=retraso;yo.peticiones+=1
  class Reloj:
   t=0.0
   def monotonic(self):return Reloj.t
  def pasa(ms):
   Reloj.t+=ms/1000;espera[0]-=1
   if espera[0]==0:pintar()
  panel=types.SimpleNamespace(locator=Loc,page=types.SimpleNamespace(wait_for_timeout=pasa),wait_for=lambda **k:None)
  suelto=mock.MagicMock();pagina=mock.MagicMock();pagina.get_by_role.side_effect=lambda rol,**k:panel if rol=='tabpanel' else suelto
  import siar_web_descarga as motor
  with mock.patch.object(motor,'time',Reloj()),mock.patch.object(motor,'validate'):
   return [int(r[0]) for r in motor.retrieve(pagina,'Z01',worker.date(2024,1,1),worker.date(2024,12,31))[1]]
 def test_ano_normal(self):self.assertEqual(self.tabla(365),list(range(1,366)));self.assertEqual(self.peticiones,2)
 def test_bisiesto(self):self.assertEqual(self.tabla(366),list(range(1,367)));self.assertEqual(self.peticiones,3)
 def test_pocas_filas(self):self.assertEqual(self.tabla(31),list(range(1,32)));self.assertEqual(self.peticiones,1)
 def test_sin_registros_no_inventa_filas(self):
  with self.assertRaisesRegex(ValueError,'no devuelve registros'):self.tabla(0)
 def test_leer_tramo(self):
  import siar_web_descarga as motor
  self.assertEqual(motor.leer_tramo('Mostrando 1 a 365 de 1.200 registros'),(1,365,1200));self.assertIsNone(motor.leer_tramo(None))

class Cabeceras(unittest.TestCase):
 NUEVA=list(worker.canon.CABECERAS_2026_12)+['Temp suelo 10 cm (ºC)','Temp suelo 30 cm (ºC)']
 VIEJA=['Fecha','Temp Media (ºC)','Temp Max (ºC)','Hora Tª Max','Temp Mín (ºC)','Hora Tª Min','Hum Media (%)','Hum Max (%)','Hora Hum Max','Hum Min (%)','Hora Hum Mín','Vel Viento (m/s)','Dir Viento (º)','Vel V. Max (m/s)','Hora Vel Max V.','Dir V. Vel Max (º)','Rad (MJ/m2)','Precip (mm)','P. Efect (mm)','ET0 (mm)','Tª S. 10 cm (ºC)','Tª S. 30 cm (ºC)']
 # Fila real de MU01, 01/01/2024
 FILA=['01/01/2024','12,55','18,48','12:10','8,28','01:20','69,86','88,90','20:30','46,86','11:40','0,56','297,80','2,38','12:32','121,40','8,54','0,00','0,00','0,93','13,73','14,81']
 def test_web_nueva_y_antigua_dan_la_misma_fila(self):
  import siar_web_descarga as motor
  d=worker.date(2024,1,1)
  for h in (self.NUEVA,self.VIEJA):motor.validate(h,[self.FILA],d,d)
  a,b=(worker.normalize('MU01',h,self.FILA) for h in (self.NUEVA,self.VIEJA));self.assertEqual(a,b)
  fila=dict(zip(worker.canon.COLUMNS,a));self.assertEqual((fila['EtPMon'],fila['PePMon'],fila['Radiacion'],fila['TempSuelo1'],fila['TempSuelo2']),('0.93','0.00','8.54','13.73','14.81'))
 def test_orden_cambiado_se_rechaza(self):
  h=self.NUEVA[:];h[18],h[19]=h[19],h[18]
  with self.assertRaises(ValueError):worker.normalize('MU01',h,self.FILA)
 def test_hora_en_blanco_no_se_rellena(self):
  f=self.FILA[:];f[3]='';self.assertEqual(worker.normalize('MU01',self.NUEVA,f)[3],'')

class Panel(unittest.TestCase):
 def setUp(self):
  self.lista=json.loads(server.LISTA.read_text(encoding='utf-8'))['comunidades']
  self.catalogo=[{'code':c,'installed':'2003-01-01','closed':None,'name':c} for c in self.lista['02']+['Z99']]
  self.arranques=[]
  def popen(*a,**k):self.arranques.append(a);return types.SimpleNamespace(pid=1)
  for p in (mock.patch.object(server,'get',lambda ruta:{'communities':[{'code':'02','name':'Aragón'},{'code':'05','name':'Canarias'}]} if 'communities' in ruta else {'stations':self.catalogo}),mock.patch.object(server.subprocess,'Popen',popen),mock.patch.object(server,'current',lambda:None)):
   p.start();self.addCleanup(p.stop)
  import shutil
  for c in ('02','05'):shutil.rmtree(server.DATA/c,ignore_errors=True)
 def test_lista(self):self.assertEqual({k:len(v) for k,v in self.lista.items()},{'02':48,'15':27,'07':56})
 def test_config_desde_2004_y_solo_la_lista(self):
  server.start('02');cfg=json.loads((server.DATA/'02'/'config.json').read_text())
  self.assertEqual(cfg['start'],'2004-01-01');self.assertEqual({s['code'] for s in cfg['stations']},set(self.lista['02']))
 def test_comunidad_fuera_de_lista(self):
  with self.assertRaises(ValueError):server.start('05')
  self.assertEqual(self.arranques,[])
 def test_no_reanuda_con_parada_sin_revisar(self):
  (server.DATA/'02').mkdir(parents=True);(server.DATA/'02'/'parada_fallos.json').write_text('{}')
  with self.assertRaises(ValueError):server.start('02')
  self.assertEqual(self.arranques,[])

if __name__=='__main__':unittest.main()
