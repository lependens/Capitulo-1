import json,sqlite3,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import server
class DashboardTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
  self.station={'code':'GR01','name':'Granada','installed':'2000-01-01','closed':None}
  self.old_data=server.DATA;self.old_old=server.OLD;server.DATA=self.base;server.OLD=self.base/'old';self.addCleanup(self.restore)
 def restore(self):server.DATA=self.old_data;server.OLD=self.old_old
 def fake_get(self,path):
  if path=='/api/communities':return {'communities':[{'code':'01','name':'Andalucía'},{'code':'04','name':'Baleares'},{'code':'11','name':'Extremadura'},{'code':'10','name':'Valencia'}]}
  if path.startswith('/api/stations?code='):return {'stations':[self.station]}
  raise AssertionError(path)
 def test_protections_and_start(self):
  with patch.object(server,'get',side_effect=self.fake_get),patch.object(server,'current',return_value=None),patch.object(server.subprocess,'Popen',return_value=Mock(pid=4321)):
   m={x['code']:x['protected'] for x in server.communities()};self.assertEqual(m,{'01':False,'04':True,'11':True,'10':False})
   with self.assertRaises(ValueError):server.start('04')
   with self.assertRaises(ValueError):server.start('11')
   # Desde el 28-12-2026, fuera de estaciones_permitidas.json solo se reanudan colas que ya existen.
   with self.assertRaises(ValueError):server.start('01')
   (self.base/'01/config.json').write_text(json.dumps({'community':'01'}));self.assertEqual(server.start('01')['pid'],4321)
 def test_status_counts_skipped_and_plan(self):
  p=self.base/'01';p.mkdir();(p/'plan_v3.json').write_text(json.dumps({'totals':{'observed_v3':5,'period_days':10}}));d=sqlite3.connect(p/'progreso.sqlite');d.execute('create table web_tasks(station text,start text,end text,status text,error text)');d.execute("insert into web_tasks values ('GR01','2020-01-01','2020-01-02','SKIPPED_V3',NULL)");d.commit();d.close()
  with patch.object(server,'get',side_effect=self.fake_get),patch.object(server,'current',return_value=None):s=server.status('01')
  self.assertFalse(s['protected']);self.assertEqual(s['progress_days']['SKIPPED_V3'],2);self.assertEqual(s['v3_cross']['observed_v3'],5)
if __name__=='__main__':unittest.main()
