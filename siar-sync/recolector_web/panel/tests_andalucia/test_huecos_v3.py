import csv,sqlite3,tempfile,unittest
from datetime import date
from pathlib import Path
import huecos_v3 as h

class GapPlanningTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.csv=self.root/'csv';self.csv.mkdir();(self.csv/'.v3.lock').touch();self.ledger=self.root/'v3.sqlite';d=sqlite3.connect(self.ledger);d.execute('create table gap_ledger(station_code text,observation_date text,gap_status text)');d.execute('create table runtime_gaps(station_code text,observation_date text,gap_status text)');d.commit();d.close();self.web=sqlite3.connect(':memory:');self.web.execute('create table web_tasks(station text,start text,end text,priority integer,status text,attempts integer default 0,error text,primary key(station,start,end))');self.cfg={'community':'01','start':'2020-01-01','end':'2020-01-10','stations':[{'code':'GR01','installed':'2020-01-01','closed':None}]}
 def write_csv(self,rows):
  with (self.csv/'GR01_datos_completos.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=h.COLUMNS);w.writeheader()
   for day,value in rows:
    r={k:'' for k in h.COLUMNS};r.update(Fecha=day,Estacion='GR01',TempMedia=value);w.writerow(r)
 def set_gap(self,table,day,status):
  with sqlite3.connect(self.ledger) as d:d.execute('insert into '+table+' values(?,?,?)',('GR01',day,status))
 def tasks(self):return self.web.execute('select start,end,status from web_tasks order by start').fetchall()
 def test_missing_and_confirmed_and_runtime_precedence(self):
  self.write_csv([('2020-01-02','12'),('2020-01-04','')]);self.set_gap('gap_ledger','2020-01-03','CONFIRMED_NO_DATA');self.set_gap('gap_ledger','2020-01-06','CONFIRMED_NO_DATA');self.set_gap('runtime_gaps','2020-01-06','PENDING_RETRY');r=h.plan(self.cfg,self.web,self.root,self.csv,self.ledger);self.assertEqual(self.tasks(),[('2020-01-01','2020-01-01','PENDING'),('2020-01-04','2020-01-10','PENDING')]);self.assertEqual(r['totals']['observed_v3'],1);self.assertEqual(r['totals']['confirmed_no_data_v3'],1);self.assertEqual(r['totals']['new_days_to_query'],8)
 def test_no_duplicate_replanning_or_failed_retry(self):
  self.write_csv([('2020-01-02','12')]);h.plan(self.cfg,self.web,self.root,self.csv,self.ledger);self.web.execute("update web_tasks set status='FAILED' where start='2020-01-03'");self.web.commit();before=self.tasks();h.plan(self.cfg,self.web,self.root,self.csv,self.ledger);self.assertEqual(self.tasks(),before)
 def test_recheck_splits_and_skips_new_data(self):
  self.write_csv([]);h.plan(self.cfg,self.web,self.root,self.csv,self.ledger);self.write_csv([('2020-01-02','1'),('2020-01-05','2')]);self.assertTrue(h.recheck(self.web,self.root,'GR01','2020-01-01','2020-01-10',self.csv,self.ledger));self.assertEqual(self.tasks(),[('2020-01-01','2020-01-10','SPLIT_V3'),('2020-01-01','2020-01-01','PENDING'),('2020-01-03','2020-01-04','PENDING'),('2020-01-06','2020-01-10','PENDING')]);self.write_csv([('2020-01-01','1'),('2020-01-02','1'),('2020-01-05','2')]);self.assertTrue(h.recheck(self.web,self.root,'GR01','2020-01-01','2020-01-01',self.csv,self.ledger));self.assertIn(('2020-01-01','2020-01-01','SKIPPED_V3'),self.tasks())
 def test_closed_date_and_max_block_size(self):
  self.cfg['end']='2022-01-01';self.cfg['stations'][0]['closed']='2021-05-01';self.write_csv([]);r=h.plan(self.cfg,self.web,self.root,self.csv,self.ledger);self.assertTrue(all((date.fromisoformat(b)-date.fromisoformat(a)).days<366 for a,b,_ in self.tasks()));self.assertEqual(self.tasks()[-1][1],'2021-05-01');self.assertEqual(r['totals']['period_days'],487)
 def test_recovered_without_values_remains_queryable(self):
  self.set_gap('runtime_gaps','2020-01-02','RECOVERED');h.plan(self.cfg,self.web,self.root,self.csv,self.ledger);self.assertEqual(self.tasks(),[('2020-01-01','2020-01-10','PENDING')])
 def test_duplicate_csv_stops(self):
  self.write_csv([('2020-01-02','1'),('2020-01-02','2')])
  with self.assertRaises(ValueError):h.coverage('GR01',self.csv,self.ledger)
 def test_only_andalucia(self):
  self.cfg['community']='10'
  with self.assertRaises(ValueError):h.plan(self.cfg,self.web,self.root,self.csv,self.ledger)
if __name__=='__main__':unittest.main()
