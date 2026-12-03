import csv
import subprocess
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch
from siar_sync_v3 import publish_v3
from siar_sync_v3.runtime import CANONICAL_COLUMNS, RuntimeLedger

class BulkPublishTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='siar-publish-regression-')
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/'csv').mkdir(); (self.root/'ledger').mkdir()
        self.repo=self.root/'repo'; self.repo.mkdir()
        self.git('init','-b','main'); self.git('config','user.email','test@example.invalid'); self.git('config','user.name','Test')
        (self.repo/'README').write_text('fixture');self.git('add','README');self.git('commit','-m','initial')
    def git(self,*args):
        return subprocess.run(['git',*args],cwd=self.repo,capture_output=True,check=True)
    def prepare(self, count=3, absent=False):
        days=[(date(2000,1,1)+timedelta(days=i)).isoformat() for i in range(count)]
        for station in ('XX01','XX02'):
            with (self.root/'csv'/f'{station}_datos_completos.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=CANONICAL_COLUMNS);writer.writeheader()
                for day in days:
                    row={key:'' for key in CANONICAL_COLUMNS};row.update(Fecha=day,Estacion=station,TempMedia='10');writer.writerow(row)
        with RuntimeLedger(self.root/'ledger/state.sqlite') as ledger:
            for station in ('XX01','XX02'):
                ledger.connection.executemany('INSERT INTO v3_publication VALUES (?,?,?,?,?)',[(station,d,'fixture','PENDING',None) for d in days])
            if absent:ledger.connection.execute('INSERT INTO v3_publication VALUES (?,?,?,?,?)',('XX02','2039-01-01','fixture','PENDING',None))
            ledger.connection.commit()
    def states(self):
        with RuntimeLedger(self.root/'ledger/state.sqlite') as ledger:
            return list(ledger.connection.execute('select state, count(*) from v3_publication group by state'))
    def push(self,token,relative_paths):
        self.git('add','--',*relative_paths);self.git('commit','-m','publish');return True,'ok'
    def perform(self,push=None):
        with patch.object(publish_v3,'ROOT',self.root),patch.object(publish_v3,'REPO',self.repo),patch.object(publish_v3.siar_worker,'push_to_github',side_effect=push or self.push):
            return publish_v3.publish_pending('fixture')
    def test_large_batch_reads_each_station_once_and_marks_every_date(self):
        self.prepare(5000); original=Path.open; reads=[]
        def tracked(path,*args,**kwargs):
            if path.parent==self.root/'csv' and kwargs.get('encoding')=='utf-8-sig': reads.append(path.name)
            return original(path,*args,**kwargs)
        with patch.object(Path,'open',tracked):self.assertEqual(self.perform(),'publicaci�n completada')
        self.assertCountEqual(reads,['XX01_datos_completos.csv','XX02_datos_completos.csv'])
        self.assertEqual([tuple(r) for r in self.states()],[('PUBLISHED',10000)])
    def test_missing_date_never_marks_any_row_published(self):
        self.prepare(absent=True)
        with self.assertRaisesRegex(RuntimeError,'falta la fila'):self.perform()
        self.assertEqual([tuple(r) for r in self.states()],[('PENDING',7)])
    def test_failed_push_keeps_all_rows_pending(self):
        self.prepare()
        with self.assertRaisesRegex(RuntimeError,'no se ha completado'):self.perform(lambda *a,**kw:(False,'failed'))
        self.assertEqual([tuple(r) for r in self.states()],[('PENDING',6)])
    def test_wrong_commit_hash_keeps_all_rows_pending(self):
        self.prepare()
        def bad_push(token,relative_paths):
            (self.repo/relative_paths[0]).write_text('incorrect')
            return self.push(token,relative_paths)
        with self.assertRaisesRegex(RuntimeError,'no coincide'):self.perform(bad_push)
        self.assertEqual([tuple(r) for r in self.states()],[('PENDING',6)])
