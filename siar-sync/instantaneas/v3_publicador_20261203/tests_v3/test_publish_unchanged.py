import shutil
from unittest import TestCase
from tests_v3.test_publish_bulk_regression import BulkPublishTests

class UnchangedTests(BulkPublishTests):
    def test_existing_identical_files_are_not_rewritten_and_other_changes_publish(self):
        self.prepare(3)
        folder=self.repo/'datos_siar_v3';folder.mkdir()
        for station in ('XX01','XX02'):
            name=station+'_datos_completos.csv';shutil.copy2(self.root/'csv'/name,folder/name)
        unchanged=folder/'XX01_datos_completos.csv';inode=unchanged.stat().st_ino
        target=folder/'XX02_datos_completos.csv';target.write_text('obsolete')
        extra=self.root/'csv'/'XX03_datos_completos.csv';extra.write_text('Fecha,Estacion\n2025-01-01,XX03\n')
        self.assertEqual(self.perform(),'publicaci�n completada')
        self.assertEqual(inode,unchanged.stat().st_ino)
        self.assertEqual(target.read_bytes(),(self.root/'csv'/target.name).read_bytes())
        self.assertEqual(self.git('show','HEAD:datos_siar_v3/XX03_datos_completos.csv').stdout,extra.read_bytes())
        self.assertEqual([tuple(r) for r in self.states()],[('PUBLISHED',6)])
