"""Fusión de un lote web con estaciones que V3 ya tiene, en una copia de juguete de V3."""
import csv, io, json, os, sqlite3, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
RAIZ = Path(tempfile.mkdtemp()); os.environ['SIAR_V3_DATOS'] = str(RAIZ)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'lotes'))
import importar_fusion as imp, separar_lote as sep
COL = ('Fecha','TempMedia','TempMax','HorMinTempMax','TempMin','HorMinTempMin','HumedadMedia','HumedadMax','HorMinHumMax','HumedadMin','HorMinHumMin','VelViento','DirViento','VelVientoMax','HorMinVelMax','DirVientoVelMax','Radiacion','Precipitacion','TempSuelo1','TempSuelo2','EtPMon','PePMon','Estacion')

def texto(estacion, valores, fin):
    s = io.StringIO(); w = csv.writer(s, lineterminator=fin); w.writerow(COL)
    for d, t in valores: w.writerow([d, t] + ['1'] * 20 + [estacion])
    return s.getvalue().encode()

class Lotes(unittest.TestCase):
    def setUp(self):
        import shutil
        for p in RAIZ.iterdir(): shutil.rmtree(p)
        for p in ('csv', 'ledger', 'publication/datos_siar_v3', 'preparaciones-web/T/13/csv'): (RAIZ / p).mkdir(parents=True)
        self.lote = RAIZ / 'preparaciones-web/T/13'
        self.vieja = texto('M01', [('2025-12-30', '10.1234'), ('2025-12-31', '11.5')], '\n')
        (RAIZ / 'csv/M01_datos_completos.csv').write_bytes(self.vieja); (RAIZ / 'publication/datos_siar_v3/M01_datos_completos.csv').write_bytes(self.vieja)
        g = lambda *a: subprocess.run(['git', '-C', str(RAIZ / 'publication'), '-c', 'user.name=p', '-c', 'user.email=p@p', '-c', 'commit.gpgsign=false', *a], check=True, capture_output=True)
        g('init', '-q'); g('add', '.'); g('commit', '-qm', 'x')
        web = {'M01': texto('M01', [('2025-12-31', '11.52'), ('2026-01-01', '9'), ('2026-01-02', '8')], '\r\n'), 'M04': texto('M04', [('2026-01-01', '7')], '\r\n')}
        for c, b in web.items(): (self.lote / 'csv' / (c + '_datos_completos.csv')).write_bytes(b)
        rev = ('estacion,fecha,evidencia,inicio_bloque,fin_bloque,sha256_bloque,periodo_catalogo\r\n'
               'M01,2026-01-03,FILA_SIN_VALORES,a,b,h1,DENTRO\r\nM01,2025-12-30,FILA_SIN_VALORES,a,b,h1,DENTRO\r\nM01,2003-01-01,FECHA_SIN_FILA,a,b,h1,FUERA\r\nM04,2026-01-02,FILA_SIN_VALORES,a,b,h2,DENTRO\r\n').encode()
        (self.lote / 'fechas-revision.csv').write_bytes(rev)
        (self.lote / 'informe.json').write_text(json.dumps({'name': 'Madrid', 'snapshot_sha256': 's', 'missing_sha256': sep.sha(rev), 'stations': [
            {'station': c, 'rows': len(sep.filas(b)[2]), 'state': 'REVISAR', 'conflicts': int(c == 'M01'), 'missing': 1, 'soil_values_excluded_rows': 0, 'source_csv_sha256': sep.sha(b)} for c, b in web.items()]}))
        db = sqlite3.connect(RAIZ / 'ledger/state.sqlite')
        db.executescript("""create table v3_controls(id, paused); insert into v3_controls values(1,1);
            create table gap_ledger(station_code,observation_date,gap_status);
            create table runtime_gaps(station_code,observation_date,gap_status,first_detected_at_utc,evidence_ref,primary key(station_code,observation_date));
            create table v3_publication(station_code,observation_date,raw_sha256,state,git_commit,primary key(station_code,observation_date));
            insert into v3_publication values('M01','2025-12-30','x','PUBLISHED','c'),('M01','2025-12-31','x','PUBLISHED','c');"""); db.commit(); db.close()
        self.salida = mock.patch('builtins.print'); self.salida.start(); self.addCleanup(self.salida.stop)
    def sql(self, q):
        db = sqlite3.connect(RAIZ / 'ledger/state.sqlite')
        try: r = db.execute(q).fetchall(); db.commit(); return r
        finally: db.close()
    def v3(self): return (RAIZ / 'csv/M01_datos_completos.csv').read_bytes()
    def test_separar_conserva_v3_byte_a_byte_y_no_lo_toca(self):
        sep.separar(self.lote); self.assertEqual(self.v3(), self.vieja)
        f = (self.lote / 'fusion-revision/M01_datos_completos.csv').read_bytes()
        self.assertTrue(f.startswith(self.vieja)); self.assertNotIn(b'\r', f); self.assertNotIn(b'11.52', f)
        i = json.loads((self.lote / 'fusion-revision/informe-fusion.json').read_text())['stations'][0]
        self.assertEqual((i['previous'], i['added'], i['overlap'], i['final'], i['overlap_cells_over_0_05']), (2, 2, 1, 4, 0))
        n = json.loads((RAIZ / 'preparaciones-web/T-nuevas/13/informe.json').read_text()); self.assertEqual([s['station'] for s in n['stations']], ['M04'])
        self.assertEqual((RAIZ / 'preparaciones-web/T-nuevas/13/fechas-revision.csv').read_text().count('M01'), 0)
    def test_sin_aplicar_no_escribe(self):
        sep.separar(self.lote); self.assertEqual(imp.importar(self.lote), (2, 1)); self.assertEqual(self.v3(), self.vieja); self.assertEqual(self.sql('select count(*) from v3_publication'), [(2,)])
    def test_aplicar(self):
        sep.separar(self.lote); self.assertEqual(imp.importar(self.lote, True), (2, 1))
        self.assertEqual(self.v3(), (self.lote / 'fusion-revision/M01_datos_completos.csv').read_bytes())
        self.assertEqual(self.sql("select observation_date from v3_publication where state='PENDING' order by 1"), [('2026-01-01',), ('2026-01-02',)])
        self.assertEqual(self.sql('select station_code,observation_date,gap_status from runtime_gaps'), [('M01', '2026-01-03', 'PENDING_RETRY')])
        self.assertEqual((self.lote / 'fusion-revision/respaldo/M01_datos_completos.csv').read_bytes(), self.vieja)
    def rechaza(self, aplicar=True):
        antes = self.v3()
        with self.assertRaises(AssertionError): imp.importar(self.lote, aplicar)
        self.assertEqual(self.v3(), antes)
    def test_exige_v3_en_pausa(self): sep.separar(self.lote); self.sql('update v3_controls set paused=0'); self.rechaza()
    def test_exige_que_no_haya_publicaciones_pendientes(self): sep.separar(self.lote); self.sql("update v3_publication set state='PENDING'"); self.rechaza(False)
    def test_si_v3_cambio_hay_que_volver_a_separar(self):
        sep.separar(self.lote); (RAIZ / 'csv/M01_datos_completos.csv').write_bytes(self.vieja + b'2026-01-05' + b',1' * 21 + b',M01\n'); self.rechaza(False)
    def test_si_falla_a_mitad_restaura(self):
        sep.separar(self.lote); self.sql("create trigger t before insert on v3_publication begin select raise(abort,'no'); end")
        with self.assertRaises(sqlite3.Error): imp.importar(self.lote, True)
        self.assertEqual(self.v3(), self.vieja); self.assertEqual(self.sql('select count(*) from runtime_gaps'), [(0,)])

if __name__ == '__main__': unittest.main()
