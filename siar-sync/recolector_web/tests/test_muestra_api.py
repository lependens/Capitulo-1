import sys, tempfile, unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'comparacion'))
import pedir_muestra_api as p
INFO = {'MaxRegistrosDia': 10000, 'RegistrosAcumuladosDia': 0, 'MaxAccesosDia': 5000, 'NumAccesosDiaActual': 0}
M = {'estaciones': ['HU18', 'Z02'], 'dias': ['2020-01-0%d' % i for i in range(1, 6)]}

class Muestra(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.d = Path(t.name); s = mock.patch('builtins.print'); s.start(); self.addCleanup(s.stop); self.n = 0
    def ir(self, f, info=INFO):
        def c(e, d): self.n += 1; return f(e, d)
        return p.pedir(self.d, c, info, M, lambda s: None, lambda: None)
    bien = staticmethod(lambda e, d: ([dict.fromkeys(p.COLUMNAS, '1') | {'Fecha': d, 'Estacion': e, 'EtPMon': '777'}], ''))
    def test_completa_sin_guardar_et0_y_reanudable(self):
        self.assertEqual(self.ir(self.bien), ('COMPLETA', 10, 0, 0)); self.assertNotIn('777', (self.d / 'Z02_datos_completos.csv').read_text())
        self.ir(self.bien); self.assertEqual(self.n, 10)
    def test_para_a_los_cinco_fallos(self): self.assertEqual(self.ir(lambda e, d: (None, 'x'))[0], 'PARADO_FALLOS'); self.assertEqual(self.n, 5)
    def test_respeta_el_margen(self): self.assertEqual(self.ir(self.bien, INFO | {'RegistrosAcumuladosDia': 8995})[0], 'CUOTA_RESERVADA'); self.assertEqual(self.n, 0)
    def test_sin_fila_no_se_inventa(self): self.assertEqual(self.ir(lambda e, d: ([], '')), ('COMPLETA', 0, 0, 10))
    def test_minutos_vetados(self):
        r = iter([datetime(2026, 12, 31, 20, m) for m in (39, 44, 45)]); n = []; p.esperar_hueco(lambda: next(r), n.append); self.assertEqual(len(n), 2)

if __name__ == '__main__': unittest.main()
