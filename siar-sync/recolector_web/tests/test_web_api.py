import csv, json, sys, tempfile, unittest
from pathlib import Path
AQUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AQUI / 'comparacion'))
import web_api as w

COL = ['Fecha', 'TempMedia', 'TempMax', 'TempMin', 'HumedadMedia', 'HumedadMax', 'HumedadMin', 'VelViento', 'VelVientoMax', 'Radiacion', 'EtPMon', 'Estacion']

class WebApi(unittest.TestCase):
    def test_muestra_guardada_es_la_del_sorteo(self):
        m = w.muestra(); self.assertEqual(m, json.loads((AQUI / 'comparacion/muestra_aragon.json').read_text()))
        self.assertEqual([e.rstrip('0123456789') for e in m['estaciones']], ['HU', 'TE', 'Z']); self.assertEqual(len(set(m['dias'])), 30)
    def correr(self, cambio=None, dias=30):
        m = w.muestra()
        with tempfile.TemporaryDirectory() as t:
            for origen, sufijo in (('web', '_datos_web_v3.csv'), ('api', '_datos_completos.csv')):
                (Path(t) / origen).mkdir()
                for e in m['estaciones']:
                    with (Path(t) / origen / (e + sufijo)).open('w', newline='') as h:
                        x = csv.DictWriter(h, COL); x.writeheader()
                        for d in m['dias'][:dias]:
                            r = dict.fromkeys(COL, '12.30'); r.update(Fecha=d, Estacion=e, EtPMon='777.7' if origen == 'web' else '888.8')
                            if origen == 'api' and cambio: r.update(cambio)
                            x.writerow(r)
            return w.comparar(Path(t) / 'web', Path(t) / 'api', m)
    def test_iguales_y_no_mira_la_et0(self):
        r = self.correr(); self.assertEqual((r['resultado'], r['comparados'], r['difieren_mas_de_0_05']), ('CUMPLE', 810, 0)); self.assertNotIn('777', json.dumps(r))
    def test_redondeo_pasa_y_se_cuenta(self):
        r = self.correr({'TempMax': '12.35'}); self.assertEqual((r['resultado'], r['grupos']['temperatura']['difieren_algo']), ('CUMPLE', 90))
    def test_mas_del_1_por_ciento_para(self): self.assertEqual(self.correr({'VelViento': '12.36'})['resultado'], 'PARAR_Y_AVISAR')
    def test_dias_que_faltan_se_cuentan(self): self.assertEqual(self.correr(dias=28)['dias_estacion_que_faltan'], {'web': 6, 'api': 6})

if __name__ == '__main__': unittest.main()
