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
    def correr(self, editar=lambda origen, i, fila: fila):
        """editar recibe origen, número de fila (0-89) y la fila; devuelve la fila o None para quitar el día."""
        m = w.muestra()
        with tempfile.TemporaryDirectory() as t:
            for origen, sufijo in (('web', '_datos_web_v3.csv'), ('api', '_datos_completos.csv')):
                (Path(t) / origen).mkdir(); i = 0
                for e in m['estaciones']:
                    with (Path(t) / origen / (e + sufijo)).open('w', newline='') as h:
                        x = csv.DictWriter(h, COL); x.writeheader()
                        for d in m['dias']:
                            r = dict.fromkeys(COL, '12.30'); r.update(Fecha=d, Estacion=e, EtPMon='777.7' if origen == 'web' else '888.8')
                            r = editar(origen, i, r); i += 1
                            if r: x.writerow(r)
            return w.comparar(Path(t) / 'web', Path(t) / 'api', m)
    def cambiar(self, filas, **valores):
        return self.correr(lambda o, i, r: {**r, **valores} if o == 'api' and i < filas else r)
    def quitar(self, origen, filas):
        return self.correr(lambda o, i, r: None if o == origen and i < filas else r)
    def test_iguales_y_no_mira_la_et0(self):
        r = self.correr(); self.assertEqual((r['resultado'], r['esperados'], r['comparados'], r['motivos']), ('CUMPLE', 810, 810, [])); self.assertNotIn('777', json.dumps(r))
    def test_redondeo_de_0_05_pasa_y_se_cuenta(self):
        r = self.cambiar(90, TempMax='12.35'); self.assertEqual((r['resultado'], r['grupos']['temperatura']['difieren_algo']), ('CUMPLE', 90))
    def test_limite_del_1_por_ciento_del_total(self):
        # 8 de 810 = 0,99 %; 9 = 1,11 %. Repartidos entre temperatura y humedad: ningún grupo llega al 2 %.
        self.assertEqual(self.cambiar(4, TempMax='13', HumedadMax='13')['resultado'], 'CUMPLE')
        self.assertEqual(self.cambiar(5, TempMax='13', HumedadMax='13')['motivos'], ['más del 1 % de todos los valores difiere en más de 0,05'])
    def test_limite_del_2_por_ciento_de_un_grupo(self):
        self.assertEqual(self.cambiar(1, Radiacion='13')['resultado'], 'CUMPLE')       # 1 de 90
        self.assertEqual(self.cambiar(2, Radiacion='13')['motivos'], ['más del 2 % de los valores de radiacion difiere en más de 0,05'])
    def test_dias_que_faltan_en_cada_origen(self):
        for o in ('web', 'api'):
            self.assertEqual(self.quitar(o, 4)['resultado'], 'CUMPLE')                  # 36 de 810 = 4,4 %
            r = self.quitar(o, 5); self.assertEqual(r['motivos'], ['falta en la ' + o + ' más del 5 % de los valores esperados']); self.assertEqual(r['faltan'][o], 45)
    def test_casillas_vacias_en_un_solo_origen(self):
        self.assertEqual(self.cambiar(40, Radiacion='')['resultado'], 'CUMPLE')         # 40 de 810
        r = self.cambiar(41, Radiacion=''); self.assertEqual((r['resultado'], r['faltan']), ('PARAR_Y_AVISAR', {'web': 0, 'api': 41}))
    def test_faltan_casi_todos_los_dias(self): self.assertEqual(self.quitar('api', 89)['resultado'], 'PARAR_Y_AVISAR')
    def test_sin_ningun_valor(self): self.assertIn('no hay ningún valor que comparar', self.quitar('web', 90)['motivos'])
    def test_vacias_en_los_dos_no_son_falta_pero_se_dicen(self):
        r = self.correr(lambda o, i, r: {**r, 'Radiacion': ''}); self.assertEqual((r['faltan'], r['grupos']['radiacion']['vacios_en_los_dos'], r['grupos_sin_comparar']), ({'web': 0, 'api': 0}, 90, ['radiacion']))
    def test_sin_fichero_faltan_todos(self):
        with tempfile.TemporaryDirectory() as t: self.assertEqual(w.comparar(t, t, w.muestra())['faltan'], {'web': 810, 'api': 810})

if __name__ == '__main__': unittest.main()
