"""Comparación web–API de Aragón para el estudio 11 (config/thresholds_v11.json de Capitulo-2).

La prueba del estudio es a ciegas: este programa solo cuenta diferencias. No lee la ET0
ni la lluvia efectiva y no escribe ningún valor observado.

  web_api.py muestra                      sortea estaciones y días (no lee datos)
  web_api.py comparar WEB API SALIDA      WEB y API: carpetas con <estacion>_datos_completos.csv
                                          o <estacion>_datos_web_v3.csv
"""
import csv, json, random, sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

SEMILLA = 20261126
DESDE, HASTA = date(2020, 1, 1), date(2025, 12, 31)   # periodo de prueba del estudio 11
PROVINCIAS = ('HU', 'TE', 'Z')
GRUPOS = {
    'temperatura': ('TempMedia', 'TempMax', 'TempMin'),
    'humedad': ('HumedadMedia', 'HumedadMax', 'HumedadMin'),
    'viento': ('VelViento', 'VelVientoMax'),
    'radiacion': ('Radiacion',),
}
TOLERANCIA = Decimal('0.05')
LIMITE_TOTAL, LIMITE_GRUPO, LIMITE_FALTAN = 0.01, 0.02, 0.05   # se para si se SUPERA cualquiera
AQUI = Path(__file__).resolve().parent

def muestra():
    lista = json.loads((AQUI.parent / 'panel/estaciones_permitidas.json').read_text(encoding='utf-8'))['comunidades']['02']
    rng = random.Random(SEMILLA)
    activas = [c for c in sorted(lista) if c != 'HU11']   # de baja en 2025: no cubre todo el periodo
    estaciones = [rng.choice([c for c in activas if c.rstrip('0123456789') == p]) for p in PROVINCIAS]
    dias = [DESDE + timedelta(days=i) for i in range((HASTA - DESDE).days + 1)]
    return {'semilla': SEMILLA, 'estaciones': estaciones, 'dias': [d.isoformat() for d in sorted(rng.sample(dias, 30))]}

def leer(carpeta, estacion, dias):
    f = next((p for p in (Path(carpeta) / (estacion + s) for s in ('_datos_completos.csv', '_datos_web_v3.csv')) if p.exists()), None)
    if f is None: return {}   # sin fichero, faltan todos sus días
    columnas = [c for g in GRUPOS.values() for c in g]
    with f.open(encoding='utf-8-sig', newline='') as h:
        return {r['Fecha']: {c: r[c].strip() for c in columnas} for r in csv.DictReader(h) if r['Fecha'] in dias}

def comparar(web, api, m):
    """Falta un valor si no está el día en ese origen o si la casilla está vacía solo en él.

    Vacía en los dos con el día presente no es una falta: se cuenta aparte.
    """
    grupos = {g: {'esperados': 0, 'comparados': 0, 'difieren_algo': 0, 'difieren_mas_de_0_05': 0,
                  'faltan_web': 0, 'faltan_api': 0, 'vacios_en_los_dos': 0} for g in GRUPOS}
    dias_faltan = {'web': 0, 'api': 0}
    for e in m['estaciones']:
        a, b = leer(web, e, set(m['dias'])), leer(api, e, set(m['dias']))
        for d in m['dias']:
            fa, fb = a.get(d), b.get(d)
            dias_faltan['web'] += fa is None; dias_faltan['api'] += fb is None
            for g, columnas in GRUPOS.items():
                t = grupos[g]
                for c in columnas:
                    x, y = (fa or {}).get(c, ''), (fb or {}).get(c, '')
                    t['esperados'] += 1
                    t['faltan_web'] += fa is None or (not x and bool(y))
                    t['faltan_api'] += fb is None or (not y and bool(x))
                    t['vacios_en_los_dos'] += fa is not None and fb is not None and not x and not y
                    if x and y:
                        dif = abs(Decimal(x) - Decimal(y))
                        t['comparados'] += 1
                        t['difieren_algo'] += dif > 0
                        t['difieren_mas_de_0_05'] += dif > TOLERANCIA
    suma = lambda k: sum(t[k] for t in grupos.values())
    parte = lambda x, n: x / n if n else 0
    n, malos, esperados = suma('comparados'), suma('difieren_mas_de_0_05'), suma('esperados')
    motivos = []
    if parte(malos, n) > LIMITE_TOTAL: motivos.append('más del 1 % de todos los valores difiere en más de 0,05')
    motivos += ['más del 2 % de los valores de ' + g + ' difiere en más de 0,05' for g, t in grupos.items() if parte(t['difieren_mas_de_0_05'], t['comparados']) > LIMITE_GRUPO]
    motivos += ['falta en la ' + o + ' más del 5 % de los valores esperados' for o in ('web', 'api') if parte(suma('faltan_' + o), esperados) > LIMITE_FALTAN]
    if not n: motivos.append('no hay ningún valor que comparar')
    return {'estaciones': m['estaciones'], 'dias': len(m['dias']), 'dias_estacion_que_faltan': dias_faltan, 'grupos': grupos,
            'esperados': esperados, 'comparados': n, 'difieren_mas_de_0_05': malos,
            'faltan': {'web': suma('faltan_web'), 'api': suma('faltan_api')},
            'grupos_sin_comparar': [g for g, t in grupos.items() if not t['comparados']],
            'motivos': motivos, 'resultado': 'PARAR_Y_AVISAR' if motivos else 'CUMPLE'}

if __name__ == '__main__':
    if sys.argv[1:] == ['muestra']:
        (AQUI / 'muestra_aragon.json').write_text(json.dumps(muestra(), indent=1) + '\n', encoding='utf-8')
    elif len(sys.argv) == 5 and sys.argv[1] == 'comparar':
        r = comparar(sys.argv[2], sys.argv[3], json.loads((AQUI / 'muestra_aragon.json').read_text(encoding='utf-8')))
        Path(sys.argv[4]).write_text(json.dumps(r, ensure_ascii=False, indent=1) + '\n', encoding='utf-8'); print(json.dumps(r, ensure_ascii=False))
    else: sys.exit(__doc__)
