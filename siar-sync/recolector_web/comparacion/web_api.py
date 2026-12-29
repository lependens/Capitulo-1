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
TOLERANCIA, LIMITE = Decimal('0.05'), 0.01
AQUI = Path(__file__).resolve().parent

def muestra():
    lista = json.loads((AQUI.parent / 'panel/estaciones_permitidas.json').read_text(encoding='utf-8'))['comunidades']['02']
    rng = random.Random(SEMILLA)
    activas = [c for c in sorted(lista) if c != 'HU11']   # de baja en 2025: no cubre todo el periodo
    estaciones = [rng.choice([c for c in activas if c.rstrip('0123456789') == p]) for p in PROVINCIAS]
    dias = [DESDE + timedelta(days=i) for i in range((HASTA - DESDE).days + 1)]
    return {'semilla': SEMILLA, 'estaciones': estaciones, 'dias': [d.isoformat() for d in sorted(rng.sample(dias, 30))]}

def leer(carpeta, estacion, dias):
    f = next(p for p in (Path(carpeta) / (estacion + s) for s in ('_datos_completos.csv', '_datos_web_v3.csv')) if p.exists())
    columnas = [c for g in GRUPOS.values() for c in g]
    with f.open(encoding='utf-8-sig', newline='') as h:
        return {r['Fecha']: {c: r[c].strip() for c in columnas} for r in csv.DictReader(h) if r['Fecha'] in dias}

def comparar(web, api, m):
    grupos = {g: {'comparados': 0, 'difieren_mas_de_0_05': 0, 'difieren_algo': 0, 'solo_en_un_origen': 0} for g in GRUPOS}
    faltan = {'web': 0, 'api': 0}
    for e in m['estaciones']:
        a, b = leer(web, e, set(m['dias'])), leer(api, e, set(m['dias']))
        for d in m['dias']:
            faltan['web'] += d not in a; faltan['api'] += d not in b
            if d not in a or d not in b: continue
            for g, columnas in GRUPOS.items():
                for c in columnas:
                    x, y = a[d][c], b[d][c]
                    if bool(x) != bool(y): grupos[g]['solo_en_un_origen'] += 1
                    elif x:
                        dif = abs(Decimal(x) - Decimal(y))
                        grupos[g]['comparados'] += 1
                        grupos[g]['difieren_algo'] += dif > 0
                        grupos[g]['difieren_mas_de_0_05'] += dif > TOLERANCIA
    n = sum(g['comparados'] for g in grupos.values()); malos = sum(g['difieren_mas_de_0_05'] for g in grupos.values())
    return {'estaciones': m['estaciones'], 'dias': len(m['dias']), 'dias_estacion_que_faltan': faltan, 'grupos': grupos,
            'comparados': n, 'difieren_mas_de_0_05': malos, 'proporcion': round(malos / n, 5) if n else None,
            'resultado': 'SIN_DATOS' if not n else 'PARAR_Y_AVISAR' if malos / n > LIMITE else 'CUMPLE'}

if __name__ == '__main__':
    if sys.argv[1:] == ['muestra']:
        (AQUI / 'muestra_aragon.json').write_text(json.dumps(muestra(), indent=1) + '\n', encoding='utf-8')
    elif len(sys.argv) == 5 and sys.argv[1] == 'comparar':
        r = comparar(sys.argv[2], sys.argv[3], json.loads((AQUI / 'muestra_aragon.json').read_text(encoding='utf-8')))
        Path(sys.argv[4]).write_text(json.dumps(r, ensure_ascii=False, indent=1) + '\n', encoding='utf-8'); print(json.dumps(r, ensure_ascii=False))
    else: sys.exit(__doc__)
