"""Pide por la API de SIAR la muestra sorteada (muestra_aragon.json) para compararla con la web.

    pedir_muestra_api.py SALIDA      en iaserver, con el cliente y las credenciales de la sonda O1

Un día y una estación por consulta (90 registros), una cada 10 s. Ninguna entre los minutos 39 y 44,
porque la sonda corre en el 41. No pide si quedarían menos de 1.000 registros o peticiones, y para a
los 5 fallos seguidos. No guarda la ET0 ni la lluvia efectiva: la prueba del estudio 11 es a ciegas.
Se puede repetir: solo pide lo que falta.
"""
import csv, json, os, sys, time
from datetime import datetime
from pathlib import Path

SONDA = '/home/josep/capitulo-2-sonda/tools'
COLUMNAS = ('Fecha', 'TempMedia', 'TempMax', 'TempMin', 'HumedadMedia', 'HumedadMax', 'HumedadMin', 'VelViento', 'VelVientoMax', 'Radiacion', 'Estacion')
PAUSA, MARGEN, MAX_SEGUIDOS = 10, 1000, 5
VETADO = range(39, 45)
AQUI = Path(__file__).resolve().parent

def cabe(info, n):
    libre = lambda tope, uso: int(info.get(tope) or 0) - int(info.get(uso) or 0)
    return min(libre('MaxRegistrosDia', 'RegistrosAcumuladosDia'), libre('MaxAccesosDia', 'NumAccesosDiaActual')) - n >= MARGEN

def esperar_hueco(ahora=datetime.now, dormir=time.sleep):
    while ahora().minute in VETADO: dormir(15)

def hechos(salida, estacion):
    f = salida / (estacion + '_datos_completos.csv')
    if not f.exists(): return set()
    with f.open(encoding='utf-8', newline='') as h: return {r['Fecha'] for r in csv.DictReader(h)}

def pedir(salida, consultar, info, muestra, dormir=time.sleep, hueco=esperar_hueco):
    """consultar(estacion, dia) -> (filas o None, detalle sin credenciales)."""
    salida.mkdir(parents=True, exist_ok=True)
    cola = [(e, d) for e in muestra['estaciones'] for d in muestra['dias'] if d not in hechos(salida, e)]
    if not cabe(info, len(cola)): return 'CUOTA_RESERVADA', 0, len(cola), 0
    bien = vacios = seguidos = 0
    for e, d in cola:
        hueco(); filas, detalle = consultar(e, d); dormir(PAUSA)
        if filas is None:
            seguidos += 1; print('FALLA', e, d, detalle, flush=True)
            if seguidos >= MAX_SEGUIDOS: return 'PARADO_FALLOS', bien, len(cola) - bien - vacios, vacios
            continue
        seguidos = 0; filas = [f for f in filas if f['Fecha'] == d and f['Estacion'] == e]
        if not filas: vacios += 1; print('SIN_FILA', e, d, flush=True); continue
        assert len(filas) == 1, 'Más de una fila para el mismo día'
        f = salida / (e + '_datos_completos.csv'); nuevo = not f.exists()
        with f.open('a', encoding='utf-8', newline='') as h:
            w = csv.DictWriter(h, COLUMNAS)
            if nuevo: w.writeheader()
            w.writerow({c: filas[0].get(c, '') for c in COLUMNAS})
        bien += 1
    return ('COMPLETA' if bien + vacios == len(cola) else 'PARCIAL'), bien, len(cola) - bien - vacios, vacios

def main(salida):
    sys.path.insert(0, SONDA)
    import siar_latency_probe as probe, siar_latency_server as server
    server.check_worker(server.CAPITULO1); os.environ.update(server.load_credentials())
    worker = probe.load_worker(server.CAPITULO1); esperar_hueco(); token, info = probe.authenticate(worker)
    def consultar(estacion, dia):
        try: r = worker._siar_get(f'{worker.API_BASE}/Datos/{worker.TIPO_DATOS}/ESTACION', params={'token': token, 'Id': estacion, 'FechaInicial': dia, 'FechaFinal': dia, 'DatosCalculados': 'true'}, timeout=60)
        except Exception as exc: return None, type(exc).__name__      # el texto puede llevar la URL con el token
        if r.status_code != 200: return None, 'HTTP ' + str(r.status_code)
        try: j = r.json()
        except ValueError: return None, 'respuesta no JSON'
        datos = next((j[k] for k in ('datos', 'Datos') if j.get(k) is not None), None) if isinstance(j, dict) else j
        if not isinstance(datos, list): return None, 'sin lista de datos'
        filas = probe.capture_rows(worker, 'muestra', probe.utc_now(), estacion, 'muestra', [x for x in datos if x.get('Estacion', estacion) == estacion])
        return [{**{c: x.get(c, '') for c in COLUMNAS}, 'Fecha': x['fecha_civil'], 'Estacion': estacion} for x in filas], ''
    print('RESULTADO, guardadas, sin pedir o fallidas, sin fila:', *pedir(Path(salida), consultar, info, json.loads((AQUI / 'muestra_aragon.json').read_text())))

if __name__ == '__main__':
    if len(sys.argv) != 2: sys.exit(__doc__)
    main(sys.argv[1])
