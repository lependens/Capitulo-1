"""Separa un lote ya preparado y auditado en estaciones nuevas y estaciones que V3 ya tiene.

    separar_lote.py LOTE     por ejemplo preparaciones-web/20261230T100000Z/13

No escribe en V3. Crea <instantánea>-nuevas/<código>, listo para importar_lote_nuevo_v3.py, y
LOTE/fusion-revision con el CSV fusionado: las filas de V3 se conservan byte a byte y solo se
añaden las fechas sin fila. Es el criterio de la fusión de Andalucía del 3-12-2026.
"""
import csv, hashlib, io, json, os, shutil, sys
from decimal import Decimal
from pathlib import Path

RAIZ = Path(os.environ.get('SIAR_V3_DATOS', '/home/josep/siar-sync-v3-data'))
REVISAR = ('TempMedia', 'TempMax', 'TempMin', 'HumedadMedia', 'HumedadMax', 'HumedadMin', 'VelViento', 'VelVientoMax', 'Radiacion')
sha = lambda b: hashlib.sha256(b).hexdigest()

def filas(raw):
    """(cabecera, fin de línea, {fecha: línea original}). Los CSV de V3 no llevan comillas ni saltos internos."""
    fin = '\r\n' if b'\r\n' in raw else '\n'
    texto = raw.decode('utf-8'); assert '"' not in texto, 'CSV con comillas: no se fusiona'
    lineas = texto.split(fin); assert lineas[-1] == '', 'Falta el salto final'
    por_fecha = {}
    for l in lineas[1:-1]:
        d = l.split(',', 1)[0]; assert len(d) == 10 and d not in por_fecha, 'Fecha inválida o duplicada'
        por_fecha[d] = l
    return lineas[0], fin, por_fecha

def fusionar(vieja, web):
    """(bytes fusionados, fechas añadidas, fechas comunes, casillas comunes que difieren en más de 0,05)."""
    cab, fin, v = filas(vieja); cab_web, _, w = filas(web)
    assert cab.lstrip('\ufeff') == cab_web.lstrip('\ufeff'), 'Cabeceras distintas'
    nuevas = sorted(set(w) - set(v)); comunes = sorted(set(w) & set(v))
    col = cab.lstrip('\ufeff').split(','); grandes = 0
    for d in comunes:
        a, b = dict(zip(col, v[d].split(','))), dict(zip(col, w[d].split(',')))
        grandes += sum(bool(a[c] and b[c]) and abs(Decimal(a[c]) - Decimal(b[c])) > Decimal('0.05') for c in REVISAR)
    todas = {**w, **v}
    return (fin.join([cab] + [todas[d] for d in sorted(todas)]) + fin).encode('utf-8'), nuevas, comunes, grandes

def separar(lote):
    lote = Path(lote).resolve(); assert (RAIZ / 'preparaciones-web').resolve() in lote.parents
    info = json.loads((lote / 'informe.json').read_text(encoding='utf-8'))
    bruto = (lote / 'fechas-revision.csv').read_bytes(); assert sha(bruto) == info['missing_sha256'], 'fechas-revision alterado'
    assert not [s for s in info['stations'] if s['state'] == 'ERROR'], 'Hay estaciones con error'
    revision = list(csv.reader(io.StringIO(bruto.decode('utf-8')))); destino = lambda c: RAIZ / 'csv' / (c + '_datos_completos.csv')
    con_datos = [s for s in info['stations'] if s['rows']]
    nuevas = [s for s in con_datos if not destino(s['station']).exists()]
    viejas = [s for s in con_datos if destino(s['station']).exists()]
    for s in con_datos: assert sha((lote / 'csv' / destino(s['station']).name).read_bytes()) == s['source_csv_sha256'], 'CSV alterado'
    if nuevas:
        d = lote.parent.with_name(lote.parent.name + '-nuevas') / lote.name; (d / 'csv').mkdir(parents=True)
        codigos = {s['station'] for s in nuevas}
        for c in codigos: shutil.copy2(lote / 'csv' / destino(c).name, d / 'csv')
        out = io.StringIO(); w = csv.writer(out); w.writerows([revision[0]] + [r for r in revision[1:] if r[0] in codigos])
        (d / 'fechas-revision.csv').write_bytes(out.getvalue().encode('utf-8'))
        (d / 'informe.json').write_text(json.dumps({**info, 'name': info['name'] + ' - estaciones nuevas', 'missing_sha256': sha((d / 'fechas-revision.csv').read_bytes()), 'stations': nuevas}, ensure_ascii=False, indent=2), encoding='utf-8')
        print('NUEVAS', d, sorted(codigos), 'FILAS', sum(s['rows'] for s in nuevas))
    if viejas:
        d = lote / 'fusion-revision'; d.mkdir(); informe = []
        for s in viejas:
            f = destino(s['station']); assert not f.is_symlink(); vieja = f.read_bytes()
            nueva, añadidas, comunes, grandes = fusionar(vieja, (lote / 'csv' / f.name).read_bytes())
            (d / f.name).write_bytes(nueva)
            informe.append({'station': s['station'], 'previous': len(filas(vieja)[2]), 'added': len(añadidas), 'overlap': len(comunes), 'final': len(filas(nueva)[2]),
                            'first_added': añadidas[0] if añadidas else None, 'last_added': añadidas[-1] if añadidas else None, 'overlap_cells_over_0_05': grandes,
                            'old_sha256': sha(vieja), 'merged_sha256': sha(nueva), 'source_sha256': s['source_csv_sha256'], 'excluded_soil_rows': s['soil_values_excluded_rows']})
            print('FUSION', informe[-1])
        (d / 'informe-fusion.json').write_text(json.dumps({'name': info['name'], 'snapshot_sha256': info['snapshot_sha256'], 'missing_sha256': info['missing_sha256'], 'stations': informe}, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__':
    if len(sys.argv) != 2: sys.exit(__doc__)
    separar(sys.argv[1])
