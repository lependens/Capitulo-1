"""Incorpora a V3 los CSV fusionados por separar_lote.py. Sin --aplicar solo comprueba.

    importar_fusion.py LOTE [--aplicar]

Exige V3 en pausa, sin publicaciones pendientes y con la copia de GitHub igual a la local. Guarda
antes los CSV y el registro. Si algo falla, restaura. La publicación la hace después V3.
"""
import csv, datetime, fcntl, hashlib, json, os, shutil, sqlite3, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from separar_lote import RAIZ, filas, sha

CIERRES = ('ledger/scheduler.lock', 'ledger/.v3-jobs.lock', 'csv/.v3.lock')

def poner(destino, datos):
    fd, tmp = tempfile.mkstemp(prefix='.fusion-', dir=destino.parent)
    try:
        with os.fdopen(fd, 'wb') as h: h.write(datos); h.flush(); os.fsync(h.fileno())
        os.replace(tmp, destino)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def importar(lote, aplicar=False):
    lote = Path(lote).resolve(); assert (RAIZ / 'preparaciones-web').resolve() in lote.parents
    d, C, repo = lote / 'fusion-revision', RAIZ / 'csv', RAIZ / 'publication'; B = d / 'respaldo'
    info = json.loads((d / 'informe-fusion.json').read_text(encoding='utf-8')); revision = (lote / 'fechas-revision.csv').read_bytes()
    assert sha(revision) == info['missing_sha256'], 'fechas-revision alterado'
    cierres, puestos, db, hecho = [], [], None, False
    try:
        for p in CIERRES:
            fd = os.open(RAIZ / p, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600); cierres.append(fd); fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(RAIZ / 'ledger/state.sqlite', timeout=30)
        assert db.execute("select count(*) from v3_publication where state='PENDING'").fetchone()[0] == 0, 'Hay publicaciones pendientes'
        if aplicar: assert db.execute('select paused from v3_controls').fetchone()[0] == 1, 'V3 debe estar en pausa'
        assert not subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain']).strip(), 'La copia de publicación tiene cambios'
        altas, revisar = [], []
        for x in info['stations']:
            f = C / (x['station'] + '_datos_completos.csv'); assert not f.is_symlink()
            vieja, nueva = f.read_bytes(), (d / f.name).read_bytes()
            assert sha(vieja) == x['old_sha256'], x['station'] + ': el CSV de V3 ha cambiado; hay que volver a separar el lote'
            assert sha(nueva) == x['merged_sha256'], x['station'] + ': CSV fusionado alterado'
            assert sha(subprocess.check_output(['git', '-C', str(repo), 'show', 'HEAD:datos_siar_v3/' + f.name])) == x['old_sha256'], x['station'] + ': GitHub difiere'
            v, n = filas(vieja)[2], filas(nueva)[2]
            assert all(n.get(k) == l for k, l in v.items()), x['station'] + ': altera filas previas'
            dias = sorted(set(n) - set(v)); assert len(dias) == x['added'] and len(n) == x['final']
            altas += [(x['station'], k, x['source_sha256']) for k in dias]
            revisar += [(r['estacion'], r['fecha'], 'siar-web:' + r['sha256_bloque']) for r in csv.DictReader(revision.decode('utf-8').splitlines())
                        if r['estacion'] == x['station'] and r['periodo_catalogo'] == 'DENTRO' and r['fecha'] not in n]
        existe = lambda t, e, k: db.execute(f'select 1 from {t} where station_code=? and observation_date=?', (e, k)).fetchone()
        assert not any(existe('v3_publication', e, k) for e, k, _ in altas), 'Fechas ya registradas como publicadas'
        revisar = [r for r in revisar if not existe('runtime_gaps', *r[:2]) and not existe('gap_ledger', *r[:2])]
        print('VERIFICADO', len(info['stations']), 'ESTACIONES', len(altas), 'FILAS_NUEVAS', len(revisar), 'FECHAS_A_REVISAR', flush=True)
        if not aplicar: return len(altas), len(revisar)
        B.mkdir(mode=0o700)
        for x in info['stations']: shutil.copy2(C / (x['station'] + '_datos_completos.csv'), B)
        copia = sqlite3.connect(B / 'state.sqlite'); db.backup(copia); assert copia.execute('pragma integrity_check').fetchone()[0] == 'ok'; copia.close()
        db.execute('BEGIN IMMEDIATE')
        for x in info['stations']:
            f = C / (x['station'] + '_datos_completos.csv'); puestos.append(f); poner(f, (d / f.name).read_bytes())
        ahora = datetime.datetime.now(datetime.timezone.utc).isoformat()
        db.executemany("insert into v3_publication(station_code,observation_date,raw_sha256,state,git_commit) values(?,?,?,'PENDING',NULL)", altas)
        db.executemany("insert into runtime_gaps(station_code,observation_date,gap_status,first_detected_at_utc,evidence_ref) values(?,?,'PENDING_RETRY',?,?)", [(e, k, ahora, ev) for e, k, ev in revisar])
        db.commit(); hecho = True
        (d / 'importacion.json').write_text(json.dumps({'status': 'INCORPORADO_LOCAL_PENDIENTE_GITHUB', 'utc': ahora, 'rows_added': len(altas), 'review_new': len(revisar)}, indent=2))
        print('IMPORTADO_LOCAL', len(puestos), len(altas), 'REVISIONES_NUEVAS', len(revisar), flush=True)
        return len(altas), len(revisar)
    except BaseException:
        if db: db.rollback()
        if not hecho:
            for f in puestos: poner(f, (B / f.name).read_bytes())
        raise
    finally:
        if db: db.close()
        for fd in reversed(cierres): fcntl.flock(fd, fcntl.LOCK_UN); os.close(fd)

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--aplicar']
    if len(args) != 1: sys.exit(__doc__)
    importar(args[0], '--aplicar' in sys.argv)
