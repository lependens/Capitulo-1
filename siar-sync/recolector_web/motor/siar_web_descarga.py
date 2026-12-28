"""Descarga experimental de la tabla diaria p�blica SIAR, sin API ni V3."""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

URL = 'https://servicio.mapa.gob.es/siarweb/consultaDatos/consultaDatos'
SCHEMA = {0:'fecha', 1:'tempmedia', 2:'tempmax', 3:'horat', 4:'tempm',
          5:'horat', 6:'hummedia', 7:'hummax', 9:'hummin', 11:'velviento',
          12:'dirviento', 16:'rad', 17:'precip', 19:'et0'}
# La web cambio los nombres de las columnas el 28-12-2026, no el orden.
SCHEMA_2026_12 = {0:'fecha', 1:'tempmedia', 2:'tempmax', 3:'horatempmax', 4:'tempm',
          5:'horatempmin', 6:'humedadmedia', 7:'humedadmax', 9:'humedadmin', 11:'velviento',
          12:'dirviento', 16:'rad', 17:'precip', 18:'pepmon', 19:'etpmon'}

def spans(first, last, days):
    while first <= last:
        end = min(last, first + timedelta(days=days-1))
        yield first, end
        first = end + timedelta(days=1)

def validate(headers, rows, start, end):
    normalized = [x.lower().replace(' ', '') for x in headers]
    if len(headers) <= max(SCHEMA) or not any(all(normalized[i].startswith(p) for i,p in e.items()) for e in (SCHEMA,SCHEMA_2026_12)):
        raise ValueError('Esquema de SIAR no reconocido')
    found = {}
    for row in rows:
        if len(row) != len(headers): raise ValueError('N�mero de columnas incoherente')
        try: day = datetime.strptime(row[0], '%d/%m/%Y').date()
        except ValueError as exc: raise ValueError('Fecha no reconocida') from exc
        if not start <= day <= end or day in found: raise ValueError('Fecha duplicada o fuera del intervalo')
        found[day] = row
    if not found: raise ValueError('Sin filas verificables; consulta pendiente')
    missing = [x.isoformat() for x, _ in spans(start,end,1) if x not in found]
    return found, missing

POR_PAGINA = 365  # la opcion mas larga que ofrece la propia web

def leer_tramo(texto):
    """'Mostrando 351 a 365 de 365 registros' -> (351, 365, 365)."""
    m=re.search(r'([\d.]+)\s+a\s+([\d.]+)\s+de\s+([\d.]+)\s+registros', texto or '')
    return tuple(int(x.replace('.','')) for x in m.groups()) if m else None

def esperar_tramo(panel, desde, por_pagina=None, segundos=60):
    """Espera a que la tabla muestre el tramo que empieza en `desde`. Cada pagina se pide a SIAR."""
    limite=time.monotonic()+segundos; visto=None
    while time.monotonic()<limite:
        info=panel.locator('.dt-info')
        visto=leer_tramo(info.first.text_content(timeout=5000)) if info.count() else None
        if visto and visto[2]>0:
            inicio,hasta,total=visto
            completo=por_pagina is None or hasta==min(total,desde+por_pagina-1)
            if inicio==desde and completo and panel.locator('table tbody tr').count()==hasta-desde+1: return hasta,total
        panel.page.wait_for_timeout(250)
    if visto and visto[2]==0: raise ValueError('SIAR no devuelve registros')
    raise ValueError('La tabla no llega al registro '+str(desde))

def retrieve(page, station, start, end):
    page.goto(URL, wait_until='domcontentloaded', timeout=60000)
    page.get_by_role('link',name='Seleccionar estaciones *').click()
    page.get_by_role('textbox',name='Seleccionar por nombre corto').fill(station)
    page.get_by_role('button',name=re.compile(r'Buscar estaci')).click()
    page.locator('p.text-resultado').filter(has_text=re.compile(r'^(?:Inactiva\s+)?'+re.escape(station)+r'\s+-')).wait_for(timeout=30000)
    page.get_by_role('button',name=re.compile(r'Incluir selecci')).click()
    page.get_by_role('textbox',name='Fecha inicial *').fill(start.isoformat())
    page.get_by_role('textbox',name='Fecha final *').fill(end.isoformat())
    page.get_by_role('button',name='Realizar consulta').click()
    panel=page.get_by_role('tabpanel',name=re.compile(r'^'+re.escape(station)+r'\s+-'))
    panel.wait_for(timeout=60000)
    hasta,total=esperar_tramo(panel,1)
    if hasta<total:
        panel.locator('select.dt-input').select_option(str(POR_PAGINA))
        hasta,total=esperar_tramo(panel,1,POR_PAGINA)
    headers=[x.text_content().strip() for x in panel.locator('table thead th').all()]
    rows=[]
    while True:
        rows.extend(panel.locator('table tbody tr').evaluate_all("els => els.map(tr => Array.from(tr.querySelectorAll('td'), td => td.textContent.trim()))"))
        if len(rows)!=hasta: raise ValueError('Filas leidas distintas de las que anuncia la web')
        if hasta>=total: break
        panel.locator('button.dt-paging-button.next').click()
        hasta,total=esperar_tramo(panel,hasta+1,POR_PAGINA)
    validate(headers, rows, start, end)
    return headers, rows

def save_block(db, station, start, end, headers, rows):
    found, missing = validate(headers, rows, start, end)
    content=json.dumps({'headers':headers,'rows':rows}, ensure_ascii=False, separators=(',',':'))
    digest=hashlib.sha256(content.encode('utf-8')).hexdigest()
    with db:
        db.execute('INSERT INTO blocks VALUES (?,?,?,?,?,?,?)', (station,start.isoformat(),end.isoformat(),datetime.now(timezone.utc).isoformat(),digest,content,json.dumps(missing)))
    return len(found),len(missing)

def export(db, output, station):
    blocks=db.execute('SELECT data FROM blocks WHERE station=? ORDER BY start', (station,)).fetchall()
    if not blocks: return
    headers=None; allrows={}
    for (raw,) in blocks:
        data=json.loads(raw)
        if headers is None: headers=data['headers']
        if headers != data['headers']: raise ValueError('Cabeceras diferentes entre intervalos')
        for row in data['rows']:
            key=datetime.strptime(row[0],'%d/%m/%Y').date().isoformat()
            if key in allrows and allrows[key] != row: raise ValueError('Conflicto entre intervalos')
            allrows[key]=row
    path=output / (station+'_web.csv'); temp=output / (station+'_web.csv.tmp')
    with temp.open('w',encoding='utf-8',newline='') as out:
        writer=csv.writer(out); writer.writerow(['Estacion']+headers)
        writer.writerows([[station]+allrows[k] for k in sorted(allrows)])
    temp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--station',required=True);p.add_argument('--start',type=date.fromisoformat,required=True);p.add_argument('--end',type=date.fromisoformat,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--days',type=int,default=31);p.add_argument('--pause',type=int,default=10);p.add_argument('--max-blocks',type=int,default=1)
    a=p.parse_args(); station=a.station.upper(); output=a.output.resolve()
    if not re.fullmatch(r'[A-Z]{1,2}\d{2,3}',station) or a.start>a.end or not 1<=a.days<=366 or a.pause<10 or a.max_blocks<1: p.error('argumentos no v�lidos')
    if any(output==Path(x) or output.is_relative_to(Path(x)) for x in ['/home/josep/siar-sync-v3','/home/josep/siar-sync-v3-data','/home/josep/siar-auditoria-web-input','/home/josep/siar-auditoria-web-results']): p.error('salida protegida')
    output.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(output/'progreso.sqlite') as db:
        db.execute('CREATE TABLE IF NOT EXISTS blocks (station TEXT,start TEXT,end TEXT,captured TEXT,sha256 TEXT,data TEXT,missing TEXT, PRIMARY KEY(station,start,end))')
        # Rebuild the derived CSV if a previous run stopped after its DB commit.
        export(db,output,station)
        done=0
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True)
            try:
                for start,end in spans(a.start,a.end,a.days):
                    if db.execute('SELECT 1 FROM blocks WHERE station=? AND start=? AND end=?',(station,start.isoformat(),end.isoformat())).fetchone(): continue
                    if done>=a.max_blocks: break
                    page=browser.new_page()
                    try:
                        headers,rows=retrieve(page,station,start,end)
                        count,missing=save_block(db,station,start,end,headers,rows)
                        export(db,output,station)
                        print(json.dumps({'station':station,'start':start.isoformat(),'end':end.isoformat(),'rows':count,'pending_dates':missing}),flush=True)
                    finally: page.close()
                    done+=1; time.sleep(a.pause)
            finally: browser.close()

if __name__=='__main__': main()

