"""Recoleccion web reanudable en copia aislada, sin API ni SIAR Sync."""
import json, sqlite3, sys, time, traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from playwright.sync_api import sync_playwright
from siar_web_descarga import retrieve, save_block
from extremadura_noche import normalize, export
ROOT=Path('/home/josep/siar-web-extremadura-anual-20261130')
START=date(2000,1,1); OLD_END=date(2026,11,26); CUTOFF=date(2024,7,12)

def ranges_backward(end,first,days):
 while end>=first:
  begin=max(first,end-timedelta(days=days-1))
  yield begin,end
  end=begin-timedelta(days=1)

def initialize(db,codes):
 db.execute('CREATE TABLE IF NOT EXISTS web_tasks (station TEXT,start TEXT,end TEXT,priority INTEGER,status TEXT,attempts INTEGER DEFAULT 0,error TEXT,PRIMARY KEY(station,start,end))')
 for station in codes:
  for a,b in ranges_backward(CUTOFF-timedelta(days=1),START,366):
   db.execute('INSERT OR IGNORE INTO web_tasks(station,start,end,priority,status) VALUES (?,?,?,?,?)',(station,a.isoformat(),b.isoformat(),0,'PENDING'))
  for a,b in ranges_backward(OLD_END,CUTOFF,31):
   key=(station,a.isoformat(),b.isoformat())
   exists=db.execute('SELECT 1 FROM blocks WHERE station=? AND start=? AND end=?',key).fetchone()
   if not exists: db.execute('INSERT OR IGNORE INTO web_tasks(station,start,end,priority,status) VALUES (?,?,?,?,?)',(*key,1,'PENDING'))
 db.commit()

def run_task(db,browser,station,start,end):
 a=date.fromisoformat(start); b=date.fromisoformat(end); key=(station,start,end)
 if db.execute('SELECT 1 FROM blocks WHERE station=? AND start=? AND end=?',key).fetchone():
  export(db,ROOT,station)
  with db:
   db.execute('DELETE FROM failures WHERE station=? AND start=? AND end=?',key)
   db.execute('UPDATE web_tasks SET status=?,error=NULL WHERE station=? AND start=? AND end=?',('DONE',*key))
  return
 page=browser.new_page()
 try:
  headers,rows=retrieve(page,station,a,b)
  norm=[normalize(station,headers,row) for row in rows]
  count,missing=save_block(db,station,a,b,headers,rows)
  empty={x[0] for x in norm if not any(x[1:-1])}
  raw=db.execute('SELECT missing FROM blocks WHERE station=? AND start=? AND end=?',key).fetchone()[0]
  missing_days=sorted(set(json.loads(raw))|empty)
  with db:
   db.execute('UPDATE blocks SET missing=? WHERE station=? AND start=? AND end=?',(json.dumps(missing_days),*key))
   db.execute('DELETE FROM failures WHERE station=? AND start=? AND end=?',key)
  export(db,ROOT,station)
  with db: db.execute('UPDATE web_tasks SET status=?,error=NULL WHERE station=? AND start=? AND end=?',('DONE',*key))
  print(json.dumps({'event':'DONE','station':station,'start':start,'end':end,'rows':count,'pending_days':len(missing_days)},ensure_ascii=False),flush=True)
 finally: page.close()

def main():
 stations=json.loads((Path(__file__).parent/'extremadura_estaciones.json').read_text(encoding='utf-8'))['stations']
 codes=[x['code'] for x in stations]
 if len(codes)!=56 or len(set(codes))!=56: raise ValueError('catalogo incorrecto')
 with sqlite3.connect(ROOT/'progreso.sqlite') as db:
  initialize(db,codes)
  from limites_estaciones import load_limits, apply
  limits,unknown,conflicts=load_limits()
  with db: removed,clipped=apply(db,limits)
  print(json.dumps({'event':'LIMITES','stations':len(limits),'unknown':unknown,'conflicts':conflicts,'omitted':removed,'clipped':clipped}),flush=True)
  print(json.dumps({'event':'START','queued':db.execute("SELECT count(*) FROM web_tasks WHERE status='PENDING'").fetchone()[0],'time':datetime.now(timezone.utc).isoformat()}),flush=True)
  with sync_playwright() as pw:
   browser=pw.chromium.launch(headless=True)
   try:
    while True:
     task=db.execute("SELECT station,start,end,attempts FROM web_tasks WHERE status='PENDING' ORDER BY priority, end DESC,station LIMIT 1").fetchone()
     if not task: break
     station,start,end,attempts=task; key=(station,start,end)
     try: run_task(db,browser,station,start,end)
     except Exception as exc:
      if type(exc).__name__ == 'TargetClosedError': raise RuntimeError('Navegador cerrado; reanudar sin dividir') from exc
      message=type(exc).__name__+': '+str(exc)[:400]; a=date.fromisoformat(start); b=date.fromisoformat(end)
      attempts+=1
      with db:
       if (b-a).days+1>31:
        db.execute('UPDATE web_tasks SET status=?,attempts=?,error=? WHERE station=? AND start=? AND end=?',('SPLIT',attempts,message,*key))
        for x,y in ranges_backward(b,a,31): db.execute("INSERT INTO web_tasks(station,start,end,priority,status) VALUES (?,?,?,?,?) ON CONFLICT(station,start,end) DO UPDATE SET status='PENDING',attempts=0,error=NULL WHERE web_tasks.status='SUPERSEDED'",(station,x.isoformat(),y.isoformat(),2,'PENDING'))
        status='SPLIT'
       else:
        status='PENDING' if attempts<2 else 'FAILED'
        db.execute('UPDATE web_tasks SET status=?,attempts=?,error=? WHERE station=? AND start=? AND end=?',(status,attempts,message,*key))
      print(json.dumps({'event':status,'station':station,'start':start,'end':end,'attempt':attempts,'error':message},ensure_ascii=False),flush=True)
     time.sleep(15)
   finally: browser.close()
  counts=db.execute('SELECT status,count(*) FROM web_tasks GROUP BY status').fetchall()
  print(json.dumps({'event':'FINISHED','counts':counts,'time':datetime.now(timezone.utc).isoformat()}),flush=True)
if __name__=='__main__': main()
