import sys,sqlite3,json,time,os
import huecos_v3
from pathlib import Path
from datetime import date,datetime,timedelta,timezone
sys.path.insert(0,'/home/josep/siar-web-opt-ba206-20261201')
os.environ['PLAYWRIGHT_BROWSERS_PATH']='/home/josep/siar-auditoria-web-browsers'
from playwright.sync_api import sync_playwright
import extremadura_anual as annual
import extremadura_noche as canon
canon_original=canon.normalize
def normalize(station,headers,row):
 if len(headers)<20 or len(headers)!=len(row): raise ValueError('columnas incoherentes')
 values=canon_original(station,headers[:20],row[:20]); seen=set()
 for heading,value in zip(headers[20:],row[20:]):
  index=18 if heading.startswith('Tª S. 10 cm') else 19 if heading.startswith('Tª S. 30 cm') else None
  if index is not None:
   if index in seen: raise ValueError('columna de suelo duplicada')
   values[index]=canon.number(value);seen.add(index)
 return values
annual.normalize=normalize
canon.normalize=normalize

def run(root):
 root=Path(root); annual.ROOT=root
 cfg=json.loads((root/'config.json').read_text()); db=sqlite3.connect(root/'progreso.sqlite'); db.execute('pragma journal_mode=WAL')
 db.execute('CREATE TABLE IF NOT EXISTS blocks (station TEXT,start TEXT,end TEXT,captured TEXT,sha256 TEXT,data TEXT,missing TEXT,PRIMARY KEY(station,start,end))')
 db.execute('CREATE TABLE IF NOT EXISTS failures (station TEXT,start TEXT,end TEXT,attempted TEXT,error TEXT,PRIMARY KEY(station,start,end))')
 db.execute('CREATE TABLE IF NOT EXISTS web_tasks (station TEXT,start TEXT,end TEXT,priority INTEGER,status TEXT,attempts INTEGER DEFAULT 0,error TEXT,PRIMARY KEY(station,start,end))')
 if cfg['community']=='01':
  huecos_v3.plan(cfg,db,root)
 else:
  with db:
   for s in cfg['stations']:
    begin=max(date.fromisoformat(cfg['start']),date.fromisoformat(s['installed']))
    end=min(date.fromisoformat(cfg['end']),date.fromisoformat(s['closed']) if s['closed'] else date.fromisoformat(cfg['end']))
    for a,b in annual.ranges_backward(end,begin,366): db.execute('INSERT OR IGNORE INTO web_tasks(station,start,end,priority,status) VALUES(?,?,?,?,?)',(s['code'],a.isoformat(),b.isoformat(),0,'PENDING'))
 print('START',cfg['community'],flush=True)
 with sync_playwright() as pw:
  browser=pw.chromium.launch(headless=True)
  try:
   while not (root/'stop.request').exists():
    row=db.execute("SELECT station,start,end,attempts FROM web_tasks WHERE status='PENDING' ORDER BY priority,end DESC,station LIMIT 1").fetchone()
    if not row: break
    station,start,end,attempts=row; key=(station,start,end)
    if cfg['community']=='01' and huecos_v3.recheck(db,root,station,start,end):continue
    try: annual.run_task(db,browser,station,start,end)
    except Exception as exc:
     if type(exc).__name__=='TargetClosedError': raise
     a,b=date.fromisoformat(start),date.fromisoformat(end); attempts+=1; message=type(exc).__name__+': '+str(exc)[:400]
     with db:
      if (b-a).days+1>31:
       db.execute('UPDATE web_tasks SET status=?,attempts=?,error=? WHERE station=? AND start=? AND end=?',('SPLIT',attempts,message,*key))
       for x,y in annual.ranges_backward(b,a,31): db.execute("INSERT OR IGNORE INTO web_tasks(station,start,end,priority,status) VALUES (?,?,?,?,?)",(station,x.isoformat(),y.isoformat(),2,'PENDING'))
      else: db.execute('UPDATE web_tasks SET status=?,attempts=?,error=? WHERE station=? AND start=? AND end=?',('PENDING' if attempts<2 else 'FAILED',attempts,message,*key))
     print('ERROR',station,start,end,message,flush=True)
     for _ in range(15):
      if (root/'stop.request').exists(): break
      time.sleep(1)
  finally: browser.close()
 print('STOP' if (root/'stop.request').exists() else 'FINISHED',datetime.now(timezone.utc).isoformat(),flush=True)
 db.close()
if __name__=='__main__':
 root=Path(sys.argv[1])
 def state(status,error=''):
  temp=root/'estado.tmp';temp.write_text(json.dumps({'status':status,'error':error},ensure_ascii=False));os.replace(temp,root/'estado.json')
 state('RUNNING')
 try:
  run(root);state('STOPPED' if (root/'stop.request').exists() else 'FINISHED')
 except Exception as exc:
  state('ERROR',type(exc).__name__+': '+str(exc)[:400]);raise
