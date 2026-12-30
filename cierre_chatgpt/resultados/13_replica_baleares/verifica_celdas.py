"""Diagnóstico posterior: cotejo CV y semilla 0 con celdas originales sin redondear.
No se usan estos ficheros para seleccionar ni ajustar ningún modelo.
"""
import argparse
import gzip
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from replica import data, init, final_task, ST, GRID, KEY, LIMIT, np, pd

p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('out',type=Path); p.add_argument('--compare-predictions',action='store_true'); a=p.parse_args()
cv=pd.read_csv(a.out/'cv.csv').groupby(['outer','lr','leaf']).rmse.mean()
result=[]; chosen={}; source={}
for s in ST:
    original=json.load(gzip.open(a.root/f'studies/03_2_loso_openmeteo_ml/results/cells/F1_{s}__S0__HGB.json.gz'))
    pp=original['params']; ours=next(k for k in GRID if cv.loc[(s,*k)]<=cv.loc[s].min()+1e-12); chosen[s]=ours
    d=max(abs(cv.loc[(s,k['params']['learning_rate'],k['params']['max_leaf_nodes'])]-k['mean_rmse']) for k in original['cv'])
    result.append(dict(station=s,stored_lr=pp['learning_rate'],stored_leaf=pp['max_leaf_nodes'],our_lr=ours[0],our_leaf=ours[1],max_cv_diff=d,stored_cv=min(k['mean_rmse'] for k in original['cv']),our_cv=cv.loc[s].min()))
    if a.compare_predictions:
        f=pd.DataFrame({c:original[c] for c in KEY+['pred']}); n=json.load(gzip.open(a.root/f'studies/03_5_confirmacion_2026/results/cells/F1_{s}__HGB-S0.json.gz'))['pred_2026']; source[s]=pd.concat([f,pd.DataFrame(n)],ignore_index=True); source[s]['date']=pd.to_datetime(source[s].date); source[s]=source[s][source[s].date<=LIMIT]
pd.DataFrame(result).to_csv(a.out/'cv_comparison.csv',index=False)
if a.compare_predictions:
    _,_,dev,test=data(a.root); rows=[]
    with ProcessPoolExecutor(max_workers=8,initializer=init,initargs=(dev,test)) as pool:
        for s,seed,n,neg,pred in pool.map(final_task,[(s,*chosen[s],0) for s in ST]):
            x=test.loc[test.station_code==s,KEY].assign(replicated=pred).merge(source[s],on=KEY,validate='1:1'); assert len(x)==len(pred)
            for period,v in x.groupby(np.where(x.date.dt.year<2026,'2020-2025','2026')):
                rows.append(dict(periodo=period,station=s,n=len(v),max_abs_diff=float(np.max(np.abs(v.replicated-v.pred))),rmse_diff=float(np.sqrt(np.mean((v.replicated-v.pred)**2)))))
    pd.DataFrame(rows).to_csv(a.out/'unrounded_check.csv',index=False)
