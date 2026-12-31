"""Réplica independiente; no importa módulos de Capitulo-2. Python >=3.11."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn

KEY = ['station_code','date']
PM = 'ET0_PM_FAO56_V1'
ST = ['IB01','IB02','IB03','IB04','IB05','IB06','IB08','IB10','IB11']
LIMIT = pd.Timestamp('2026-10-31')
FEATURES = ['et0_om_mm','tmax_c','tmin_c','shortwave_sum_mj_m2','wind10_mean_ms','wind10_max_ms','rh_mean_pct','rh_max_pct','rh_min_pct','sin','cos','ra','altitude_m']
GRID = list(itertools.product([.03,.1],[15,31]))
P32 = 'studies/03_2_loso_openmeteo_ml/results/predictions_test.csv.gz'
P35 = 'studies/03_5_confirmacion_2026/results/predictions_2026.csv.gz'
USED = set()

def read(root, rel, **kw):
    USED.add(rel)
    x = pd.read_csv(root / rel, **kw)
    if 'date' in x:
        x['date'] = pd.to_datetime(x.date)
        x = x.loc[x.date <= LIMIT].copy()
    return x

def data(root):
    refs = pd.concat([read(root,f'data/reference/reference_{p}.csv') for p in ('2004_2019','2020_2025','2026')],ignore_index=True)
    refs = refs[refs.station_code.isin(ST)].copy()
    om = read(root,'data/processed/openmeteo_archive.csv')
    stations = read(root,'config/stations.csv').set_index('station_code').loc[ST]
    df = refs.merge(om,on=KEY,validate='1:1').sort_values(['date','station_code']).reset_index(drop=True)
    day = df.date.dt.dayofyear.to_numpy()
    lat = np.deg2rad(df.station_code.map(stations.latitude_deg).to_numpy())
    angle = 2*np.pi*day/365
    decl = .409*np.sin(angle-1.39)
    sunset = np.arccos(np.clip(-np.tan(lat)*np.tan(decl),-1,1))
    df['ra'] = np.maximum(0,(24*60/np.pi)*.082*(1+.033*np.cos(angle))*(sunset*np.sin(lat)*np.sin(decl)+np.cos(lat)*np.cos(decl)*np.sin(sunset)))
    df['sin'],df['cos'] = np.sin(2*np.pi*day/365.25),np.cos(2*np.pi*day/365.25)
    df['altitude_m'] = df.station_code.map(stations.altitude_m).astype(float)
    good = np.isfinite(df[PM]) & (df[PM]>=0)
    dev = df.loc[good & df.date.between('2004-01-01','2019-12-31') & np.isfinite(df[FEATURES]).all(axis=1)].copy()
    cohort = read(root,'data/v2/et0_v2_annual_2020_2025.csv').rename(columns={'station_id':'station_code'})
    test = df.merge(cohort.loc[cohort.common_core==1,KEY],on=KEY,validate='1:1')
    inputs = read(root,'data/reference/siar_inputs_2026.csv')
    valid = inputs.loc[np.isfinite(inputs[['TempMax','TempMin','HumedadMedia','Radiacion']]).all(axis=1),KEY]
    new = df.loc[good & df.date.between('2026-01-01',LIMIT)&df.quality_status.isin(['PASS','WARN'])].merge(valid,on=KEY,validate='1:1')
    assert (len(test),len(new)) == (19251,2664)
    assert np.isfinite(pd.concat([test,new])[FEATURES]).all().all()
    return refs,stations,dev,pd.concat([test,new],ignore_index=True)

def baseline(refs,st,dev,test):
    # Distancia geodésica y observaciones de TODAS las estaciones vecinas, no solo cohorte común.
    coords = np.radians(st[['latitude_deg','longitude_deg_derived']].to_numpy())
    dlat = coords[:,None,0]-coords[None,:,0]; dlon = coords[:,None,1]-coords[None,:,1]
    a = np.sin(dlat/2)**2+np.cos(coords[:,None,0])*np.cos(coords[None,:,0])*np.sin(dlon/2)**2
    dist = 6371*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
    np.fill_diagonal(dist,np.inf)
    pool = refs.pivot(index='date',columns='station_code',values=PM).reindex(columns=ST)
    pool = pool.where(np.isfinite(pool)&(pool>=0))
    x = test[KEY+[PM,'et0_om_mm']].rename(columns={PM:'pm','et0_om_mm':'OM'}).copy()
    x['IDW'] = np.nan; x['NEAR']=np.nan; x['AHC']=np.nan
    coeff = dev.assign(month=dev.date.dt.month,xy=dev.et0_om_mm*dev[PM],xx=dev.et0_om_mm**2).groupby(['station_code','month'])[['xy','xx']].sum()
    coeff = (coeff.xy/coeff.xx).unstack(0)
    for i,s in enumerate(ST):
        sel = x.station_code==s
        p = pool.reindex(x.loc[sel,'date']).to_numpy(copy=True); p[:,i]=np.nan
        ok = np.isfinite(p); w = 1/dist[i]**2
        x.loc[sel,'IDW'] = np.nansum(p*w,axis=1)/(ok@w)
        ordered = p[:,np.argsort(dist[i])]; x.loc[sel,'NEAR'] = ordered[np.arange(len(p)),np.argmax(np.isfinite(ordered),axis=1)]
        x.loc[sel,'AHC'] = x.loc[sel,'OM'].to_numpy()*coeff.drop(columns=s).mean(axis=1).loc[x.loc[sel,'date'].dt.month].to_numpy()
    assert np.isfinite(x[['IDW','NEAR','AHC']]).all().all()
    return x

def add_mixes(x):
    x=x.copy()
    for name,col in [('MEDIA','HGB'),('MIX_AHC','AHC'),('MIX_CRUDO','OM')]: x[name]=(x[col]+x.IDW)/2
    return x

def saved(root,base):
    out=[]; check=[]
    for path,mp in [(P32,{'S0|HGB':'HGB','PM_IDW_estaciones_entrenamiento_mismo_dia':'IDW_guardada'}),(P35,{'HGB-S0':'HGB','PM_IDW_mismo_dia':'IDW_guardada'})]:
        p=read(root,path); p=p[p.scheme=='F1_loso'].copy()
        if 'en_cohorte' in p: p=p[p.en_cohorte]
        p=p.rename(columns={**mp,'pm':'pm_guardada','OM_crudo':'OM_guardada','OM_AHC_mensual_medio_entrenamiento':'AHC_guardada','PM_estacion_mas_cercana_mismo_dia':'NEAR_guardada'})
        cols=['HGB','pm','OM','IDW','AHC','NEAR']; use=['HGB']+[c+'_guardada' for c in cols[1:]]
        x=base.merge(p[KEY+use],on=KEY,validate='1:1')
        assert len(x)==len(p)
        for c in cols[1:]: check.append({'periodo':str(x.date.dt.year.min()),'variable':c,'max_abs_diff':float((x[c]-x[c+'_guardada']).abs().max())})
        out.append(x[KEY+cols])
    return add_mixes(pd.concat(out,ignore_index=True)),pd.DataFrame(check)

def groups(x):
    return [('2020-2025',x[x.date.dt.year<2026]),('2026',x[x.date.dt.year==2026])]

def weekly(x, cols):
    monday=x.date-pd.to_timedelta(x.date.dt.weekday,unit='D')
    g=x.assign(monday=monday).groupby(['station_code','monday'])
    totals=g[cols+['pm']].sum().loc[g.size()==7].reset_index()
    return totals

def metrics(x):
    rows=[]; cols=['HGB','IDW','MEDIA','OM','AHC','NEAR','MIX_AHC','MIX_CRUDO']
    for period,d in groups(x):
        w=weekly(d,cols); summer=w[(w.monday+pd.Timedelta(days=3)).dt.month.between(4,9)]
        for c in cols:
            e=d[c]-d.pm; ew=w[c]-w.pm; es=summer[c]-summer.pm
            rows.append(dict(periodo=period,metodo=c,n=len(d),rmse=np.sqrt(np.mean(e**2)),bias=e.mean(),n_semanas=len(w),mae_semanal_pct=100*ew.abs().mean()/w.pm.mean(),bias_semanal_pct=100*ew.mean()/w.pm.mean(),n_abr_sep=len(summer),mae_abr_sep_pct=100*es.abs().mean()/summer.pm.mean(),mae_abr_sep_mm=es.abs().mean()))
    return pd.DataFrame(rows)

def contrast(d,a,b,period):
    v=d.assign(ea=(d[a]-d.pm)**2,eb=(d[b]-d.pm)**2,block=d.date.dt.year if period=='2020-2025' else d.date.dt.month,n=1)
    z=v.groupby(['station_code','block'])[['ea','eb','n']].sum().to_numpy()
    def delta(s): return np.sqrt(s[...,0]/s[...,2])-np.sqrt(s[...,1]/s[...,2])
    point=delta(z.sum(axis=0))
    gen=np.random.default_rng(20261126); draws=gen.integers(len(z),size=(2000,len(z)))
    lo,hi=np.quantile(delta(z[draws].sum(axis=1)),[.025,.975])
    by=v.groupby('station_code')[['ea','eb','n']].sum().to_numpy(); leave=delta(by.sum(axis=0)-by)
    se=np.sqrt((len(by)-1)/len(by)*np.sum((leave-leave.mean())**2))
    half=t.ppf(.975,len(by)-1)*se; half90=t.ppf(.95,len(by)-1)*se
    return dict(delta=point,block_lo=lo,block_hi=hi,jack_lo=point-half,jack_hi=point+half,jack90_lo=point-half90,jack90_hi=point+half90,wins=int((delta(by)<0).sum()),n_blocks=len(z))

def contrasts(x):
    rows=[]
    for period,d in groups(x):
        for a,b,n in [('HGB','AHC','H1' if period=='2020-2025' else 'H1 exploratorio'),('HGB','NEAR','H2' if period=='2020-2025' else 'H2 exploratorio'),('MEDIA','HGB','C1' if period=='2026' else 'MEDIA-HGB'),('MEDIA','IDW','C2' if period=='2026' else 'MEDIA-IDW'),('MIX_AHC','MEDIA','MIX_AHC-MEDIA'),('MIX_AHC','IDW','MIX_AHC-IDW'),('MIX_CRUDO','MEDIA','MIX_CRUDO-MEDIA'),('MIX_CRUDO','IDW','MIX_CRUDO-IDW'),('MIX_CRUDO','MIX_AHC','MIX_CRUDO-MIX_AHC')]:
            rows.append(dict(periodo=period,contraste=n,**contrast(d,a,b,period)))
    return pd.DataFrame(rows)

# Cada par de estaciones excluidas comparte el ajuste interior; se puntúan las dos separadamente.
D=E=None

def init(dev,test):
    global D,E
    D=(dev[FEATURES].to_numpy(),dev[PM].to_numpy(),dev.station_code.to_numpy())
    E=(test[FEATURES].to_numpy(),test.station_code.to_numpy())

def model(lr,leaf,seed):
    return HistGradientBoostingRegressor(learning_rate=lr,max_leaf_nodes=leaf,max_iter=500,early_stopping=False,random_state=seed)

def cv_task(job):
    s,u,lr,leaf=job; X,y,g=D; tr=(g!=s)&(g!=u)
    m=model(lr,leaf,0).fit(X[tr],y[tr]); score=[]
    for v in (s,u):
        va=g==v; score.append(np.sqrt(np.mean((m.predict(X[va])-y[va])**2)))
    return s,u,lr,leaf,*score

def final_task(job):
    s,lr,leaf,seed=job; X,y,g=D; Xt,gt=E; tr=g!=s; te=gt==s
    p=model(lr,leaf,seed).fit(X[tr],y[tr]).predict(Xt[te]); return s,seed,int(tr.sum()),int((p<0).sum()),np.maximum(p,0)

def training(dev,test,base,original,out,workers):
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(dev,test)) as pool:
        jobs=[(s,u,lr,leaf) for s,u in itertools.combinations(ST,2) for lr,leaf in GRID]
        cv=[]
        for s,u,lr,leaf,rs,ru in pool.map(cv_task,jobs):
            cv.extend([(s,u,lr,leaf,ru),(u,s,lr,leaf,rs)])
        c=pd.DataFrame(cv,columns=['outer','inner','lr','leaf','rmse']); c.to_csv(out/'cv.csv',index=False)
        scores=c.groupby(['outer','lr','leaf']).rmse.mean(); chosen={s:next(p for p in GRID if scores.loc[(s,*p)] <= min(scores.loc[(s,*q)] for q in GRID)+1e-12) for s in ST}
        print('CV terminada',chosen,flush=True)
        preds={seed:np.full(len(test),np.nan) for seed in range(20)}; log=[]
        for s,seed,n,neg,p in pool.map(final_task,[(s,*chosen[s],seed) for seed in range(20) for s in ST]):
            preds[seed][test.station_code==s]=p; log.append(dict(station=s,seed=seed,n_train=n,clipped=neg,lr=chosen[s][0],leaf=chosen[s][1]))
            if len(log)%9==0: print('Semillas completas',len(log)//9,flush=True)
        pd.DataFrame(log).to_csv(out/'fits.csv',index=False)
    original=base[KEY].merge(original[KEY+['HGB']],on=KEY,validate='1:1').HGB.to_numpy()
    m=[]; ci=[]
    for seed,p in preds.items():
        assert np.isfinite(p).all(); a=add_mixes(base.assign(HGB=p)); mt=metrics(a); m.append(mt.assign(seed=seed)); ci.append(contrasts(a).assign(seed=seed))
    pd.concat(m).to_csv(out/'seed_metrics.csv',index=False); pd.concat(ci).to_csv(out/'seed_contrasts.csv',index=False)
    comparison=base[KEY].assign(saved=original,seed0=preds[0],max_seed_diff=np.max(np.abs(np.stack(list(preds.values()))-preds[0]),axis=0))
    comparison.assign(periodo=np.where(comparison.date.dt.year<2026,'2020-2025','2026')).groupby(['periodo','station_code']).agg(n=('saved','size'),max_seed_diff=('max_seed_diff','max'),max_saved_diff=('saved',lambda q: np.max(np.abs(q-comparison.loc[q.index,'seed0'])))).to_csv(out/'prediction_comparison.csv')

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('out',type=Path); p.add_argument('--train',action='store_true'); p.add_argument('--workers',type=int,default=8); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    cfg_path='config/thresholds_v3.json'; USED.add(cfg_path); cfg=json.loads((a.root/cfg_path).read_text()); assert cfg['protocol']['folds']['F1_loso']==ST; assert GRID==list(itertools.product(cfg['models']['HGB_primario']['learning_rate'],cfg['models']['HGB_primario']['max_leaf_nodes'])); assert cfg['models']['HGB_primario']['max_iter']==500 and not cfg['models']['HGB_primario']['early_stopping'];
    refs,st,dev,test=data(a.root); base=baseline(refs,st,dev,test); x,check=saved(a.root,base)
    metrics(x).to_csv(a.out/'metrics.csv',index=False); contrasts(x).to_csv(a.out/'contrasts.csv',index=False); check.to_csv(a.out/'baseline_check.csv',index=False)
    (a.out/'manifest.json').write_text(json.dumps({'python':os.sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'n_dev':len(dev),'inputs_sha256':{f:hashlib.sha256((a.root/f).read_bytes()).hexdigest() for f in sorted(USED)}},indent=2))
    print('Parte A terminada',flush=True)
    if a.train: training(dev,test,base,x,a.out,a.workers)

if __name__=='__main__': main()
