"""Matched historical, rolling and intervention series for all seven calibrations.
Run from the project root using python -B Study/Pairwise/Forecast/series.py
"""
import os,sys,json
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'Model'
sys.path.insert(0,str(SRC))
from experiment import Problem,OBS,Y,OUT,project,replace,last,validate,np,pd
def get(path):return pd.read_csv(path)
pop=get(ROOT/'Model/data/resident_population.csv').set_index('year').iloc[:,0]
hp=(pop.loc[Y-1].values+pop.loc[Y].values)/2
bench=OBS[4,0]*1e5/hp[4]*np.array([.2,.1])
policies={'A':0.,'B':0.,'B1':.01,'B48':.4879517201153405,'B61':.6099396501441756}
baseline=get(OUT/'summary.csv').set_index(['states','trial'])
rolling=get(OUT/'predictions.csv')
boots=get(HERE.parent/'Bootstrap/bootstrap_all.csv')
bscheck=get(HERE.parent/'Bootstrap/checks.csv').set_index('model')
oldboots=get(OUT/'bootstrap_summary.csv').set_index(['states','trial'])
hist=get(ROOT/'Study/Fixed/Sensitivity/histories.csv')
old=get(ROOT/'Study/Condensed/Forecast/forecast.csv')
inputs=last(15)
assert len(boots)==2100 and boots.converged.all()
assert boots.groupby('replicate')['indices'].nunique().eq(1).all()
allseries={}
def trajectory(p,row):
    z=np.array([row[k] for k in p.keys])
    e,x,ok=p.simulate(z)
    assert ok
    validate(e,x,p.sim.births)
    v=z if p.s==10 else z[:-1]
    y={}
    for name,enrol in policies.items():
        f,w,r=project(replace(p.sim.inputs,art_tb_delayed=name[0]=='B'),v,x[-1],inputs,enrollment=enrol)
        y[name]=r.copy()
        y[name+'_tb']=f[:,0].copy()
        y[name+'_hiv']=f[:,1].copy()
    y['extra']=y['B_tb']-y['A_tb']
    vals=[y['A'][4],y['A'][9],y['B'][4],y['B'][9],y['extra'].sum(),y['A_tb'].sum(),y['B_tb'].sum()]
    target=[row[k] for k in ['A30','A35','B30','B35','extra','cum_A','cum_B']]
    np.testing.assert_allclose(vals,target,rtol=2.e-8,atol=1.e-6)
    return e.copy(),y
def quantify(v):
    a=np.quantile(v,[.025,.5,.975],axis=0)
    return dict(zip(['lo','median','hi'],a))
for m in ['10-free','10-stock','11-free','11-korea','12-free','12-korea','12-stock_korea']:
    s,t=m.split('-')
    s=int(s)
    p=Problem(s,t)
    row=baseline.loc[s,t]
    e,y=trajectory(p,row)
    h=hist[hist.model==m].sort_values('year').drop(columns='model').copy()
    np.testing.assert_array_equal(h.year,Y)
    np.testing.assert_allclose(h[['tb','hiv']].values,e[:,:2],rtol=1.e-8)
    np.testing.assert_allclose(h[['tb_obs','hiv_obs']].values,OBS)
    h['rate']=1e5*e[:,0]/hp
    h['observed_rate']=1e5*OBS[:,0]/hp
    g=rolling[(rolling.states==s)&(rolling.trial==t)].sort_values('target').copy()
    np.testing.assert_array_equal(g.target,np.arange(2020,2026))
    np.testing.assert_array_equal(g.origin,g.target-1)
    np.testing.assert_allclose(g[['obs_tb','obs_hiv']].values,OBS[-6:])
    np.testing.assert_allclose(100*np.sqrt(g.norm2.mean()),row.rolling_pct)
    np.testing.assert_allclose(100*np.sqrt(np.mean(((e[:,:2]-OBS)/OBS.mean(axis=0))**2)),row.fit_pct)
    f=g.rename(columns=dict(target='year',pred_tb='tb',pred_hiv='hiv',obs_tb='tb_obs',obs_hiv='hiv_obs'))[['year','tb','hiv','tb_obs','hiv_obs']].copy()
    f['rate']=1e5*f.tb/hp[-6:]
    f['observed_rate']=1e5*f.tb_obs/hp[-6:]
    if m=='12-korea':
        np.testing.assert_allclose(h.rate,old.fit[:15],rtol=1e-8)
        np.testing.assert_allclose(h.observed_rate,old.observed[:15],rtol=1e-8)
        for n,k in zip(policies,['A_none','B_none','B_example','B_minimum','B_higher']):
            np.testing.assert_allclose(y[n],old[k].values[-10:],rtol=1e-8)
    b=boots[boots.model==m].sort_values('replicate')
    assert len(b)==300
    draws=[trajectory(p,rec)[1] for rec in b.to_dict('records')]
    sims={k:np.array([d[k] for d in draws]) for k in y}
    output=dict(year=np.arange(2026,2036),**y)
    for k,v in sims.items():
        for label,val in quantify(v).items():output[k+'_'+label]=val
    forecast=pd.DataFrame(output)
    fields=['fit_pct','rolling_pct','tb_bias','tb_over','tb_fit_rmse','hiv_fit_rmse','tb_roll_rmse','hiv_roll_rmse','extra','cum_A','cum_B','A30','B30','A35','B35','R_T35','beta_T']
    summary={k:float(row[k]) for k in fields}
    summary.update(benchmark30=bench[0],benchmark35=bench[1],draws=len(draws))
    for name in policies:
        summary[name+'_both']=int(np.sum(np.all(sims[name][:,[4,9]]<=bench+1.e-7,axis=1)))
        for yr,i in [('30',4),('35',9)]:
            key=name+yr
            summary[key]=float(y[name][i])
            for label,value in quantify(sims[name][:,i]).items():
                summary[key+'_'+label]=value
    for n,v in [('beta_T',b.beta_T),('R_T35',b.R_T35),('extra',sims['extra'].sum(axis=1)),('cum_A',sims['A_tb'].sum(axis=1)),('cum_B',sims['B_tb'].sum(axis=1))]:
        for label,value in quantify(v).items():summary[n+'_'+label]=value
    for label in ('lo','hi'):
        np.testing.assert_allclose(summary['extra_'+label],bscheck.loc[m,'extra_'+label],rtol=1.e-7)
    if (s,t) in oldboots.index:
        for col in ['extra','A35','B35','R_T35','beta_T']:
            for label in ['lo','median','hi']:
                key=col+'_'+label
                np.testing.assert_allclose(summary[key],oldboots.loc[(s,t),key],rtol=1.e-7)
    if m=='12-korea':assert summary['B48_both']==133 and summary['B61_both']==175
    allseries[m]=dict(history=h.to_dict('records'),rolling=f.to_dict('records'),forecast=forecast.to_dict('records'),summary=summary)
    print(m,'verified',len(draws),'draws, excess',round(summary['extra'],2),'2035 under A',round(summary['A35'],3),flush=True)
(HERE/'series.json').write_text(json.dumps(allseries,indent=2,allow_nan=False),encoding='utf-8')
pd.DataFrame([dict(model=m,**d['summary']) for m,d in allseries.items()]).to_csv(HERE/'summary.csv',index=False)
for k in ['history','rolling','forecast']:
    pd.DataFrame([dict(model=m,**row) for m,d in allseries.items() for row in d[k]]).to_csv(HERE/(k+'.csv'),index=False)
print('Completed all seven matched series.',flush=True)
