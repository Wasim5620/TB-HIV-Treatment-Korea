"""Single-worker audit of five-mean first-onset models, using the published 11-compartment release.
Run with python -B tradeoff.py [path/to/release]. Outputs remain beside this script.
"""
from pathlib import Path
import os,sys,tempfile,shutil,hashlib,json,math
from dataclasses import replace
from types import SimpleNamespace
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=(Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parents[1]/'BioRelease').resolve()
# Two conventional +/-20% settings, the literature value, and a finer grid near the screening candidate.
GRID=(.0014,.00175,.0021,.0022,.0023,.00235,.0024,.00245,.0025,.00255,.0026)
OUT=HERE/'Results'
OUT.mkdir(exist_ok=True)
work=tempfile.TemporaryDirectory(dir=HERE)
dst=Path(work.name)
os.environ['NUMBA_CACHE_DIR']=str(dst/'cache')
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy import __version__ as sv
from numba import __version__ as nv
for filename in ['study.py','model.py','calibration.py']:
    shutil.copyfile(ROOT/'Functions/Model11'/filename,dst/filename)
shutil.copytree(ROOT/'Data/Model11',dst/'Data')
# Add one passive event counter for the integrated TB force in a temporary copy, using
# the same quadrature as the existing ODE. No rate, state, equation, or fit target is changed.
p=dst/'model.py'
s=p.read_text(encoding='utf8')
for before,after in [("'resolved_entries')","'resolved_entries','integrated_TB_force')"),
                     ('rd,success])','rd,success,tf])')]:
    assert s.count(before)==1
    s=s.replace(before,after)
p.write_text(s,encoding='utf8')
sys.path.insert(0,str(dst))
import study as a
from model import ET,LT,NEG
assert a.REPORT_NAMES.index('integrated_TB_force')==27
steady=a.BASE.end/(a.BASE.end+a.BASE.start)
settings=[('six_reference',.00175,False)]+[('five_%04d'%round(v*1e6),v,True) for v in GRID]
# Observed rates are derived from public aggregate events and exposure, without access to individual data.
table=pd.read_csv(ROOT/'Data/Robustness/comparators.csv').set_index('metric').value
neg=table['screen_negative_exposure']/table['screen_negative_people']
pos=table['screen_positive_exposure']/table['screen_positive_people']
target=np.array([table[f'screen_{g}_events']/table[f'screen_{g}_exposure'] for g in ['negative','positive']])*1e5

def screen(c,z,e,x,n,begin=6.0):
    """Reconstruct the January 2017 proxy cohorts from fitted history only."""
    q0=int(begin)
    q=(x[q0,ET,NEG]/x[q0,[ET,LT],NEG].sum())
    # Rows represent susceptible, recent, latent, cumulative cases, time at risk.
    cohort=np.array([[1.,0.],[0.,q],[0.,1.-q],[0.,0.],[0.,0.]])
    mu=a.series(n)[1]
    t=begin
    first=begin+30./365.25
    stop=[first,first+neg,first+pos]
    assert stop[-1]<=n
    vals=[]
    w=1./c.recent_years
    for j,end in enumerate(stop):
        while t<end-1e-10:
            i=int(t+1.e-9)
            h=min(1./12,end-t,i+1-t)
            force=e[i,27]
            m=mu[i]
            r=c.r0*math.exp(-z[5]*(t+.5*h))
            Q=np.array([[-force-m,0,0,0,0],[force,-w-m,0,0,0],[0,(1-c.early)*w,-r-m,0,0],
                        [0,c.early*w,r,0,0],[1.,1.,1.,0,0]])
            cohort=expm(Q*h)@cohort
            t+=h
        if j==0:cohort[3:]=0.
        else:vals.append(1e5*cohort[3,j-1]/cohort[4,j-1])
    vals=np.asarray(vals)
    return dict(negative=vals[0],untreated_positive=vals[1],
                screen_score=np.sqrt(np.mean(np.log(vals/target)**2)),
                infection_risk_2017_pct=-100*np.expm1(-e[6,27]))

def fit(r,five,n):
    args={'initial_untreated_tb_fraction':steady} if five else None
    return a.fit_eras(replace(a.BASE,r0=r),n=n,fix=args)

def predict(c,z,x,n,k):
    y,xx,_=a.forward(c,z,x[-1],n=n,years=k)
    return y[:,:2]

def scores(v,obs,scale):
    err=(v-obs)
    return dict(loss=np.mean((err/scale)**2),err_tb=err[0],err_hiv=err[1],
                err_tb_scaled=err[0]/scale[0],err_hiv_scaled=err[1]/scale[1])

def one_setting(label,r,five):
    rows=[]
    forecasts=[]
    for n in [15,11,9,10,12,13,14]:
        c,f,z,e,x=fit(r,five,n)
        assert f['parameter_count']==(7 if five else 8)
        assert f['converged']
        if five:assert z[1]==steady
        row=dict(setting=label,means=5 if five else 6,r0=r,**f)
        if n>=11:row.update(screen(c,z,e,x,n))
        if n==15:
            pair=a.paired(c,z,x[-1])
            row.update(a.comparison(*pair))
            assert abs(row['early']+row['late']-row['extra'])<1e-6
            print(label,'fit, excess, screens',*[round(row[k],5) for k in ['fit_pct','extra','negative','untreated_positive']],flush=True)
        else:
            for design,h in [('rolling',1)]+([('fixed_2021',4)] if n==11 else []):
                preds=predict(c,z,x,n,h)
                scale=a.OBS[:n].mean(axis=0)
                for offset,v in enumerate(preds):
                    obs=a.OBS[n+offset]
                    forecasts.append(dict(setting=label,means=5 if five else 6,r0=r,
                        design=design,train_end=a.Y[n-1],target_year=a.Y[n+offset],tb=v[0],hiv=v[1],
                        actual_tb=obs[0],actual_hiv=obs[1],**scores(v,obs,scale)))
        rows.append(row)
    return rows,forecasts

def summarize(rows,fc):
    history=pd.DataFrame(rows)
    pred=pd.DataFrame(fc)
    full=history.loc[history.train_end==2025].set_index('setting')
    prev=history.loc[history.train_end==2021].set_index('setting')
    result=full[['means','r0','fit_pct','objective','beta_T','initial_untreated_tb_fraction','reactivation_decay','extra','ART_extra','early','late','negative','untreated_positive','screen_score','infection_risk_2017_pct','A30','B30','A35','B35']].copy()
    result=result.join(prev[['fit_pct','objective','negative','untreated_positive','screen_score']].add_suffix('_2021'))
    for mode,year,key in [('rolling',2020,'rolling6'),('rolling',2022,'rolling4'),('rolling',2025,'rolling1'),('fixed_2021',2022,'fixed4')]:
        q=pred[(pred.design==mode)&(pred.target_year>=year)].copy()
        result[key+'_pct']=100*np.sqrt(q.groupby('setting').loss.mean())
        for name in ('tb','hiv'):
            result[key+'_'+name+'_pct']=100*np.sqrt((q['err_'+name+'_scaled']**2).groupby(q.setting).mean())
    history.to_csv(OUT/'fits.csv',index=False)
    pred.to_csv(OUT/'predictions.csv',index=False)
    result.to_csv(OUT/'comparison.csv')
    return result

def run():
    rows=[];fc=[]
    for args in settings:
        a1,a2=one_setting(*args)
        rows+=a1;fc+=a2
        result=summarize(rows,fc)
        print(args[0], 'rolling score', result.iloc[-1].rolling6_pct,flush=True)
    ref=pd.read_csv(ROOT/'Results/Model11/assumptions.csv').set_index('test')
    for lab,old in [('six_reference','reference'),('five_1750','five')]:
        np.testing.assert_allclose(result.loc[lab,['extra','beta_T','fit_pct','rolling6_pct']].to_numpy(float),
             ref.loc[old,['extra','beta_T','fit_pct','rolling_pct']].to_numpy(float),atol=5.e-5,rtol=2.e-6)
    q=pd.read_csv(ROOT/'Results/Assessment/screening_check.csv')
    check=q[(q.test=='original')&(q.screen_year==2017)&(q.exclude_days==30)].iloc[0]
    np.testing.assert_allclose(result.loc['six_reference',['negative','untreated_positive']].to_numpy(float),
         check[['negative','untreated_positive']].to_numpy(float),atol=.001,rtol=0.)
    print('All reference checks passed.',flush=True)
    return result

if __name__=='__main__':
    result=run()
    work.cleanup()
