"""Review the revised TB-HIV analyses in read-only copies.
Run through Functions/compare.py in an isolated tree. This script does not fit new parameters.
"""
from pathlib import Path
from dataclasses import replace
import sys,os,shutil,tempfile
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import pandas as pd
import numpy as np
from scipy.linalg import expm
out=Path(__file__).resolve().parent
rw=out.parent
source=rw/'Model11 robustness'
tmp=tempfile.TemporaryDirectory()
tree=Path(tmp.name)
os.environ['NUMBA_CACHE_DIR']=str(tree/'cache')
for script in source.glob('*.py'):shutil.copy2(script,tree/script.name)
for dirname in ('Data','Results'): shutil.copytree(source/dirname,tree/dirname)
sys.path.insert(0,str(tree))
import audit as a
a.main()
def read(n):return pd.read_csv(source/'Results'/(n+'.csv'))
fits=read('cases').set_index('test')
model=a.options()
def original_follow(c,z,e,x,group,begin):
    """Legacy midpoint and no exclusion, solely for the old_neg and old_pos diagnostics.
    Follow-up length is aggregate reported exposure divided by number screened.
    Starting time is measured in years from Jan 2011. No age, test error or waning.
    """
    mu=a.series(15)[1]
    stop=begin+(3208034.8/961206 if group=='S' else 328648.7/95630)
    t=begin
    if group=='S':cohort=np.array([1.,0.,0.,0.,0.])
    else:
        pool=x[int(t):int(t)+2,[a.ET,a.LT],a.NEG].mean(axis=0)
        r=pool[0]/pool.sum() if group=='EL' else 0.
        cohort=np.array([0.,r,1-r,0.,0.])
    while t<stop-1.e-10:
        i=int(t+1.e-9)
        dt=min(1./12,stop-t,i+1-t)
        f=e[i,27]; m=mu[i]; r=a.hazard(c,z,t+.5*dt)
        w=1/c.recent_years
        Q=np.array([[-f-m,0,0,0,0],[f,-w-m,0,0,0],[0,(1-c.early)*w,-r-m,0,0],
                [0,c.early*w,r,0,0],[1.,1.,1.,0,0]])
        cohort=expm(Q*dt)@cohort
        t+=dt
    return 1.e5*cohort[3]/cohort[4]

follow=a.cohort_rates
rows=[];states=[];prof=[]

for k,v in fits.iterrows():
    c=replace(model[k],mortality_d=(v.mu1,v.mu2,v.mu3))
    z=v[a.KEYS].to_numpy(float)
    e,x,y,b,raw=a.trajectory(c,z)
    for start in (6.,6.5,7.5):
        old=pd.Series({label:original_follow(c,z,e,x,label,start) for label in ('S','EL')})
        for lag in (0,30):
            comp=follow(c,z,e,x,start,lag)
            if lag==0:
                np.testing.assert_allclose(comp['negative'],old.S,atol=1.e-6)
                if start!=6:np.testing.assert_allclose(comp['untreated_positive'],old.EL,atol=1.e-6)
            if k in ('original','combined') and lag==30:
                check=follow(c,z,e,x,start,lag,48)
                for f in ('negative','untreated_positive','remote_only'): assert abs(check[f]-comp[f])<.01
            rows.append(dict(test=k,screen_year=2011+start,exclude_days=lag,old_neg=old.S,old_pos=old.EL,**comp))
    base=a.index(c,z,24)
    states.append(dict(test=k,fit_pct=v.fit_pct,rolling_pct=v.rolling_pct,extra=v.extra,
                  risk_2017_pct=100*v.infection2017,tb2035=base['TB'],hiv2035=base['HIV'],
                  ART_pct=100*v.ART_coverage_end,reactivation2035=base['activation']))
pd.DataFrame(states).to_csv(out/'structural_comparison.csv',index=False)
f=pd.DataFrame(rows);f.to_csv(out/'screening_check.csv',index=False)
print(f[(f.screen_year==2017)&(f.test.isin(['original','combined']))].round(5).to_string(index=False))
for name,path in [('revised',rw/'Model11 revised'),('combined',source)]:
    q=pd.read_csv(path/'Results/reactivation.csv')
    if name=='combined':cfg,_=a.reference()
    else:
        v=fits.loc['original'];cfg=replace(model['original'],mortality_d=(v.mu1,v.mu2,v.mu3))
    for _,v in q[q.in_support].iterrows():
        c=replace(cfg,r0=v.r0)
        z=v[a.KEYS].fillna(0.).to_numpy(float)
        e,x,ok=a.sim(c,z,a.series(15));assert ok
        a.validate(e,x,a.series(15)[0])
        val=a.comparison(*a.paired(c,z,x[-1]))['extra']
        np.testing.assert_allclose(val,v.extra,atol=.002,rtol=0)
        result=follow(c,z,e,x,6.,30)
        prof.append(dict(test=name,r0=v.r0,LR=v.LR,extra=v.extra,annual_risk_pct=-100*np.expm1(-e[6,27]),
                     tb2035=a.index(c,z,24)['TB'],**result))
prof=pd.DataFrame(prof);prof.to_csv(out/'supported_scenarios.csv',index=False)
print(prof.groupby('test')[['r0','extra','tb2035','negative','untreated_positive']].agg(['min','max']).to_string())
print('All checks passed.')
tmp.cleanup()
