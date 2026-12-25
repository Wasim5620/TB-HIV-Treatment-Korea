"""Exploratory moment calibration for steady-initialization Model 11.
The same screening program was used to motivate r0 = .00240.
This exploratory transfer is neither independent validation nor a joint likelihood.
"""
from pathlib import Path
import os,sys
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
sys.dont_write_bytecode=True
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np, pandas as pd
from scipy.optimize import brentq
from numba import njit
import study as a
import screening_flows as sf
from model import NEG,ET,LT
OUT=a.OUT
raw=pd.read_csv(a.ROOT/'Data'/'comparators.csv').set_index('metric').value
groups=['negative','positive']
events=np.array([raw['screen_'+g+'_events'] for g in groups])
exposure=np.array([raw['screen_'+g+'_exposure'] for g in groups])
yrs=exposure / np.array([raw['screen_'+g+'_people'] for g in groups])
target=1e5*events/exposure
bc,bz=a.reference()
@njit(cache=True)
def flow(v,force,r,mu,p,omega):
    sus,early,late,ev,time=v
    return np.array([-(force+mu)*sus,force*sus-(omega+mu)*early,omega*(1-p)*early-(r+mu)*late,p*omega*early+r*late,sus+early+late])
@njit(cache=True)
def rate(share,positive,exposure,at,force,mu,k,init,p,omega,discard,steps):
    v=np.array([1.-positive,positive*share,positive*(1-share),0.,0.])
    t=at
    lag=30./365.25
    for period in range(2):
        end=(at+lag if period==0 else at+exposure+(lag if discard else 0.))
        while t<end-1.e-10:
            i=int(t+1.e-10);dt=min(1./steps,end-t,i+1.-t)
            aa=force[i];b=mu[i];r=init*np.exp(-k*(t+dt/2))
            w=flow(v,aa,r,b,p,omega)
            x=flow(v+dt*w/2,aa,r,b,p,omega)
            y=flow(v+dt*x/2,aa,r,b,p,omega)
            z=flow(v+dt*y,aa,r,b,p,omega)
            v+=dt*(w+2*x+2*y+z)/6
            t+=dt
        if period==0:
            v[3]=0.
            if discard:v[4]=0.
    return 1.e5*v[3]/v[4]
def screen(c,z,at=6.,discard=False,steps=48):
    series=a.series(15)
    e,x,ok=sf.sim(c,z,series)
    assert ok
    i=int(at);f=at-i
    pool=(1-f)*x[i,[ET,LT],NEG]+f*x[i+1,[ET,LT],NEG]
    return np.array([rate(pool[0]/pool.sum(),float(g),yrs[g],at,e[:,27],series[1],z[5],c.r0,c.early,1/c.recent_years,discard,steps) for g in range(2)])
def match(obs,rates,at=6.,discard=False,what='ratio',verbose=False):
    records={}
    def metric(v):return {'ratio':v[1]/v[0],'negative':v[0],'positive':v[1]}[what]
    def solve(r):
        if r not in records:
            cfg=replace(bc,r0=r)
            p=a.Problem(cfg)
            start=bz.copy();start[0]=max(8.,bz[0]+1.e5*(bc.r0-r))
            init=np.vstack([start,bz,a.seeds()]) if verbose else [start,bz]
            f,z,e,x=p.fit(initial=init,y=obs)
            if not f['converged']:f,z,e,x=p.fit(y=obs)
            if not f['converged']:raise ArithmeticError('failed refit')
            scr=screen(cfg,z,at,discard)
            records[r]=(f,z,x[-1],scr,cfg)
        return np.log(metric(records[r][3])/metric(rates))
    left,right=.00185,.00272
    if solve(left)*solve(right)>0:left,right=.001,.00310
    if solve(left)*solve(right)>0:raise ValueError('cannot bracket')
    root=brentq(solve,left,right,xtol=1.e-10)
    f,z,xlast,scr,cfg=records[root]
    f.update(a.comparison(*a.paired(cfg,z,xlast)))
    f.update(r0=root,neg=scr[0],pos=scr[1],ratio=scr[1]/scr[0],target=metric(rates),moment=what,year=2011+at,drop_time=discard,n_eval=len(records))
    if verbose:
        f.update(LR=2*(f['objective']-pd.read_csv(OUT/'reactivation.csv').objective.min()))
        np.testing.assert_allclose(scr,screen(cfg,z,at,discard,96),atol=.002)
    return f,z
def run_rep(job):
    ix,obs,rates=job
    try:
        f,z=match(obs,rates)
        f['replicate']=ix
        return f
    except (ArithmeticError,ValueError) as err:
        return dict(replicate=ix,error=str(err),converged=False)
def main(n=300):
    np.testing.assert_allclose(screen(bc,bz,6.,True),[10.3976,130.965],atol=.012)
    test,center=match(a.OBS,target,verbose=True)
    records=[test]
    for what,at,discard in [('ratio',6.,True),('ratio',6.5,False),('ratio',7.5,False),('negative',6.,False),('positive',6.,False)]:
        records.append(match(a.OBS,target,at,discard,what,True)[0])
    df=pd.DataFrame(records)
    df.to_csv(OUT/'screening_anchors.csv',index=False)
    print(df[['moment','year','drop_time','r0','fit_pct','neg','pos','ratio','LR','extra']].to_string(index=False),flush=True)
    if not n:return
    c=replace(bc,r0=test['r0'])
    e,x,ok=a.Problem(c).simulate(center);assert ok
    pred=e[:,:2]
    sd=np.sqrt(pred+pred**2/np.array([test['phi_tb'],test['phi_hiv']]))
    resid=(a.OBS-pred)/sd;resid-=resid.mean(axis=0)
    idx=((np.random.default_rng(20261215).integers(0,15,(n,5,1))+np.arange(3))%15).reshape(n,15)
    rates=1.e5*np.random.default_rng(170416).poisson(events,(n,2))/exposure
    jobs=[(j,np.rint(pred+resid[ii]*sd),rates[j]) for j,ii in enumerate(idx)]
    records=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(run_rep,jobs,chunksize=2):
            records.append(r)
            if len(records)%25==0:
                pd.DataFrame(records).to_csv(OUT/'screening_resamples.csv',index=False)
                print('Moment calibration',len(records),sum(i['converged'] for i in records),flush=True)
    d=pd.DataFrame(records)
    d.to_csv(OUT/'screening_resamples.csv',index=False)
    print(d.loc[d.converged,['r0','beta_T','extra']].quantile([.025,.5,.975]))
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 300)
