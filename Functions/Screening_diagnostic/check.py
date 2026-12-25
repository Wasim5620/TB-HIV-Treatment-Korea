"""Exploratory cross-check of the archived biological revision (07531d2b10f3).
Usage: python -B check.py path/to/unpacked/analysis
No change to the input files. Outputs go alongside this script.
"""
from pathlib import Path
import numpy as np, pandas as pd,sys,tempfile,shutil
from scipy.linalg import expm
from scipy.stats import chi2
from dataclasses import replace
sys.dont_write_bytecode=True
d=Path(__file__).resolve().parent
src=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(src/'Functions'))
from run import stage
tmp=tempfile.TemporaryDirectory()
w=stage('Model11',Path(tmp.name)/'m',include_saved=False)
# Add only the integrated force of infection as a diagnostic output, as in the
# existing Robustness model. No transition, hazard, data, or loss is changed.
path=w/'model.py'
s=path.read_text(encoding='utf-8')
assert s.count(",\'resolved_entries\')")==s.count("rd,success])")==1
s=s.replace(",'resolved_entries')",",'resolved_entries','force_tb')").replace('rd,success])','rd,success,tf])')
path.write_text(s,encoding='utf8')
sys.path.insert(0,str(w))
import assumptions as a
from model import ET,LT,NEG,KEYS
cpt=pd.read_csv(src/'Data/Robustness/comparators.csv').set_index('metric').value
intervals=[]
for t in ('negative','positive'):
 k='screen_'+t+'_'
 n,pt,events=(cpt[k+j] for j in ['people','exposure','events'])
 lo,hi=.5*chi2.ppf([.025,.975],[2*events,2*events+2])*1e5/pt
 intervals.append([t,n,pt,events,1e5*events/pt,lo,hi])
obs=pd.DataFrame(intervals,columns=['group','participants','person_years','events','observed_rate','poisson_low','poisson_high'])
obs.to_csv(d/'observed.csv',index=False)
def cohorts(c,z,e,x,start,exclude_time=True):
    # Compare with 30-day event exclusion. Archive removes the first 30 days
    # of exposure as well. Alternate clock includes those days in the reported time.
    i=int(start);f=start-i
    pool=(1-f)*x[i,[ET,LT],NEG]+f*x[i+1,[ET,LT],NEG]
    q=pool[0]/pool.sum()
    u=np.array([[1,0],[0,q],[0,1-q],[0,0],[0,0]],float)
    mu=a.series(15)[1]
    stop=start+30/365.25
    t=start; vals=[]
    for idx,end in enumerate([stop,*((stop if exclude_time else start)+obs.person_years/obs.participants)]):
        while t<end-1e-10:
            j=int(t+1.e-9)
            dt=min(1/12,end-t,j+1-t)
            flow=e[j,27]; m=mu[j]; r=c.r0*np.exp(-z[5]*(t+.5*dt));w0=1/c.recent_years
            Q=np.array([[-flow-m,0,0,0,0],[flow,-w0-m,0,0,0],[0,(1-c.early)*w0,-r-m,0,0],[0,c.early*w0,r,0,0],[1.,1.,1.,0,0]])
            u=expm(Q*dt)@u;t+=dt
        if idx==0:
            u[3]=0.
            if exclude_time:u[4]=0.
        else:vals.append(1.e5*u[3,idx-1]/u[4,idx-1])
    return vals
def summary(test,r0,stock):
    c=replace(a.BASE,r0=r0)
    fix={} if stock=='estimated' else dict(initial_untreated_tb_fraction=c.end/(c.end+c.start))
    arr=[]
    for n in range(9,16):
        cfg,f,z,e,x=a.fit_eras(c,n=n,mode='adjusted',fix=fix)
        if not f['converged']:raise RuntimeError((test,n,'fit did not converge'))
        if n==15:break
        v,g,_=a.forward(cfg,z,x[-1],n=n,years=1)
        arr.append(dict(test=test,year=a.Y[n],tb_obs=a.OBS[n,0],tb_pred=v[0,0],hiv_obs=a.OBS[n,1],hiv_pred=v[0,1],deaths=v[0,4],deaths_obs=a.DATA['hiv_deaths'][n],norm2=np.mean(((v[0,:2]-a.OBS[n])/a.OBS[:n].mean(axis=0))**2)))
    f.update(a.comparison(*a.paired(cfg,z,x[-1])))
    f.update(test=test,r0=r0,untreated=stock,rolling_pct=100*np.sqrt(np.mean([r['norm2'] for r in arr])),
      joint_to_2022=e[:12,2].sum(),TB_to_2022=e[:12,0].sum(),max_pop_gap=abs(x.sum(axis=(1,2))[0]-c.population))
    assert x.min()>=-1e-8
    for name,t,ex in [('published',6.,True),('mid2017',6.5,True),('mid2018',7.5,True),('time_included',6.,False)]:
        neg,pos=cohorts(cfg,z,e,x,t,ex)
        f[name+'_neg']=neg;f[name+'_pos']=pos;f[name+'_ratio']=pos/neg
    if test=='reference':
        np.testing.assert_allclose([f['extra'],f['rolling_pct'],f['published_neg'],f['published_pos']],[64.6584,5.94645,21.66055,101.65679],atol=.002,rtol=0)
    print(test,round(f['extra'],3),round(f['rolling_pct'],4),round(f['published_neg'],2),round(f['published_pos'],2),flush=True)
    return f,arr
tests=[('reference',.00175,'estimated'),('steady_reference',.00175,'steady'),('higher',.0025,'estimated'),('steady_higher',.00250,'steady'),('steady_mid',.0024,'steady'),('steady_upper',.00255,'steady')]
rows=[];fore=[]
for test in tests:
    f,arr=summary(*test)
    rows.append(f);fore.extend(arr)
    pd.DataFrame(rows).to_csv(d/'fits.csv',index=False)
    pd.DataFrame(fore).to_csv(d/'rolling.csv',index=False)
tmp.cleanup()
