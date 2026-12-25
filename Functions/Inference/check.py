"""Verify updated results. Run after run.py and external_check.py."""
from pathlib import Path
import pandas as pd,numpy as np
import study as a
import screening_flows as sf
from dataclasses import replace
from scipy.stats import chi2
d=a.OUT
def read(name):return pd.read_csv(d/(name+'.csv'))
bc,z=a.reference()
e,x,ok=a.Problem(bc).simulate(z)
assert ok
g,y,ok=sf.sim(bc,z,a.series(15));assert ok
np.testing.assert_allclose(e,g[:,:27],rtol=0,atol=1e-8)
np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)
tab=[]
for k in (-10,-1,0,1,10):
 for start in (2011,2026):
    zz=z.copy();zz[0]*=1+k/100.
    ev,st,ok=a.Problem(bc).simulate(zz if start==2011 else z)
    assert ok
    a.validate(ev,st,a.series(15)[0])
    ans=a.comparison(*a.paired(bc,zz,st[-1]))
    tab.append(dict(start=start,change_pct=k,relative_effect_pct=100*(ans['extra']/read('fit').iloc[0].extra-1),fit_pct=100*np.sqrt(np.square((ev[:,:2]-a.OBS)/a.OBS.mean(0)).mean()),**ans))
pd.DataFrame(tab).to_csv(d/'beta_perturbation.csv',index=False)
f=read('fit').iloc[0];assert f.parameter_count==7 and abs(f.extra-27.843749)<.0001
p=read('profiles'); t=read('profile_ranges')
assert len(t)==7 and not (t.lower_bound|t.upper_bound).any()
assert np.allclose(p.initial_untreated_tb_fraction,bc.end/(bc.end+bc.start))
checks=[]
for _,r in t.iterrows():
 for bound in (r.lower,r.upper):
    fix={r.parameter:bound} if r.parameter in a.KEYS else {}
    sizes=None if fix else (r.parameter,bound)
    q=p[p.parameter==r.parameter]
    seed=q.loc[(q.target-bound).abs().idxmin(),a.KEYS].to_numpy(float)
    b,*_=a.Problem(bc,fix=fix).fit(initial=[seed,z],fixed_size=sizes or None)
    assert b['converged'] and np.isclose(b[r.parameter],bound)
    checks.append((r.parameter,bound,2*(b['objective']-f.objective)))
check=pd.DataFrame(checks,columns=['parameter','endpoint','LR'])
check.to_csv(d/'verified_limits.csv',index=False)
assert max(abs(check.LR-chi2.ppf(.95,1)))<.001
assert np.ptp(read('resolution').extra)<1.e-5
for name in ('bootstrap','screening_resamples'):
 t=read(name);assert len(t)==300 and t.replicate.nunique()==300 and t.converged.all()
 for _,r in t.iterrows():
    c=bc if name=='bootstrap' else replace(bc,r0=r.r0)
    zz=r[a.KEYS].to_numpy(float)
    assert np.isclose(zz[1],bc.end/(bc.end+bc.start))
    e,x,ok=a.Problem(c).simulate(zz);assert ok
    a.validate(e,x,a.series(15)[0])
    out=a.comparison(*a.paired(c,zz,x[-1]))
    assert abs(out['extra']-r.extra)<.00005 and r.extra>0
 print(name,'checked',len(t),t.extra.quantile([.025,.975]).tolist())
print('Largest endpoint error',max(abs(check.LR-chi2.ppf(.95,1))))
