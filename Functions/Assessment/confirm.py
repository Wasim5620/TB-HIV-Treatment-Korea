"""Reproduce the timing sensitivity and forecast check through Functions/compare.py."""
import os,sys,subprocess,tempfile,shutil
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import pandas as pd,numpy as np
out=Path(__file__).resolve().parent
if len(sys.argv)==1:
    for s in ['9','10','11','combined']:
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),s],check=True)
    df=pd.concat([pd.read_csv(out/(s+'.csv')) for s in ['9','10','11','combined']])
    df.to_csv(out/'comparison.csv',index=False)
    print(df.round(5).to_string(index=False))
    scores=pd.read_csv(out.parent/'Model11 robustness/Results/rolling.csv')
    tab=scores[scores.test.isin(['combined','original'])].pivot(index='year',columns='test',values='norm2')
    v=100*((tab.sum()-tab)/5)**.5
    v.index.name='excluded_year'
    v.to_csv(out/'leave_one_forecast_out.csv')
    print(v.round(5))
    sys.exit()
s=sys.argv[1]
src=out.parent/('Model11 robustness' if s=='combined' else 'Model'+s+' revised')
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for f in src.glob('*.py'): shutil.copy2(f,root/f.name)
    for sub in ('Data','Results'):shutil.copytree(src/sub,root/sub)
    os.environ['NUMBA_CACHE_DIR']=str(root/'cache')
    sys.path.insert(0,str(root))
    import study as a
    c,z=a.reference()
    def evaluate(z):
        h,x,ok=a.sim(c,z,a.series(15));assert ok
        a.validate(h,x,a.series(15)[0])
        fit=100*np.sqrt(np.mean(((h[:,:2]-a.OBS)/a.OBS.mean(axis=0))**2))
        return fit,x[-1],a.comparison(*a.paired(c,z,x[-1]))
    fit,x,r=evaluate(z)
    u=z.copy();u[0]*=1.01
    hist_fit,_,hist=evaluate(u)
    fut=a.comparison(*a.paired(c,u,x))
    def read(n):return pd.read_csv(root/'Results'/(n+'.csv'))
    boot=read('bootstrap');assert len(boot)==300 and boot.converged.all()
    blo,bhi=boot.extra.quantile([.025,.975])
    ix=read('indices');roll=read('rolling');t='combined' if s=='combined' else 'reference'
    iv=ix[(ix.year==2035)&(ix.test==t)].iloc[0]
    rolling=roll[roll.test==t]
    assert len(rolling)==6
    errors=rolling.norm2.copy()
    for i,v in enumerate(rolling.itertuples(),9):
        np.testing.assert_allclose(v.norm2,(((np.array([v.tb,v.hiv])-a.OBS[i])/a.OBS[:i].mean(axis=0))**2).mean())
    pr=read('profile_ranges')
    outrow=dict(model=s,fit=fit,forecast=100*np.sqrt(errors.mean()),beta_T=z[0],untreated_pct=z[1]*100,extra=r['extra'],lower=blo,upper=bhi,ART_extra=r['ART_extra'],
                pct_from2011=100*(hist['extra']/r['extra']-1),fit_after_pct=hist_fit,pct_from2026=100*(fut['extra']/r['extra']-1),
                tb2035=iv['TB' if s=='combined' else 'tb'],hiv2035=iv['HIV' if s=='combined' else 'hiv'],
                profile_count=len(pr),two_limits=sum(~(pr.lower_bound|pr.upper_bound)),lower_stock_boot=sum(boot.initial_untreated_tb_fraction<.0050001))
    assert abs(r['extra']-read('fit').extra.iloc[0])<.00001
    pd.DataFrame([outrow]).to_csv(out/(s+'.csv'),index=False)
