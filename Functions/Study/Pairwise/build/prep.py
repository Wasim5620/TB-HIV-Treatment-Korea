"""Prepare all matched statistics from the stored fits. Run from this directory."""
from pathlib import Path
import json,math,itertools,csv,sys
import pandas as pd, numpy as np
here=Path(__file__).resolve().parent
par=here.parent
src=par.parents[1]/'Model'/'Results'
rr=pd.read_csv(par.parent/'Profiles/Deliverables/Profile_ranges.csv')
models=['10-free','10-stock','11-free','11-korea','12-free','12-korea','12-stock_korea']
bs=pd.read_csv(par/'Bootstrap/bootstrap_all.csv')
assert len(bs)==2100 and bs.converged.all() and bs.groupby('replicate')['indices'].nunique().eq(1).all()
fixed=pd.read_csv(src/'summary.csv').set_index(['states','trial'])
sweeps=pd.read_csv(par.parent/'Fixed/Sensitivity/fit_profile.csv')
obs=[]
cset={}
for m in models:
    state,tr=m.split('-')
    opt=fixed.loc[int(state),tr]
    samples=bs[bs.model==m].sort_values('replicate')
    assert len(samples)==300 and samples.replicate.nunique()==300
    names=rr.loc[(rr.model==m)&(rr.status=='estimated'),'parameter'].tolist()
    assert samples[names].notna().all().all() and len(names)==int(opt.free_mean)+2
    ranks=samples[names].rank().corr()
    ci={k:np.quantile(samples[k],[.025,.5,.975]).tolist() for k in names+['extra','R_T35','A35','B35']}
    for x,y in itertools.combinations(names,2):
        obs.append(dict(model=m,x=x,y=y,x_fit=opt[x],y_fit=opt[y],n=len(samples),rho=ranks.loc[x,y],xlow=ci[x][0],xhigh=ci[x][2],ylow=ci[y][0],yhigh=ci[y][2]))
    sw=sweeps[sweeps.model==m].sort_values('factor')
    assert len(sw)==81 and abs(sw.extra.iloc[40]-opt.extra)<.0001
    cset[m]=dict(fit={k:float(opt[k]) for k in names+['extra','R_T35','A35','B35','rolling_pct','fit_pct','tb_bias']},keys=names,ci=ci,sweep=sw[['factor','extra','nrmse']].values.tolist(),rho=ranks.to_dict(),samples=samples[names+['extra','R_T35']].to_dict('list'),below=int((samples.R_T35<1).sum()),bound=int(samples.boundary_parameters.notna().sum()))
    print(m,'peak',sw.loc[sw.extra.idxmax(),'factor'],sw.extra.max(),'bias',opt.tb_bias)
assert len(obs)==185
pd.DataFrame(obs).to_csv(par/'Bootstrap/rank_pairs.csv',index=False)
