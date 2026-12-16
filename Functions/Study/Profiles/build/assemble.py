"""Combine the original and new evaluations and interpolate LR support."""
import pandas as pd,numpy as np,json
from pathlib import Path
here=Path(__file__).resolve().parent
out=here.parent/'Deliverables'
res=here.parents[2]/'Model'/'Results'
total=pd.read_csv(res/'summary.csv')
models=['10-free','10-stock','11-free','11-korea','12-free','12-korea','12-stock_korea']
old=pd.read_csv(res/'profiles.csv')
old['origin']='Model/Results/profiles.csv'
new=pd.concat([pd.read_csv(f) for f in (here.parent/'Means').glob('*.csv')])
new['origin']='Means/run.py'
defs=pd.read_csv(here.parent/'Dispersion'/'dispersion.csv')
defs['origin']='Dispersion/dispersion.csv'
mean=pd.concat([old,new],ignore_index=True)
for f in [mean,total]:f['model']=f.states.astype(str)+'-'+f.trial
allpoints=pd.concat([mean[mean.model.isin(models)],defs],ignore_index=True)
total=total.set_index('model')
T='initial_untreated_tb_fraction'
keys=['beta_T',T,'r0','reactivation_decay','hiv_beta_0','hiv_pressure_decay','undiagnosed_hiv_0','phi_tb','phi_hiv']
cut=3.841458820694124
allpoints=allpoints[['model','parameter','target','LR','objective','converged','origin']+keys].sort_values(['model','parameter','target'])
assert allpoints.converged.all() and allpoints.LR.min()>-1e-6
allpoints['LR']=allpoints.LR.clip(lower=0)
allpoints.loc[allpoints.LR<1.e-8,'LR']=0.
assert np.max(abs(allpoints.LR.values-2*(allpoints.objective.values-total.loc[allpoints.model].objective.values)))<1.e-7
allpoints.to_csv(out/'Profile_points.csv',index=False)
plist={}
rows=[]
for m in models:
    plist[m]={}
    for k in keys:
        if m.startswith('10') and k in ('r0','reactivation_decay'):continue
        d=allpoints[(allpoints.model==m)&(allpoints.parameter==k)]
        r=dict(model=m,parameter=k,estimate=total.at[m,k],status='estimated' if len(d) else 'fixed',lower=None,upper=None,lower_bound=False,upper_bound=False,evaluations=len(d),twice_loss_vs_free=total.at[m,'LR_vs_free'])
        if len(d):
            assert abs(d[k]-d.target).max()<=1.e-6
            a=d.target.to_numpy()
            b=d.LR.to_numpy()
            assert b.min()<1.e-7
            ii=np.flatnonzero(b<=cut)
            assert np.all(np.diff(ii)==1)
            for i,sg,key in [(ii[0],-1,'lower'),(ii[-1],1,'upper')]:
                j=i+sg
                if j<0 or j==len(d):
                    r[key]=a[i]
                    r[key+'_bound']=True
                    assert key=='lower' and ((k==T and abs(a[i]-.005)<1.e-10) or (k=='reactivation_decay' and a[i]<=1.e-10))
                else:r[key]=a[i]+(a[j]-a[i])*(cut-b[i])/(b[j]-b[i])
            assert r['lower']-1.e-8<=r['estimate']<=r['upper']+1.e-8
        else:assert (k==T and 'stock' in m) or (k=='r0' and 'korea' in m)
        rows.append(r)
        plist[m][k]={**r,'points':d[['target','LR']].to_dict('records')}
table=pd.DataFrame(rows)
assert len(table.query('status=="estimated"'))==54
table.to_csv(out/'Profile_ranges.csv',index=False)
(here/'curves.json').write_text(json.dumps(plist,allow_nan=False),encoding='utf-8')
print(len(allpoints),'points;',len(table),'entries.')
print(table[~table.parameter.isin(['phi_hiv','phi_tb'])][['model','parameter','estimate','lower','upper','lower_bound']].round(6).to_string(index=False))
