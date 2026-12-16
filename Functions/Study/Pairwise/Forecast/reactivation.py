"""Use published project grid and reprofile starting reactivation with stock fixed."""
import os,sys,json
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'Model'
sys.path.insert(0,str(SRC))
from experiment import OUT,KEYS,R,rt,np,pd
from profiles import at,grid,CUT
summary=pd.read_csv(OUT/'summary.csv').set_index(['states','trial'])
saved=pd.read_csv(OUT/'profiles.csv')
cols=['r0','beta_T','R_T35','extra','LR','fit_pct','reactivation_decay','initial_untreated_tb_fraction','A30','B30','A35','B35']
rates=[.0014,.00175,.0021]
results={}
allrows=[]
for s,t in [(11,'free'),(12,'free'),(12,'stock')]:
    r=summary.loc[s,t]
    z=r[KEYS].to_numpy(float)
    m=f'{s}-{t}'
    g=saved[(saved.states==s)&(saved.trial==t)&(saved.parameter==R)].copy()
    if t=='stock':
        assert g.empty
        g=pd.DataFrame([at((s,t,R,val,z,r.objective)) for val in grid(s,t,R,r.r0)])
    np.testing.assert_allclose(g.LR,2*(g.objective-r.objective),atol=1.e-6)
    assert g.converged.all() and g.LR.min()>=-1.e-6 and g.LR.min()<1.e-6
    np.testing.assert_allclose(g.r0,g.target,atol=1.e-12)
    for v in g.itertuples():
        np.testing.assert_allclose(v.R_T35,rt(s,np.array([getattr(v,k) for k in KEYS])),rtol=1.e-7)
    g['LR']=g.LR.clip(lower=0.)
    g['model']=m
    for k in rates:
        assert len(g[np.isclose(g.r0,k)])==1
    h=g[g.LR<=CUT].sort_values('r0')
    assert all(h.r0.isin([k]).any() for k in rates)
    assert h.r0.is_unique
    base=summary.loc[s,'stock_korea' if t=='stock' else 'korea']
    pairs=['beta_T','extra','R_T35','reactivation_decay','A30','A35','B30','B35']
    np.testing.assert_allclose(h.loc[h.r0==.00175,pairs].iloc[0].to_numpy(float),base[pairs].to_numpy(float),rtol=1.e-5,atol=1.e-6)
    results[m]=h[cols].to_dict('records')
    allrows.append(g[['model']+cols])
    print(m,len(h),'supported grid points')
    print(h.loc[h.r0.isin(rates),cols[:5]].round(6).to_string(index=False),flush=True)
pd.concat(allrows,ignore_index=True).to_csv(HERE/'reactivation_full_grid.csv',index=False)
(HERE/'reactivation.json').write_text(json.dumps(results,allow_nan=False,indent=2),encoding='utf8')
