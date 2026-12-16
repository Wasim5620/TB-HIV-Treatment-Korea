"""Extend the 10-state untreated fraction plot to include the restricted fit."""
from run import *
k=KEYS[1]
path=HERE/('10-free_'+k+'.csv')
d=pd.read_csv(path)
if abs(d.target.min()-summary.loc[10,'stock'][k])<1.e-10:
    print('Fraction already extended');sys.exit(0)
p=Problem(10,'free')
row=summary.loc[10,'free']
vals=np.linspace(summary.loc[10,'stock'][k],d.target.min(),9)[:-1].tolist()
vals.extend(np.arange(d.target.max()+.00013,.0526,.00013))
extra=[]
for x in vals:
    q=Problem(10,'free',fix={k:x})
    f,z,*_=q.fit(initial=[row[p.keys].to_numpy(dtype=float),summary.loc[10,'stock'][p.keys].to_numpy(dtype=float)])
    extra.append(dict(states=10,trial='free',parameter=k,target=x,LR=2*(f['objective']-row.objective),objective=f['objective'],converged=f['converged'],**{n:f[n] for n in p.keys+['phi_tb','phi_hiv']}))
assert abs(extra[0]['LR']-summary.loc[10,'stock']['LR_vs_free'])<1e-6
print(len(extra),extra[0]['LR'],extra[-1]['LR'])
pd.concat([d,pd.DataFrame(extra)]).sort_values('target').to_csv(path,index=False)
