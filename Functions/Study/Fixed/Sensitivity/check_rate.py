"""Compare refitting against direct perturbation at the same three initial hazards."""
from analyze import *
keys,point,ev=solve('12-korea','assumptions')
ref=ev(point,True)
rows=[]
for r in [0.0014,0.00175,0.0021]:
    choice,=[a for a in table("profiles.csv") if a['states']=='12' and a['trial']=='free' and a['parameter']=='r0' and abs(float(a['target'])-r)<1e-10]
    x=point.copy()
    x[keys.index('reactivation')]=r
    z=ev(x,True)
    rows.append(dict(initial_rate=r,beta_held=float(refs['12-korea']['beta_T']),direct_extra=z[2],direct_fit_pct=z[-1],
                     refitted_beta=float(choice['beta_T']),refitted_extra=float(choice['extra']),refitted_fit_pct=float(choice['fit_pct']),
                     refitted_TB_index_2035=float(choice['R_T35'])))
save('rate_comparison',rows)
(HERE/'rates.json').write_text(json.dumps(rows),encoding='utf-8')
print(rows)
