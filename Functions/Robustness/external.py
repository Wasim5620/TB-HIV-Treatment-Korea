"""Cross-check all r0 profile points using two Korean screening incidence comparators."""
from audit import *
def compare():
    c,_=reference()
    rows=[]
    for _,v in df("reactivation").iterrows():
        cfg=replace(c,r0=v.r0)
        w=v[KEYS].fillna(0.).to_numpy(float)
        e,x,ok=sim(cfg,w,series(15))
        assert ok
        validate(e,x,series(15)[0])
        for at in [6.,6.5,7.5]:
            rows.append(dict(start=2011+at,r0=v.r0,LR=v.LR,inside=v.in_support,reference=v.is_reference,
                extra=v.extra,beta_T=w[0],negative=follow(cfg,w,e,x,'S',at),untreated=follow(cfg,w,e,x,'EL',at),
                joint_pct=100*e[:12,2].sum()/e[:12,0].sum(),annual_infection_pct=-100*np.expm1(-e[6,27]),
                frozen35=index(cfg,w,24)['TB']))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'profile_screening.csv',index=False)
    for k,v in t[t.inside].groupby('start'):
        print(k,v[['negative','untreated','joint_pct','annual_infection_pct']].agg(['min','max']).to_string())
        print(v.loc[(v.negative-9.8).abs().idxmin()].to_string())
if __name__=='__main__':compare()
