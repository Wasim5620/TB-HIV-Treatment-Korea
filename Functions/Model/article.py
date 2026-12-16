"""Supplementary analyses for Paper 1. Uses the verified saved fits and resamples."""
from experiment import *
from model import S,U,STATE_NAMES,integrate
from scipy.optimize import brentq
from scipy.stats import qmc, rankdata, nbinom
from scipy.linalg import lstsq

pop=pd.read_csv(ROOT/'data/resident_population.csv').set_index('year').iloc[:,0]
hp=(pop.loc[Y-1].values+pop.loc[Y].values)/2
bench=OBS[4,0]*1e5/hp[4]*np.array([.2,.1])

def take(rec):
    s,t=int(rec['states']),rec['trial']
    p=Problem(s,t)
    z=np.array([rec[k] for k in p.keys])
    e,x,ok=p.simulate(z)
    assert ok
    return p.sim.inputs,z[:6],e,x
def forecast(c,v,x,arm='A',h=0):
    return project(replace(c,art_tb_delayed=arm=='B'),v,x[-1],last(15),enrollment=h)
def minimum(c,v,x,arm):
    def gap(h):return max(forecast(c,v,x,arm,h)[2][[4,9]]/bench)-1.
    grid=[gap(h) for h in np.linspace(0,1,51)]
    assert np.max(np.diff(grid))<1.e-8
    if grid[0]<=0:return 0.
    return brentq(gap,0.,1.,xtol=1.e-11) if grid[-1]<=0 else np.nan

def years_and_policy(d):
    ann=[];summary=[];initial=[];indices=[]
    for s,t in [(10,"free"),(11,"free"),(11,"korea"),(12,"free"),(12,"prior"),(12,"korea")]:
        c,v,e,x=take(d.loc[s,t].to_dict()|{"states":s,"trial":t})
        initial.extend(dict(states=s,trial=t,name=st,count=count) for st,count in zip(STATE_NAMES,x[0].sum(axis=1)))
        for j in range(25):
            mu,art=series(15)[1][min(j,14)],series(15)[2][min(j,14)]
            q=1.
            if s>10:
                r=c.reactivation*np.exp(-v[-1]*j)
                q=(c.rapid_fraction+(1-c.rapid_fraction)*r/(mu+r))/(1+mu*c.recent_years)
            indices.append(dict(states=s,trial=t,year=2011+j,TB=v[0]*q/(mu+c.tb_start*(1-c.tb_failure_fraction)),
                        HIV=v[2]*np.exp(-v[3]*j)*(1+c.diagnosis/(c.hiv_death+art))/(c.diagnosis+c.hiv_death)))
        for i,y in enumerate(Y):
            ann.append(dict(states=s,trial=t,scenario='Fit',year=y,rate=e[i,0]/hp[i]*1e5,observed_rate=OBS[i,0]/hp[i]*1e5,
                       tb=e[i,0],hiv=e[i,1],joint=e[i,2],joint_starts=e[i,6],art_tb=e[i,8],early=e[i,10],late=e[i,11]))
        for arm in ('A','B'):
            threshold=minimum(c,v,x,arm)
            combos=dict(base=0.)
            if np.isfinite(threshold):
                combos.update(minimum=threshold,higher=1.25*threshold)
            for name,h in combos.items():
                f,w,rates=forecast(c,v,x,arm,h)
                entries=h*np.sum(w[:-1,S,U]+w[1:,S,U])/2
                summary.append(dict(states=s,trial=t,arm=arm,policy=name,annual_hazard=h,entries=entries,
                         rate30=rates[4],rate35=rates[9],cumulative=f[:,0].sum(),infectious_years=f[:,9].sum(),
                         rapid=f[:,10].sum(),late=f[:,11].sum(),on_art=f[:,8].sum()))
                for i,y in enumerate(range(2026,2036)):
                    ann.append(dict(states=s,trial=t,scenario=arm+'_'+name,year=y,rate=rates[i],tb=f[i,0],hiv=f[i,1],
                                joint=f[i,2],joint_starts=f[i,6],art_tb=f[i,8],early=f[i,10],late=f[i,11]))
    for key,records in zip(["annual","prevention","initial","indices"],[ann,summary,initial,indices]):
        pd.DataFrame(records).to_csv(OUT/(key+".csv"),index=False)
    return pd.DataFrame(summary)

def boot_policies(pols):
    b=pd.read_csv(OUT/"bootstrap.csv").query("states==12 and trial=='korea'")
    r=[]
    for row in b.to_dict("records"):
        c,v,e,x=take(row)
        for h in pols.itertuples():
            f,_,rates=forecast(c,v,x,h.arm,h.annual_hazard)
            r.append(dict(rep=row["replicate"],arm=h.arm,policy=h.policy,rate30=rates[4],rate35=rates[9],
                          both=bool(np.all(rates[[4,9]]<=bench+1e-7)),infectious=f[:,9].sum()))
    b=pd.DataFrame(r)
    b.to_csv(OUT/"prevention_boot.csv",index=False)
    print(b.groupby(["arm","policy"]).both.sum(),flush=True)

def alternatives():
    tests={'reference':{},'half_year':dict(recent_years=.5),'two_years':dict(recent_years=2.),
           'previous_0':dict(recovered_tb_0=0),'previous_5m':dict(recovered_tb_0=5.e6),
           'low_infection':dict(initial_latent_fraction=.2),'high_infection':dict(initial_latent_fraction=.4),
           'lower_rapid':dict(rapid_fraction=.03),'higher_rapid':dict(rapid_fraction=.07),
           'lower_risk':dict(relative_tb_risk=6.,art_tb_reference_multiplier=6.),
           'higher_risk':dict(relative_tb_risk=18.,art_tb_reference_multiplier=18.),
           'alternative_ART':dict(art_tb_reference_multiplier=1.),
           'long_course':dict(tb_end=365.25*np.log(2)/184,joint_tb_end=365.25*np.log(2)/184),
           'advanced':dict(advanced_initial_fraction=.3)}
    rows=[]
    for label,changes in tests.items():
        p=Problem(12,'korea')
        p.inputs=replace(BASE,**changes)
        p.sim=Simulation(*series(15),inputs=p.inputs)
        f,z,e,x,c,v=p.fit()
        a=compare(c,v,x[-1])
        rows.append(dict(test=label,**f,**a))
    pd.DataFrame(rows).to_csv(OUT/'assumptions.csv',index=False)
    print(pd.DataFrame(rows)[['test','fit_pct','beta_T','extra','A35']].round(4).to_string(index=False),flush=True)
def interim(rec):
    c,v,e,x=take(rec)
    state=x[-1]
    for start,end in [(0,3),(3,325)]:
        dur=(end-start)/365
        steps=end-start
        tt=15+np.linspace(start,end,2*steps+1)/365
        e2,x2,ok=integrate(state,np.full(len(tt),v[0]),v[2]*np.exp(-tt*v[3]),*[u[-1:] for u in series(15)],c.rates(),
                               np.zeros(1),steps,c.reactivation*np.exp(-tt*v[-1]),dur)
        assert ok
        state=x2[-1]
    pred=e2[0,1];size=rec["phi_hiv"]
    lo,hi=nbinom(size,size/(size+pred)).interval(.95)
    res=dict(window='4 Jan to 21 Nov 2026',hiv=pred,observed_hiv=612,lower=lo,upper=hi,
             cohort_tb_hiv_2011_22=e[:12,2].sum(),starts=e[:12,6].sum())
    pd.DataFrame([res]).to_csv(OUT/'external.csv',index=False)
    print(res,flush=True)
def main():
    d=pd.read_csv(OUT/'summary.csv').set_index(['states','trial'])
    rec=d.loc[12,"korea"].to_dict()|dict(states=12,trial="korea")
    interim(rec)
    p=years_and_policy(d)
    z=p.query("states==12 and trial=='korea'")
    print(bench,z.round(7).to_string(index=False),flush=True)
    boot_policies(z)
    alternatives()
if __name__=='__main__':main()
