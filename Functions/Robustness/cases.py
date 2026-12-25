"""Refit each alternative and refit again for each rolling origin."""
from study import *
from model import AU,AD,J,AJ,PRE,PREH,FAST,U
from concurrent.futures import ProcessPoolExecutor
import argparse

def options():
    origin=Inputs()
    alt={'original':origin,'combined':BASE}
    for floor in [.05,.10,.20,.30]:
        alt['floor_%02d'%round(floor*100)]=replace(origin,floor_fraction=floor)
    for e in [3,4,6,12]:
        for l in [3,6,12]:
            if (e,l)!=(12,12):
                alt['early%d_late%d'%(e,l)]=replace(origin,rapid_rr=e,risk=l)
    for a in [.02,.05]:
        for b in [.5,1.,2.]:
            alt['stop%g_return%g'%(100*a,b)]=replace(origin,interruption=a,return_years=b)
    for d,w in [(30,.25),(30,.5),(30,1.),(60,.5),(90,.5)]:
        alt['pre%d_weight%g'%(d,w)]=replace(origin,pre_days=d,pre_relative=w)
    alt.update(start_advanced=replace(origin,advanced_fraction=.4),
        no_floor=replace(BASE,floor_fraction=0.),
        floor20_joint=replace(BASE,floor_fraction=.20),
        no_gap=replace(BASE,interruption=0.),gap2_joint=replace(BASE,interruption=.02),
        no_pre=replace(BASE,pre_days=0.),pre60_joint=replace(BASE,pre_days=60.),
        same_multiplier=replace(BASE,rapid_rr=12.),
        both6=replace(BASE,rapid_rr=6.,risk=6.),
        late6=replace(BASE,risk=6.),early6=replace(BASE,rapid_rr=6.),
        residual=replace(BASE,pressure_art=.04),
        historyB=replace(BASE,delayed=True),
        wait_mean=replace(BASE,tb_median=22*np.log(2),delay_art=22*np.log(2)),
        short_ART=replace(BASE,delay_art=11.),long_ART=replace(BASE,delay_art=44.),
        low_r0=replace(BASE,r0=.00140),high_r0=replace(BASE,r0=.00210),
        no_joint_failure=replace(BASE,fail_joint=0.),
        low_LT=replace(BASE,latent_fraction=.20),high_LT=replace(BASE,latent_fraction=.40),
        no_advanced_initial=replace(BASE,advanced_fraction=0.),slow_advance=replace(BASE,advance=.07),
        zero_advance=replace(BASE,advance=0.,advanced_fraction=0.),
        fast_advance=replace(BASE,advance=.5),advanced_risk=replace(BASE,advanced_rr=1.5),
        shorter_diagnosis=replace(BASE,diagnosis_years=5.41),
        half_recent=replace(BASE,recent_years=.5),double_recent=replace(BASE,recent_years=2.),
        reduced_p=replace(BASE,early=.03),high_p=replace(BASE,early=.08),
        half_seed=replace(BASE,recent_scale=.5),double_seed=replace(BASE,recent_scale=2.))
    return alt

def calc(job):
    tag,settings,n=job
    c,f,z,e,x=fit_eras(settings,n=n)
    f.update(test=tag)
    if n<15:
        v,w,_=forward(c,z,x[-1],n=n,years=1)
        f.update(year=Y[n],tb_obs=OBS[n,0],tb=v[0,0],hiv_obs=OBS[n,1],hiv=v[0,1],
          death_obs=DATA['hiv_deaths'][n],death=v[0,4],living_obs=DATA['hiv_living_end'][n],living=diagnosed(w)[-1],
          norm2=np.mean(((v[0,:2]-OBS[n])/OBS[:n].mean(axis=0))**2))
        return f
    a,b=paired(c,z,x[-1])
    f.update(comparison(a,b))
    rate=lambda t:c.r0*(c.floor_fraction+(1-c.floor_fraction)*np.exp(-z[5]*t))
    f.update(ART21=on_art(x)[11]/diagnosed(x)[11],activation25=rate(14),activation35=rate(24),
          joint2011_22=e[:12,2].sum(),share_joint=e[:12,2].sum()/e[:12,0].sum(),
          infection2017=-np.expm1(-e[6,27]),inf2011_16=-np.expm1(-e[:6,27].sum()),
          infected2016=e[5,31]/x[5:7].sum()*2,adv_dx2011=e[0,33]/e[0,1],adv_dx2025=e[-1,33]/e[-1,1],
          advanced25=x[-1,:,[AU,AD,AJ]].sum(),unknown25=x[-1,:,[AU,U]].sum(),
          r0=c.r0,rapid_rr=c.rapid_rr,risk=c.risk,floor=c.floor_fraction,pre_days=c.pre_days,pre_relative=c.pre_relative,
          interruption=c.interruption,return_years=c.return_years)
    vals={}
    for arm,tr in [('history',x),('A',a[1]),('B',b[1])]:
        for j,row in enumerate(clinical(tr)):
            vals[(arm,j+ (2011 if arm=='history' else 2026))]=dict(zip(STATE_NAMES,row.sum(axis=1)))
    f['states']=vals
    return f

def main(workers):
    cases=options()
    jobs=[(tag,c,n) for n in [15,9,10,11,12,13,14] for tag,c in cases.items()]
    print(len(jobs),'calibrations',flush=True)
    rows=[];roll=[];states=[]
    with ProcessPoolExecutor(workers) as pool:
        for f in pool.map(calc,jobs):
            if 'states' in f:
                for (arm,j),v in f.pop('states').items():
                    states.append(dict(test=f['test'],arm=arm,january=j,**v))
                rows.append(f)
                print(f['test'],round(f['fit_pct'],5),round(f['extra'],4),f['boundary_parameters'],flush=True)
                if len(rows)==len(cases):
                    pd.DataFrame(rows).to_csv(OUT/'cases.csv',index=False)
                    pd.DataFrame(states).to_csv(OUT/'case_stocks.csv',index=False)
            else:
                roll.append(f)
                if len(roll)%30==0:print('Rolling',len(roll),flush=True)
    t=pd.DataFrame(roll)
    t.to_csv(OUT/'rolling.csv',index=False)
    r=pd.DataFrame(rows)
    r['rolling_pct']=r.test.map(t.groupby('test').norm2.mean()**.5*100)
    r.to_csv(OUT/'cases.csv',index=False)
    print(len(r),'alternatives including original and combined;',len(t),'forecasts',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    main(parser.parse_args().workers)
