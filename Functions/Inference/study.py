"""Reference calibration and treatment comparison. Mortality inputs use training windows only."""
from pathlib import Path
from dataclasses import replace,asdict
import json
import numpy as np
import pandas as pd
from model import (Inputs,KEYS,sim,validate,diagnosed,on_art,REPORT_NAMES,STATE_NAMES,
                   ALLOWED,TAGS,TT,TTH,IT,ITH,ET,LT,RT,ART,NEG)
from calibration import calibrate,art_schedule,data_and_observations
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'Results'
OUT.mkdir(exist_ok=True)
DATA,Y,OBS=data_and_observations()
BASE=Inputs(r0=.00240)
PY=(np.r_[BASE.initial_diagnosed,DATA['hiv_living_end'][:-1]]+DATA['hiv_living_end'])/2
assert np.allclose(BASE.initial_diagnosed+np.cumsum(OBS[:,1]-DATA['hiv_deaths']),DATA['hiv_living_end'])

def series(n):
    return DATA['births'][:n].copy(),DATA['background_mortality'][:n].copy(),art_schedule(Y[:n],Y[n-1])

def seeds():
    return np.array([[142.,.136,.215,.068,5500,.098],[95.,.18,.20,.066,5400,.08],
        [232.,.075,.27,.1,6200,.14],[317.,.14,.19,.045,5750,.02],
        [127.,.045,.185,.045,5900,.18],[70.,.32,.3,.14,5000,.15],
        [184.,.21,.22,.08,6500,.04]])

class Problem:
    def __init__(self,cfg,n=15,fix=None,steps=24):
        self.inputs=cfg
        self.n=n
        self.steps=steps
        self.series=series(n)
        self.lo=np.array([.001,.005,.015,0.,2500.,0.])
        self.hi=np.array([32/.035,.45,.7,1.2,12000.,.25])
        self.fix=dict(fix or {})
        # The externally specified steady fraction must also be held in every refit.
        self.fix['initial_untreated_tb_fraction']=cfg.end/(cfg.end+cfg.start)
        if not set(self.fix)<=set(KEYS):raise ValueError('Unknown fixed coordinate')
        self.ids=np.array([i for i,name in enumerate(KEYS) if name not in self.fix])
        self.names=[KEYS[i] for i in self.ids]
        self.base=np.array([self.fix.get(k,0.) for k in KEYS],float)
    def decode(self,w):
        z=self.base.copy()
        z[self.ids]=w
        return z
    def simulate(self,z):
        return sim(self.inputs,z,self.series,self.steps)
    def __call__(self,w):
        return self.simulate(self.decode(w))
    def fit(self,initial=None,y=None,fixed_size=None):
        if initial is None:initial=seeds()
        if y is None:y=OBS[:self.n]
        ii=self.ids
        starts=np.clip(np.atleast_2d(initial)[:,ii],self.lo[ii]+1e-10,self.hi[ii]-1e-10)
        f,w=calibrate(self,y,search=(self.names,self.lo[ii],self.hi[ii],starts),fixed_size=fixed_size)
        z=self.decode(w)
        e,x,ok=self.simulate(z)
        if not ok:raise ArithmeticError('Invalid solution')
        validate(e,x,self.series[0])
        assert np.isclose(x[0].sum(),self.inputs.population,rtol=0,atol=1.e-5)
        assert np.isclose(diagnosed(x)[0],self.inputs.initial_diagnosed)
        if not self.inputs.active_override:assert np.isclose(x[0,[TT,TTH]].sum(),self.inputs.treated)
        err=e[:,:2]-y
        f.update(dict(zip(KEYS,z)))
        f.update(train_end=int(Y[self.n-1]),fit_pct=100*np.sqrt(np.mean((err/y.mean(axis=0))**2)),
                 tb_rmse=np.mean(err[:,0]**2)**.5,hiv_rmse=np.mean(err[:,1]**2)**.5,
                 initial_untreated=x[0,[IT,ITH]].sum(),initial_treated=x[0,[TT,TTH]].sum(),
                 initial_active=x[0,[IT,ITH,TT,TTH]].sum(),initial_latent=x[0,LT].sum(),
                 initial_recent=x[0,ET].sum(),diag_end=diagnosed(x)[-1],ART_coverage_end=on_art(x)[-1]/diagnosed(x)[-1],
                 diagnosed_deaths_last5=e[-5:,4].sum(),care_deaths_first=e[0,19])
        return f,z,e,x

def rates(n,e=None):
    """Deduct deaths and time already accounted for under combined care."""
    result=[]
    for i in range(0,n,5):
        s=slice(i,min(i+5,n))
        deaths=DATA['hiv_deaths'][s].sum()
        exposure=PY[s].sum()
        if e is not None:
            deaths-=e[s,20].sum()
            exposure-=e[s,21].sum()
        if not 0<deaths<exposure:raise ValueError('Inconsistent registry input')
        result.append(deaths/exposure)
    return tuple(map(float,result+[result[-1]]*(3-len(result))))

def fit_eras(c=BASE,n=15,mode='adjusted',fix=None):
    """Iterate model-assisted crude rates and likelihood fit within the training window."""
    if mode not in ('constant','adjusted','crude'):raise ValueError(mode)
    if mode!='constant':c=replace(c,mortality_d=rates(n))
    f,z,e,x=Problem(c,n,fix).fit()
    for i in range(7):
        if mode!='adjusted':break
        target=rates(n,e)
        if np.max(np.abs(np.array(target)-c.mortality_d))<1.e-8:break
        c=replace(c,mortality_d=target)
        f,z,e,x=Problem(c,n,fix).fit(initial=[z,seeds()[0]])
    else:raise ArithmeticError('Mortality calibration did not stabilize')
    if mode=='adjusted':
        f,z,e,x=Problem(c,n,fix).fit(initial=np.vstack([z,seeds()]))
        assert max(abs(np.array(rates(n,e))-c.mortality_d))<2.e-7
    f.update(dict(zip(['mu1','mu2','mu3'],c.mortality_d)))
    return c,f,z,e,x

def forward(c,z,start,n=15,years=10,steps=24,check=True):
    arr=tuple(np.full(years,v[-1]) for v in series(n))
    e,x,ok=sim(c,z,arr,steps,start,n)
    if not ok:raise ArithmeticError('Invalid future trajectory')
    if check:validate(e,x,arr[0])
    N=x.sum(axis=(1,2))
    return e,x,e[:,0]*2.e5/(N[1:]+N[:-1])

def paired(c,z,start,steps=24,check=True):
    return [forward(replace(c,delayed=b),z,start,steps=steps,check=check) for b in (False,True)]

def comparison(a,b):
    e,x,ra=a
    f,y,rb=b
    v=(f-e).sum(axis=0)
    return dict(extra=v[0],early=v[8],late=v[9],ART_extra=v[6],ART_A=e[:,6].sum(),ART_B=f[:,6].sum(),
            untreated_extra=v[7],cum_A=e[:,0].sum(),cum_B=f[:,0].sum(),
            A30=ra[4],B30=rb[4],A35=ra[9],B35=rb[9],H35=e[-1,1],T_A=x[-1,[TT,TTH]].sum(),T_B=y[-1,[TT,TTH]].sum())

def reference():
    cfg=json.loads((OUT/'inputs.json').read_text(encoding='utf8'))
    cfg['mortality_d']=tuple(cfg['mortality_d'])
    return Inputs(**cfg),pd.read_csv(OUT/'fit.csv').iloc[0][KEYS].to_numpy(float)

def run():
    c,f,z,e,x=fit_eras()
    a,b=paired(c,z,x[-1])
    f.update(comparison(a,b))
    pd.DataFrame([f]).to_csv(OUT/'fit.csv',index=False)
    (OUT/'inputs.json').write_text(json.dumps(asdict(c),indent=2),encoding='utf8')
    print(f,flush=True)
    history=pd.DataFrame(dict(year=Y,tb_obs=OBS[:,0],tb=e[:,0],hiv_obs=OBS[:,1],hiv=e[:,1],
       death_obs=DATA['hiv_deaths'],death=e[:,4],
       living_obs=DATA['hiv_living_end'],living=diagnosed(x)[1:],
       ART=on_art(x)[1:],treated=x[1:,[TT,TTH]].sum(axis=(1,2))))
    history.to_csv(OUT/'history.csv',index=False)
    years=[];strata=[];events=[];mortality=[]
    for j,i in enumerate([0,5,10]):
        s=slice(i,i+5)
        mortality.append(dict(begin=Y[i],end=Y[i+4],registry_deaths=DATA['hiv_deaths'][s].sum(),
          registry_years=PY[s].sum(),joint_deaths=e[s,20].sum(),joint_years=e[s,21].sum(),
          crude=rates(15)[j],adjusted=c.mortality_d[j],model_deaths=e[s,4].sum()))
    pd.DataFrame(mortality).to_csv(OUT/'mortality.csv',index=False)
    for arm,when,ev,st in [('history',2011,e,x),('A',2026,a[0],a[1]),('B',2026,b[0],b[1])]:
        for h,vals in enumerate(st):
            row=dict(arm=arm,january=when+h)
            years.append(dict(**row,N=vals.sum(),**dict(zip(STATE_NAMES,vals.sum(axis=1)))))
            for i,lab in enumerate(STATE_NAMES):
                for g in ALLOWED[i]:strata.append(dict(**row,state=lab,group=TAGS[g],count=vals[i,g]))
        for h,vals in enumerate(ev):
            events.append(dict(arm=arm,year=when+h,**dict(zip(REPORT_NAMES,vals))))
    for name,rows in [('stocks',years),('strata',strata),('events',events)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    check=[]
    for steps in [24,48,96]:
        ee,xx,ok=sim(c,z,series(15),steps)
        assert ok
        validate(ee,xx,series(15)[0])
        stat=comparison(*paired(c,z,xx[-1],steps))
        check.append(dict(steps=steps,extra=stat['extra'],max_annual_gap=abs(ee[:,:2]-e[:,:2]).max()))
    pd.DataFrame(check).to_csv(OUT/'resolution.csv',index=False)
    print(check)

if __name__=='__main__':run()
