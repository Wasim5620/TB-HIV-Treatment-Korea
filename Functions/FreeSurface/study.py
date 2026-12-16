"""Re-estimate the 12-state model. Hours and paths are independent of the launch directory."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]/"Model"))
from model import Inputs,Simulation,validate,LT,ET,NAMES,LOW,HIGH
from calibration import calibrate,project,data_and_observations,art_schedule
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"Results"
FIG=ROOT/"Figures"
for d in (OUT,FIG): d.mkdir(exist_ok=True)
DATA,YEARS,OBS=data_and_observations()
CFG=Inputs(reactivation_trend=True,hazard_mapping=True)
WAIT=365.25/CFG.tb_start
KEYS=list(NAMES)+["reactivation_decay","r0"]
LO=np.r_[.001,LOW[1:],0.,.000001]
HI=np.r_[32/.035,HIGH[1:],.25,.004]
POP=pd.read_csv(ROOT.parent/'Model'/'data'/'resident_population.csv').set_index('year').iloc[:,0]
HISTPOP=(POP.loc[YEARS-1].to_numpy()+POP.loc[YEARS].to_numpy())/2
BENCH=OBS[4,0]/HISTPOP[4]*1e5*np.array([.20,.10])
def history_inputs(n=15):
    return DATA['births'][:n],DATA['background_mortality'][:n],art_schedule(YEARS[:n],int(YEARS[n-1]))
LAST=tuple(a[-1] for a in history_inputs())
def vector(row):
    return np.array([row[k] for k in KEYS],float)

def rtb(b,r0,k,t=24,mu=LAST[1],cfg=CFG):
    r=r0*np.exp(-k*t)
    prob=(cfg.rapid_fraction+(1-cfg.rapid_fraction)*r/(r+mu))/(1+cfg.recent_years*mu)
    return b*prob/(mu+cfg.tb_start*(1-cfg.tb_failure_fraction))

def rhiv(v,t=24,art=LAST[2]):
    d,h=CFG.diagnosis,CFG.hiv_death
    return v[2]*np.exp(-v[3]*t)*(1+d/(art+h))/(d+h)

def simulate(z,n=15,steps=24):
    cfg=replace(CFG,reactivation=z[-1])
    model=Simulation(*history_inputs(n),steps=steps,inputs=cfg)
    e,x,ok=model(z[:-1])
    if not ok: raise ArithmeticError("Invalid trajectory")
    validate(e,x,model.births)
    return cfg,e,x

def forecast(z,x,cfg,arm='A',delay=WAIT,enrol=0.,steps=24):
    c=(replace(cfg,existing_wait_days=delay) if arm=='A' else
       replace(cfg,art_tb_delayed=True,art_tb_start_delay_days=delay))
    return project(c,z[:-1],x[-1],LAST,steps=steps,enrollment=enrol)

def outputs(z,x,cfg,steps=24):
    a,_,ra=forecast(z,x,cfg,steps=steps)
    b,_,rb=forecast(z,x,cfg,'B',steps=steps)
    return dict(R_T35=rtb(z[0],z[-1],z[-2]),R_H35=rhiv(z),
                extra=(b[:,0]-a[:,0]).sum(),A=a[:,0].sum(),B=b[:,0].sum(),
                A30=ra[4],B30=rb[4],A35=ra[-1],B35=rb[-1],
                early35=a[-1,10]/a[-1,0],E_L2016=x[5:7,[ET,LT]].sum()/x[5:7].sum())

def starts():
    return np.asarray([[b,u,.214,.068,5500,k,r] for b,u,k,r in
         [(320,.049,.001,.00006),(110,.028,.096,.00208),(280,.049,.084,.00042),
          (190,.044,.1,.0013),(50,.008,.08,.00264),(305,.05,.055,.0002)]])
class Search:
    """Use fixed coordinates or reparameterise beta by the frozen TB index in 2035."""
    def __init__(self,n=15,fix=None,target=None):
        self.inputs=CFG
        self.sim=Simulation(*history_inputs(n),inputs=CFG)
        self.base=np.zeros(7)
        self.target=target
        ids=list(range(7))
        for name,value in (fix or {}).items():
            j=KEYS.index(name)
            self.base[j]=value
            ids.remove(j)
        if target is not None: ids.remove(0)
        self.cols=np.asarray(ids)
    def decode(self,w):
        z=self.base.copy()
        z[self.cols]=w
        if self.target is not None:
            z[0]=self.target/rtb(1.,z[-1],z[-2])
        return z
    def __call__(self,w):
        z=self.decode(w)
        self.sim.inputs=replace(CFG,reactivation=z[-1])
        self.sim.params[-1]=z[-1]
        return self.sim(z[:-1])
    def fit(self,y,initial):
        i=self.cols
        s=np.clip(np.atleast_2d(initial)[:,i],LO[i]+1.e-10,HI[i]-1.e-10)
        box=([KEYS[j] for j in i],LO[i],HI[i],s)
        f,w=calibrate(self,y,search=box)
        z=self.decode(w)
        f.update(dict(zip(KEYS,z)))
        if np.any(z<LO-1e-8) or np.any(z>HI+1e-8): raise ArithmeticError('Bound violation')
        return f,z

def fit(n=15,y=None,fix=None,target=None,initial=None,details=True):
    if y is None:y=OBS[:n]
    if initial is None:initial=starts()
    obj=Search(n,fix,target)
    f,z=obj.fit(y,initial)
    cfg,e,x=simulate(z,n)
    f["NRMSE"]=100*np.sqrt(np.mean(((e[:,:2]-y)/y.mean(axis=0))**2))
    if n==15 and details:f.update(outputs(z,x,cfg))
    return f,z,e,x

def anchor(spec):
    for key,fix in [('12_free',None),('12',{'r0':.0004}),('12_beta_100.0',{'beta_T':100.}),('12_beta_280.0',{'beta_T':280.})]:
        if spec==key:return fix
    raise KeyError(spec)

def anchors():
    ref=pd.read_csv(ROOT/'data'/'controls.csv',dtype={'spec':str})
    rows=[]
    for row in ref.itertuples():
        s=row.spec
        f,z,e,x=fit(fix=anchor(s))
        np.testing.assert_allclose([f['objective'],f['extra']],[row.objective,row.matched_median],rtol=2e-4)
        rows.append(dict(spec=s,**f))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'anchors.csv',index=False)
    print(table[['spec','beta_T','r0','reactivation_decay','objective','extra','A35','R_T35']].to_string(index=False),flush=True)
    return table
if __name__=="__main__": anchors()
