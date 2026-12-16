"""Conditional parameter restrictions in three nested ODE formulations."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import pandas as pd
import numpy as np
from calibration import data_and_observations,art_schedule,calibrate,project
from model import Inputs,Simulation,NAMES,LOW,HIGH,validate,IT,ITH,ET,LT

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"Results"
FIG=ROOT/"Figures"
for p in OUT,FIG: p.mkdir(exist_ok=True)
DATA,Y,OBS=data_and_observations()
BASE=Inputs(hazard_mapping=True,reactivation_trend=True)
RATE=.00175
N2010=36305-678
H0=12370.19-BASE.diagnosed_0
T=NAMES[1]
H=NAMES[4]
K="reactivation_decay"
R="r0"
KEYS=list(NAMES)+[K,R]
ALL={10:Inputs(latency=False,recent_years=0),11:replace(BASE,recent_years=0),12:BASE}

def initial_share(c,m=1.):
    joint=c.joint_active_0*c.joint_tb_end/(c.joint_tb_start+c.joint_tb_end)
    return (m*N2010/c.tb_start-joint)/(c.tb_active_0-c.joint_active_0)

def scenarios(s):
    c=ALL[s]
    u=initial_share(c)
    g={"free":{}, "stock":{T:u}, "hiv":{H:H0}, "stocks":{T:u,H:H0},
       "stock90":{T:initial_share(c,.9)}, "stock110":{T:initial_share(c,1.1)},
       "flow":{T:initial_share(config(s,"flow"))}}
    if s>10:
        g.update(prior={R:.0004}, korea={R:RATE}, stock_korea={T:u,R:RATE},
                 stocks_korea={T:u,H:H0,R:RATE}, constant={K:0.}, flat_korea={R:RATE,K:0.},
                 low={R:.001},high={R:.0025},stock_prior={T:u,R:.0004})
    return g

def config(s,trial):
    c=ALL[s]
    if trial=="flow":
        return replace(c,tb_active_0=N2010*(1/c.tb_start+1/c.tb_end))
    return c

def series(n):
    return DATA["births"][:n],DATA["background_mortality"][:n],art_schedule(Y[:n],int(Y[n-1]))
def last(n): return tuple(a[-1] for a in series(n))

def seeds(s):
    if s==10:
        return np.array([[11.78,.047,.214,.067,5500],[12.8,.10,.32,.22,9000],[10.5,.025,.2,.06,5000]])
    return np.array([[b,u,.214,.068,5500,k,r] for b,u,k,r in
        [(320,.049,.001,.00006),(110,.028,.096,.00208),(280,.049,.084,.00042),
         (190,.044,.1,.0013),(50,.008,.08,.00264),(305,.05,.055,.0002),(4,.048,.083,.0028)]])

class Problem:
    def __init__(self,s,trial,n=15,fix=None,steps=24):
        self.s=s
        self.n=n
        self.trial=trial
        self.inputs=config(s,trial)
        self.sim=Simulation(*series(n),inputs=self.inputs,steps=steps)
        self.fix={**scenarios(s)[trial],**(fix or {})}
        self.lo,self.hi=LOW.copy(),HIGH.copy()
        if s>10:
            self.lo=np.r_[.001,LOW[1:],0.,1.e-6]
            self.hi=np.r_[32/.035,HIGH[1:],.25,.004]
        self.keys=KEYS[:len(self.lo)]
        self.ids=np.array([i for i,k in enumerate(self.keys) if k not in self.fix])
        self.names=[self.keys[i] for i in self.ids]
        self.base=np.array([self.fix.get(k,0.) for k in self.keys],float)
    def decode(self,w):
        z=self.base.copy()
        z[self.ids]=w
        return z
    def simulate(self,z):
        if self.s>10:
            self.sim.inputs=replace(self.inputs,reactivation=z[-1])
            self.sim.params[-1]=z[-1]
            return self.sim(z[:-1])
        return self.sim(z)
    def __call__(self,w):
        return self.simulate(self.decode(w))
    def fit(self,initial=None,y=None):
        if initial is None:initial=seeds(self.s)
        if y is None:y=OBS[:self.n]
        idx=self.ids
        guesses=np.clip(np.atleast_2d(initial)[:,idx],self.lo[idx]+1.e-10,self.hi[idx]-1.e-10)
        f,w=calibrate(self,y,search=(self.names,self.lo[idx],self.hi[idx],guesses))
        z=self.decode(w)
        e,x,ok=self.simulate(z)
        if not ok or np.any(z<self.lo-1.e-8) or np.any(z>self.hi+1.e-8):raise ArithmeticError("Fit outside domain")
        validate(e,x,self.sim.births)
        cfg=self.sim.inputs
        v=z[:-1] if self.s>10 else z
        err=e[:,:2]-y
        f.update(states=self.s,trial=self.trial,train_end=Y[self.n-1],fixed=",".join(self.fix),
                 free_mean=len(idx),initial_active=cfg.tb_active_0,initial_untreated=x[0,[IT,ITH]].sum(),
                 initial_recent=x[0,ET].sum(),initial_remote=x[0,LT].sum(),
                 fit_pct=100*np.sqrt(np.mean((err/y.mean(axis=0))**2)),
                 tb_fit_rmse=np.sqrt(np.mean(err[:,0]**2)),hiv_fit_rmse=np.sqrt(np.mean(err[:,1]**2)),
                 **dict(zip(self.keys,z)))
        return f,z,e,x,cfg,v

def compare(cfg,v,start,factor=1.,steps=24):
    theta=v.copy()
    theta[0]*=factor
    a,_,ra=project(cfg,theta,start,last(15),steps=steps)
    b,_,rb=project(replace(cfg,art_tb_delayed=True),theta,start,last(15),steps=steps)
    return dict(extra=(b[:,0]-a[:,0]).sum(),cum_A=a[:,0].sum(),cum_B=b[:,0].sum(),
                A35=ra[-1],B35=rb[-1],A30=ra[4],B30=rb[4])
def rt(s,z):
    mu=last(15)[1]
    c=ALL[s]
    q=1.
    if s>10:
        r=z[-1]*np.exp(-24*z[-2])
        q=(c.rapid_fraction+(1-c.rapid_fraction)*r/(mu+r))/(1+mu*c.recent_years)
    return z[0]*q/(mu+c.tb_start*(1-c.tb_failure_fraction))

def diagnostics(problem,z,f,e):
    """Local mean sensitivities under NB variance; unit column lengths for angles."""
    cols=[]
    scale=np.sqrt(e[:,:2]+e[:,:2]**2/np.array([f['phi_tb'],f['phi_hiv']]))
    for j in problem.ids:
        h=1.e-6*(problem.hi[j]-problem.lo[j])
        l=z.copy()
        r=z.copy()
        l[j]=max(problem.lo[j],z[j]-h)
        r[j]=min(problem.hi[j],z[j]+h)
        diff=problem.simulate(r)[0][:,:2]-problem.simulate(l)[0][:,:2]
        cols.append((diff/(r[j]-l[j])/scale).ravel())
    J=np.column_stack(cols)
    J=J/np.linalg.norm(J,axis=0)
    sv=np.linalg.svd(J,compute_uv=False)
    inv=np.linalg.pinv(J.T@J,rcond=1.e-14)
    corr=inv/np.sqrt(np.outer(inv.diagonal(),inv.diagonal()))
    rows=[dict(states=problem.s,trial=problem.trial,first=a,second=b,local_corr=corr[i,j])
          for i,a in enumerate(problem.names) for j,b in enumerate(problem.names) if j>i]
    f.update(condition=sv[0]/sv[-1],min_sv=sv[-1],local_rank=np.linalg.matrix_rank(J),
             beta_r_corr=corr[0,problem.names.index(R)] if R in problem.names else np.nan)
    return rows

def task(job):
    s,t,n=job
    p=Problem(s,t,n)
    f,z,e,x,c,v=p.fit()
    pred=[]
    corr=[]
    if n<15:
        b=project(c,v,x[-1],last(n),years=1,elapsed=n)[0][0,:2]
        d=b-OBS[n]
        pred.append(dict(states=s,trial=t,origin=Y[n-1],target=Y[n],pred_tb=b[0],pred_hiv=b[1],
                   obs_tb=OBS[n,0],obs_hiv=OBS[n,1],err_tb=d[0],err_hiv=d[1],
                   norm2=np.mean((d/OBS[:n].mean(axis=0))**2)))
    else:
        f.update(compare(c,v,x[-1]),R_T35=rt(s,z))
        for m,k in [(.99,"minus1_pct"),(1.01,"plus1_pct")]:
            f[k]=100*(compare(c,v,x[-1],m)["extra"]/f["extra"]-1)
        corr=diagnostics(p,z,f,e)
    return f,pred,corr

def run(workers):
    jobs=[(s,t,n) for s in ALL for t in scenarios(s) for n in range(15,8,-1)]
    print("Calibration jobs",len(jobs),flush=True)
    task((10,"free",15))
    with ProcessPoolExecutor(workers) as pool:
        values=list(pool.map(task,jobs))
    fits=pd.DataFrame([a for a,_,_ in values])
    rolling=pd.DataFrame([p for _,preds,_ in values for p in preds])
    corr=pd.DataFrame([p for _,_,pairs in values for p in pairs])
    rows=[]
    for (s,t),g in rolling.groupby(["states","trial"]):
        assert len(g)==6 and (g.target==g.origin+1).all()
        rows.append(dict(states=s,trial=t,rolling_pct=100*np.sqrt(g.norm2.mean()),
            tb_roll_rmse=np.sqrt(np.mean(g.err_tb**2)),hiv_roll_rmse=np.sqrt(np.mean(g.err_hiv**2)),
            tb_bias=g.err_tb.mean(),tb_over=(g.err_tb>0).sum()))
    results=fits[fits.train_end==2025].merge(pd.DataFrame(rows),on=["states","trial"])
    ref=results[results.trial=="free"].set_index("states").objective
    results["LR_vs_free"]=2*(results.objective-results.states.map(ref))
    results.loc[results.trial=="flow","LR_vs_free"]=np.nan
    for d,file in [(fits,"fits"),(rolling,"predictions"),(corr,"local_correlations"),(results,"summary")]:
        d.to_csv(OUT/(file+".csv"),index=False)
    print(results[["states","trial","free_mean","fit_pct","rolling_pct","beta_T","r0","extra","R_T35","LR_vs_free","boundary_parameters"]].round(5).to_string(index=False))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=4)
    run(ap.parse_args().workers)
