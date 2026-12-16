"""Full profile likelihoods for the two negative-binomial size parameters.
From the archive root use python -B Study/Profiles/Dispersion/profile_dispersion.py
Keeps every fixed input of the selected fit in place. Only new local CSVs are written.
"""
import os,sys,math,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for e in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[e]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'Model'
sys.path.insert(0,str(SRC))
import experiment as run
import calibration as cal
import numpy as np, pandas as pd
from scipy.stats import chi2
FREE_UPDATE=cal.update_sizes
CUT=float(chi2.ppf(.95,1))
SUM=pd.read_csv(SRC/'Results'/'summary.csv').set_index(['states','trial'])
NAMES=['phi_tb','phi_hiv']
MODELS=['10-stock','10-free','11-korea','11-free','12-korea','12-free','12-stock_korea']
def solve_profile(task):
    m,param=task
    state,trial=m.split('-',1)
    state=int(state)
    ref=SUM.loc[(state,trial)]
    p=run.Problem(state,trial)
    z0=np.array([ref[k] for k in p.keys])
    which=NAMES.index(param)
    v0=ref[param]
    result=[]
    def point(value,start,alternate=False):
        # The original fitter alternates deviance least squares for the epidemic
        # means and bounded NB size estimation. Conditional size updates here
        # optimize the other disease only. The first step is just a warm start.
        def constrained(y,mean,wt):
            sizes=np.empty(2)
            sizes[which]=value
            free=1-which
            sizes[free]=FREE_UPDATE(y[:,[free]],mean[:,[free]],wt[:,[free]])[0]
            return sizes
        starts=[start]
        if not np.array_equal(start,z0):starts.append(z0)
        if alternate:
            if state==12 and trial=='free':
                starts.append(np.array([SUM.loc[(state,'korea'),k] for k in p.keys]))
            else:starts.append(run.seeds(state)[1 if state==10 or (state==12 and trial!='free') else 0])
        cal.update_sizes=constrained
        try:
            try:f,z,e,*_=p.fit(initial=starts)
            except ArithmeticError:f,z,e,*_=p.fit()
        finally:cal.update_sizes=FREE_UPDATE
        assert f[param]==value and f['converged']
        phi=np.array([f[k] for k in NAMES])
        obj=cal.negative_binomial_loss(run.OBS,e[:,:2],phi).sum()
        assert abs(f['objective']-obj)<1e-6
        lr=2*(obj-ref.objective)
        assert lr>-1e-4,(task,value,lr)
        row=dict(model=m,parameter=param,target=value,LR=lr,objective=obj,MLE=v0,converged=f['converged'],starts=f['starts'],
            successful_starts=f['successful_starts'],optimizer_cycles=f['optimizer_cycles'],boundary_parameters=f['boundary_parameters'],
            phi_tb=phi[0],phi_hiv=phi[1],**dict(zip(p.keys,z)))
        result.append(row)
        return lr,z
    lr,zbest=point(v0,z0,True)
    assert abs(lr)<1e-4
    for direction in [-1,1]:
        z=zbest
        prevlr=0
        last=v0
        for n in range(1,100):
            value=float(np.clip(v0*np.exp(.1*n*direction),np.exp(cal.SIZE_LO),np.exp(cal.SIZE_HI)))
            lr,z=point(value,z,alternate=n%4==0 or (state==12 and trial=='free'))
            if prevlr<CUT<lr:
                # Add two evaluations to sharpen the support crossing.
                left,lo=last,prevlr
                right,hi=value,lr
                for _ in range(2):
                    if min(abs(CUT-lo),abs(CUT-hi))<1e-5:break
                    val=left+(right-left)*(CUT-lo)/(hi-lo)
                    new,_=point(val,z,alternate=True)
                    if new>CUT:right,hi=val,new
                    else:left,lo=val,new
            if lr>=8.2 or value==last or value<=.50000001 or value>=49999.999:break
            prevlr,last=lr,value
    d=pd.DataFrame(result).sort_values('target')
    assert len(d)==d.target.nunique()
    assert d.LR.iloc[0]>CUT and d.LR.iloc[-1]>CUT
    idx=np.flatnonzero(d.LR.to_numpy()<=CUT)
    assert np.all(np.diff(idx)==1)
    d.to_csv(HERE/(m+'_'+param+'.csv'),index=False)
    print('Finished',m,param,len(d),flush=True)
    return len(d)
def summarize():
    files=[pd.read_csv(HERE/(m+'_'+k+'.csv')) for m in MODELS for k in NAMES]
    d=pd.concat(files,ignore_index=True)
    d.to_csv(HERE/'dispersion.csv',index=False)
    rows=[]
    for (m,k),g in d.groupby(['model','parameter']):
        x=g.target.to_numpy()
        y=g.LR.to_numpy()
        idx=np.flatnonzero(y<=CUT)
        def cross(i,j):return x[i]+(CUT-y[i])*(x[j]-x[i])/(y[j]-y[i])
        rows.append(dict(model=m,parameter=k,estimate=g.MLE.iloc[0],lower=cross(idx[0],idx[0]-1),upper=cross(idx[-1],idx[-1]+1),points=len(g),min_LR=min(y)))
    s=pd.DataFrame(rows)
    s.to_csv(HERE/'dispersion_support.csv',index=False)
    print(s.round(5).to_string(index=False))
if __name__=='__main__':
    start=time.perf_counter()
    tasks=[(m,k) for m in MODELS for k in NAMES if '--resume' not in sys.argv or not (HERE/(m+'_'+k+'.csv')).exists()]
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(solve_profile,tasks,chunksize=1))
    summarize()
    print('Elapsed seconds',round(time.perf_counter()-start,1))

