"""Resample paired blocks of national residuals, holding each scenario's inputs fixed."""
from experiment import (Problem,OBS,OUT,KEYS,seeds,compare,rt,np,pd,ProcessPoolExecutor,argparse)
import time
CHOICES=[(10,"free"),(11,"free"),(12,"free"),(11,"korea"),(12,"korea"),(12,"stock_korea")]
def prepare(n):
    results=pd.read_csv(OUT/'summary.csv').set_index(['states','trial'])
    rng=np.random.default_rng(20261215)
    indices=((rng.integers(0,15,(n,5,1))+np.arange(3))%15).reshape(n,15)
    jobs=[]
    for s,t in CHOICES:
        row=results.loc[s,t]
        p=Problem(s,t)
        v=row[p.keys].to_numpy(float)
        mu=p.simulate(v)[0][:,:2]
        sd=np.sqrt(mu+mu**2/np.array([row.phi_tb,row.phi_hiv]))
        res=(OBS-mu)/sd
        res-=res.mean(axis=0)
        for i,ix in enumerate(indices):
            y=np.rint(mu+res[ix]*sd)
            assert y.min()>0
            jobs.append((i,s,t,v,y,ix))
    return sorted(jobs,key=lambda j:j[0])
def draw(job):
    i,s,t,v,y,ix=job
    p=Problem(s,t)
    choices=[v,seeds(s)[1]]
    if s==11 and t=="free":choices=[v,seeds(s)[2]]
    if s>10 and i%20==0:choices.extend(seeds(s)[::2])
    try:f,z,_,x,c,w=p.fit(initial=choices,y=y)
    except ArithmeticError:f,z,_,x,c,w=p.fit(y=y)
    f.update(replicate=i,indices=".".join(map(str,ix)),R_T35=rt(s,z),**compare(c,w,x[-1]))
    return f

def summary(b):
    rows=[]
    for (s,t),g in b.groupby(["states","trial"]):
        corr=g.beta_T.corr(g.r0,method="spearman") if s>10 and t=="free" else np.nan
        row=dict(states=s,trial=t,n=len(g),spearman=corr,below_one=(g.R_T35<1.).sum(),
                 positive=(g.extra>0).sum(),at_bound=g.boundary_parameters.fillna("").ne("").sum())
        for k in [*KEYS,"R_T35","extra","A35","B35"]:
            for key,val in zip(("lo","median","hi"),g[k].quantile([.025,.5,.975])):
                row[k+"_"+key]=val
        rows.append(row)
    return pd.DataFrame(rows)

def run(workers,n=300):
    jobs=prepare(n)
    print("Bootstrap jobs",len(jobs),flush=True)
    tic=time.monotonic()
    values=[]
    with ProcessPoolExecutor(workers) as pool:
        for v in pool.map(draw,jobs,chunksize=3):
            values.append(v)
            if len(values)%150==0 or len(values)==len(jobs):
                print(len(values),round(time.monotonic()-tic,1),flush=True)
                pd.DataFrame(values).to_csv(OUT/"bootstrap.csv",index=False)
    d=summary(pd.DataFrame(values))
    d.to_csv(OUT/"bootstrap_summary.csv",index=False)
    print(d[["states","trial","n","at_bound","below_one","spearman","beta_T_lo","beta_T_hi","extra_lo","extra_median","extra_hi"]].round(3).to_string(index=False))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--n",type=int,default=300)
    opts=ap.parse_args()
    run(opts.workers,opts.n)
