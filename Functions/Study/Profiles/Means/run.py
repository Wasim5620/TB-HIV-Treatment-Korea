"""Run with the project's .venv (python -B). New, conditional mean profiles."""
from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[2]/'Model'
sys.path.insert(0,str(SRC))
from experiment import Problem,KEYS,seeds,OUT,np,pd,ProcessPoolExecutor
from concurrent.futures import as_completed
summary=pd.read_csv(OUT/'summary.csv').set_index(['states','trial'])
models=[(s,t) for s in (12,11,10) for t in (['free','stock'] if s==10 else ['free','korea']+['stock_korea']*(s==12))]
cut=3.841458820694124
def profile(job):
    s,t,k=job
    file=HERE/f'{s}-{t}_{k}.csv'
    if file.exists():return file.stem+' exists'
    row=summary.loc[s,t]
    p=Problem(s,t)
    mle=row[p.keys].to_numpy(dtype=float)
    j=p.keys.index(k)
    x=mle[j]
    lo,hi=p.lo[j],p.hi[j]
    d=[0,.00024 if s==10 else (.0018 if s==12 else .003),.0028,.0012,75,.00062][j]
    alt=summary.loc[s,'korea'][p.keys].to_numpy(dtype=float) if s==12 and t=='free' else None
    pts={x:dict(states=s,trial=t,parameter=k,target=x,LR=0.,objective=row.objective,converged=True,**{n:row[n] for n in p.keys+['phi_tb','phi_hiv']})}
    loc={x:mle}
    def evaluate(v):
        if v in pts:return pts[v]['LR']
        near=min(loc,key=lambda value:abs(value-v))
        init=[loc[near]]
        if near!=x: init.append(mle)
        if alt is not None:init.append(alt)
        elif near==x:init.append(seeds(s)[1])
        q=Problem(s,t,fix={k:v})
        f,z,*_=q.fit(initial=init)
        l=2*(f['objective']-row.objective)
        if l<-.0001 or not np.isfinite(l):raise ValueError((job,v,l))
        loc[v]=z
        pts[v]=dict(states=s,trial=t,parameter=k,target=v,LR=max(0,l),objective=f['objective'],converged=f['converged'],**{n:f[n] for n in p.keys+['phi_tb','phi_hiv']})
        return max(0,l)
    for sign,b in [(-1,lo),(1,hi)]:
        if abs(x-b)<1e-10:continue
        delta=d
        prev=x
        for i in range(40):
            v=float(np.clip(prev+sign*delta,lo,hi))
            y=evaluate(v)
            if y>=8.1 or v==b:break
            prev=v
            delta*=1.18 if i<10 else 1.35
        for _ in range(4):
            vv=sorted([v for v in pts if (v-x)*sign>=0],reverse=sign<0)
            for a,c in zip(vv,vv[1:]):
                la,lc=pts[a]['LR'],pts[c]['LR']
                if la<cut and lc>=cut:
                    if min(abs(la-cut),abs(lc-cut))<.001:break
                    evaluate(a+(c-a)*np.clip((cut-la)/(lc-la),.07,.93))
                    break
            else:break
        for _ in range(2):
            vv=sorted([v for v in pts if (v-x)*sign>=0],reverse=sign<0)
            for a,c in zip(vv,vv[1:]):
                if min(pts[c]['LR'],8.1)-pts[a]['LR']>1.5:evaluate((a+c)/2)
    out=pd.DataFrame(pts.values()).sort_values('target')
    out.to_csv(file,index=False)
    return (file.stem,len(out),out.converged.all(),out.LR.iloc[0],out.LR.iloc[-1])
if __name__=='__main__':
    jobs=[(s,t,k) for s,t in models for k in Problem(s,t).names if k not in ('beta_T','r0') and not (t=='free' and k=='reactivation_decay')]
    print('Jobs',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        pending=[pool.submit(profile,job) for job in jobs]
        for f in as_completed(pending):
            try:print(f.result(),flush=True)
            except Exception as e:raise RuntimeError("Mean profile failed") from e
