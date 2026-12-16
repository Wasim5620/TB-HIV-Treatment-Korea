"""Profile two coordinates jointly after initializing along the one-dimensional ridge.
Run from the project root with python -B Study/Pairwise/Joint/compute.py.
"""
import os,sys,json,time
from pathlib import Path
sys.dont_write_bytecode=True
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'Model'
sys.path.insert(0,str(SRC))
from experiment import Problem,KEYS,seeds,OUT,np,pd,ProcessPoolExecutor
from concurrent.futures import as_completed
summary=pd.read_csv(OUT/'summary.csv').set_index(['states','trial'])
original=pd.read_csv(HERE.parents[1]/'Profiles'/'Deliverables'/'Profile_points.csv')
B,T,H,D,U,K,R=KEYS
# x, y, lower grid endpoint, upper endpoint, initial cross-ridge increment.
design={
'10-free':(B,T,11.7700,11.7858,.00032),
'11-free':(B,R,.001,300.,.000015),
'12-free':(B,R,10.,334.,.000015),
'10-stock':(H,D,.148,.281,.002),
'11-korea':(B,K,123.,154.,.0007),
'12-korea':(B,K,123.,162.,.0007),
'12-stock_korea':(B,K,124.,154.,.0007)
}
def unpack(m):
    s,t=m.split('-')
    return int(s),t
def grid(m):
    s,t=unpack(m)
    x,y,a,b,d=design[m]
    center=summary.loc[(s,t),x]
    if m=='11-free':vals=np.r_[np.linspace(.001,285,36),290,295,300,center]
    elif m=='12-free':vals=np.r_[10,15,20,25,30,np.arange(35,301,7.5),np.arange(300,334,2),center,334.]
    elif m=='10-free':vals=np.r_[np.linspace(a,center,15),np.linspace(center,b,15)]
    else:vals=np.r_[np.linspace(a,center,10),np.linspace(center,b,10)]
    return np.unique(vals)
def row(job):
    m,ix,v=job
    s,t=unpack(m)
    x,y,a,b,d=design[m]
    file=HERE/'rows'/f'{m}_{ix:03}.csv'
    if file.exists():
        q=pd.read_csv(file)
        if abs(q.iloc[0][x]-v)<1e-10 and q.converged.all():return m,ix,len(q)
    base=summary.loc[s,t]
    single=Problem(s,t,fix={x:v})
    assert y in single.names
    low,high=[arr[single.keys.index(y)] for arr in (single.lo,single.hi)]
    ref=original[(original.model==m)&(original.parameter==x)]
    near=ref.iloc[(ref[x]-v).abs().argmin()]
    unpackvec=lambda r:r[single.keys].to_numpy(dtype=float)
    center=unpackvec(base)
    if abs(v-base[x])<1.e-12:
        f,z=base,center
    elif abs(near[x]-v)<1e-11:
        f,z=near,unpackvec(near)
    else:
        initial=[unpackvec(near),center]
        if m=='12-free':initial.append(seeds(12)[1])
        f,z,*_=single.fit(initial=initial)
    y0=float(f[y])
    pts={}
    def at(w,initial):
        q=Problem(s,t,fix={x:v,y:w})
        f2,z2,*_=q.fit(initial=initial)
        lr=2*(f2['objective']-base.objective)
        if lr<-5e-5 or not np.isfinite(lr):raise ArithmeticError((job,w,lr))
        pts[w]=dict(model=m,row=ix,is_ridge=(w==y0),objective=f2['objective'],LR=max(0.,lr),converged=f2['converged'],starts=f2['starts'],successful_starts=f2['successful_starts'],boundary_parameters=f2['boundary_parameters'],**{k:f2[k] for k in q.keys+['phi_tb','phi_hiv']})
        return max(0.,lr),z2
    # Refit at the ridge, too, to verify equality with the conditional ML objective.
    lr0,z0=at(y0,[z,center])
    if abs(lr0-2*(f['objective']-base.objective))>1e-4:raise ArithmeticError(('ridge verification',job,lr0,2*(f['objective']-base.objective)))
    if lr0<=10.5:
        for sign,bound in [(-1,low),(1,high)]:
            if abs(bound-y0)<1.e-13: continue
            vv=min(abs(bound-y0),d)
            vals=[(y0,lr0)]
            for i in range(24):
                w=float(np.clip(y0+sign*vv,low,high))
                if w in pts:break
                lr,z1=at(w,[z0])
                vals.append((w,lr))
                if lr>=10.5 or w==bound:break
                # Sample across the ridge, then add a fit near each crossing.
                delta=max(lr-lr0,1.e-9)
                new=vv*np.sqrt(max(10.5-lr0,.5)/delta)/4.
                vv+=np.clip(new,.05*d,6*d)
            for L in (2.30,5.99,9.21):
                for (u,lu),(w,lw) in zip(vals,vals[1:]):
                    if lu<=L<=lw and min(L-lu,lw-L)>.012:
                        for j in range(2):
                            c=u+(w-u)*(L-lu)/(lw-lu)
                            if c in pts:break
                            lc,_=at(c,[z0])
                            if abs(lc-L)<.012:break
                            if lc<L:u,lu=c,lc
                            else:w,lw=c,lc
                        break
    data=pd.DataFrame(pts.values()).sort_values(y)
    data.to_csv(file,index=False)
    return m,ix,len(data)

if __name__=='__main__':
    (HERE/'rows').mkdir(exist_ok=True)
    jobs=[(m,ix,v) for m in design if m!='12-free' for ix,v in enumerate(grid(m))]
    start=time.perf_counter()
    done=0
    fails=[]
    workers=int(sys.argv[1]) if len(sys.argv)>1 else 1
    if workers==1:
        for n,j in enumerate(jobs,1):
            m,ix,k=row(j);done+=k
            if n%5==0 or n==len(jobs): print(n,len(jobs),done,round(time.perf_counter()-start,1),'s',flush=True)
        sys.exit()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        todo={pool.submit(row,j):j for j in jobs}
        for n,future in enumerate(as_completed(todo),1):
            try: m,ix,k=future.result();done+=k
            except Exception as e:print('ERROR',todo[future],repr(e),flush=True);fails.append(todo[future])
            if n%10==0 or n==len(jobs):print(n,len(jobs),done,round(time.perf_counter()-start,1),'s',flush=True)
    if fails:raise ArithmeticError(fails)
