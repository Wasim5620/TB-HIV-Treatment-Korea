"""Refit every nuisance mean and two NB sizes for each fixed grid point."""
from experiment import (Problem,OUT,KEYS,R,K,seeds,compare,rt,np,pd,ProcessPoolExecutor,argparse)
from scipy.stats import chi2
CUT=chi2.ppf(.95,1)
B="beta_T"

def grid(s,t,k,m):
    if k==R:
        pts=np.r_[.000001,.00001,.00002,.00003,.00004,.00005,.00006,.00007,.00008,.0001,.00015,
                  .0002,.0003,.0004,np.arange(.0005,.00261,.0001),.00175,.00265,.0027,.0028,.0029,.003,.0035,.004]
    elif k==K:
        pts=np.r_[0,.0005,.001,.0025,.005,.01,.015,.02,.025,.03,.035,.04,.045,.05,.055,.06,
                  np.arange(.065,.126,.0025),.14,.16,.18,.21,.25]
    elif s==10:
        pts=m+np.r_[0.,np.array([-.06,-.04,-.025,-.018,-.014,-.011,-.009,-.007,-.005,-.003,-.001]),
                     np.array([.001,.003,.005,.007,.009,.011,.014,.018,.025,.04,.06])]
    elif t in ["free","stock"]:
        pts=np.r_[.001,10.,25.,40.,50.,55.,60.,65.,70.,np.arange(75,276,10),270,280.,290.,300.,305.,310.,
                  315.,318.,320.,322.,324.,326.,328.,330.,333.,337.,342.,350.,360.,380.]
    else:
        d=np.array([.25,.5,1,1.5,2,2.5,3,4,5,6,7,8,9,10,12,15,18,22,26,32,40,60])
        if t=="constant":d=np.r_[d,80.,120.,180.,250.,310.]
        pts=np.maximum(.001,np.r_[m-d,m+d])
    return np.unique(np.r_[np.round(pts,10),m])

def at(job):
    s,t,k,target,z,obj=job
    p=Problem(s,t,fix={k:target})
    a=[z]
    if s>10:
        if k==R:
            b=np.interp(target,[.000001,.00006,.0004,.001,.00175,.0025,.003],[330,322,280,220,140,60,5])
        elif k==B:b=target
        else:b=300 if target<.06 else 120
        u=np.interp(b,[5,50,100,180,290,325],[.006,.007,.027,.043,.049,.049])
        r=np.interp(b,[5,50,100,180,290,310,322,340],[.00293,.00264,.00218,.00138,.00033,.00015,.000057,.00001])
        k0=np.interp(b,[0,180,280,310,322],[.08,.1,.086,.048,.00001])
        a.append([b,u,.214,.068,5500,k0,r])
        if t in ["free","stock","constant"] and (b>270 or k==K):
            a.extend([seeds(s)[0],seeds(s)[1]])
    else:
        a.append(seeds(s)[1])
    try:f,v,_,x,c,w=p.fit(initial=a)
    except ArithmeticError:f,v,_,x,c,w=p.fit()
    f.update(parameter=k,target=target,LR=2*(f["objective"]-obj),R_T35=rt(s,v),**compare(c,w,x[-1]))
    return f

def crossing(x1,x2,y1,y2):
    return x1+(CUT-y1)*(x2-x1)/(y2-y1)
def bounds(d):
    out=[]
    for (s,t,k),g in d.groupby(["states","trial","parameter"]):
        g=g.sort_values("target")
        x,y=g.target.values,g.LR.values
        idx=np.flatnonzero(y<=CUT)
        components=np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)
        for j,I in enumerate(components):
            l,r=I.min(),I.max()
            lo=x[l] if l==0 else crossing(x[l-1],x[l],y[l-1],y[l])
            hi=x[r] if r==len(x)-1 else crossing(x[r],x[r+1],y[r],y[r+1])
            z=g.iloc[I]
            out.append(dict(states=s,trial=t,parameter=k,part=j+1,lower=lo,upper=hi,
                touches_lower=l==0,touches_upper=r==len(x)-1,grid_points=len(g),
                min_extra_grid=z.extra.min(),max_extra_grid=z.extra.max(),
                min_rt_grid=z.R_T35.min(),max_rt_grid=z.R_T35.max()))
    return pd.DataFrame(out)

def run(workers):
    table=pd.read_csv(OUT/"summary.csv")
    jobs=[]
    for row in table.itertuples():
        s,t=row.states,row.trial
        if t not in ("free","stock","prior","korea","stock_korea","constant"):continue
        v=np.array([getattr(row,k) for k in KEYS[:5 if s==10 else 7]])
        for k in [B]+([R,K] if s>10 and t=="free" else []):
            jobs.extend([(s,t,k,point,v,row.objective) for point in grid(s,t,k,getattr(row,k))])
    print("Profile jobs",len(jobs),flush=True)
    result=[]
    with ProcessPoolExecutor(workers) as pool:
        for v in pool.map(at,jobs,chunksize=2):
            result.append(v)
            if len(result)%100==0:
                print(len(result),flush=True)
                pd.DataFrame(result).to_csv(OUT/"profiles.csv",index=False)
    d=pd.DataFrame(result)
    d.to_csv(OUT/"profiles.csv",index=False)
    z=bounds(d)
    z.to_csv(OUT/"support.csv",index=False)
    print(z.round(7).to_string(index=False))
    assert d.LR.min()>-1.e-4, "Investigate a better solution"
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=4)
    run(ap.parse_args().workers)
