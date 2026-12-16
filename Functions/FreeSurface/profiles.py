"""One- and two-dimensional likelihood surfaces with full NB nuisance refits."""
from study import (np,pd,fit,starts,vector,OUT,KEYS,LO,HI,OBS,rtb)
from concurrent.futures import ProcessPoolExecutor
import argparse
from time import monotonic

def guesses(name,t):
    if name=='beta_T':b=t
    elif name=='r0':b=max(18,min(323,322-101000*t))
    else:b=max(12,min(322,193*t))
    u=np.interp(b,[10,50,100,180,290,325],[.006,.007,.027,.043,.049,.049])
    r=np.interp(b,[10,50,100,180,280,310,322,335],[.00293,.00264,.00218,.00138,.000416,.000147,.000057,.000015])
    k=np.interp(b,[0,180,280,310,322],[.08,.1,.086,.048,.00001])
    return np.vstack([[b,u,.214,.068,5500,k,r],starts()[0],starts()[1],starts()[2]])
def run1(job):
    name,t=job
    fixed={name:t} if name!='R_T35' else None
    init=guesses(name,t)
    if name=='R_T35':
        for z in init:
            b=t/rtb(1.,z[-1],z[-2])
            z[1]=min(z[1],8./b)
    f,_,_,_=fit(fix=fixed, target=t if fixed is None else None,initial=init)
    return dict(parameter=name,target=t,**f)

def run2(job):
    beta,r,z=job
    initial=z.copy()
    initial[-2]=np.clip(z[-2]+30*(r-z[-1]),0.00001,.249)
    init=[initial]
    if beta>285 and r<.00036: init.append(starts()[0])
    try:
        f,_,_,_=fit(fix={'r0':r,'beta_T':beta},initial=init)
    except ArithmeticError:
        f,_,_,_=fit(fix={'r0':r,'beta_T':beta},initial=starts())
    return f

def jobs2(d):
    for r in d.query("parameter=='beta_T'").to_dict('records'):
        b=r['beta_T']
        if b>355 or b<10:continue
        vec=vector(r)
        # Cover the broad plane and add points on either side of its narrow low-loss path.
        grid=np.r_[.000001,.000035,.00008,.00015,np.arange(.00025,.00376,.00025),.004,
                   vec[-1]+np.array([-.0002,-.0001,-.00005,-.00002,0.,.00002,.00005,.00010,.00020])]
        for rate in np.unique(np.round(np.clip(grid,LO[-1],HI[-1]),11)):
            yield b,rate,vec

def main(workers,resume=False):
    free=pd.read_csv(OUT/'anchors.csv').set_index('spec').loc['12_free']
    grid={'beta_T':np.unique(np.r_[1.5,10,25,40,50,55,60,65,70,np.arange(75,276,12.5),280,290,300,305,310,315,318,320,free.beta_T,324,326,328,330,335,340,350,355,370]),
          'r0':np.unique(np.r_[.000001,.00001,.00002,.00003,.00004,.00005,free.r0,.00007,.00008,.0001,.00012,.00015,.0002,.00025,.0003,.0004,np.arange(.0005,.00261,.0001),.00265,.0027,.00275,.0028,.0029,.003,.0032,.0036,.004]),
          'R_T35':np.unique(np.r_[.25,.3,.35,.4,.45,.5,np.arange(.55,1.96,.05),1.,free.R_T35,2.1,2.25])}
    tic=monotonic()
    with ProcessPoolExecutor(workers) as pool:
        rows=[]
        if resume:
            d=pd.read_csv(OUT/'profiles.csv')
            if len(d)!=sum(len(v) for v in grid.values()):raise ValueError('Incomplete 1D grids')
        for k,points in ({} if resume else grid).items():
            for row in pool.map(run1,[(k,v) for v in points]):
                rows.append(row)
            d=pd.DataFrame(rows)
            d['LR']=2*(d.objective-free.objective)
            d.to_csv(OUT/'profiles.csv',index=False)
            print(k,len(points),'min LR',d.LR.min(),'elapsed',monotonic()-tic,flush=True)
        rows=[]
        jobs=list(jobs2(d))
        if resume and (OUT/'surface.csv').exists():
            rows=pd.read_csv(OUT/'surface.csv').to_dict('records')
            for r,(b,k,_) in zip(rows,jobs):
                assert np.isclose(r['beta_T'],b) and np.isclose(r['r0'],k)
        for row in pool.map(run2,jobs[len(rows):],chunksize=3):
            rows.append(row)
            if len(rows)%100==0:
                print(len(rows),'of',len(jobs),'elapsed',monotonic()-tic,flush=True)
                pd.DataFrame(rows).to_csv(OUT/'surface.csv',index=False)
        m=pd.DataFrame(rows)
        m['LR']=2*(m.objective-free.objective)
        m.to_csv(OUT/'surface.csv',index=False)
        print('Surface',len(m),'min LR',m.LR.min(),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    main(a.workers,a.resume)
