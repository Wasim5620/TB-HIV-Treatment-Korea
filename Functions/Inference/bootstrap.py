"""Paired length-three circular blocks of standardized TB/HIV residuals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from study import Problem,reference,OUT,seeds,OBS,np,pd,comparison,paired

def run_one(job):
    i,c,z,counts,ix=job
    starts=[z,seeds()[1]]
    if i%20==0:starts.extend(seeds()[::2])
    p=Problem(c)
    try:f,w,ev,x=p.fit(initial=starts,y=counts)
    except ArithmeticError:f,w,ev,x=p.fit(y=counts)
    a,b=paired(c,w,x[-1])
    f.update(replicate=i,indices='.'.join(map(str,ix)),**comparison(a,b))
    return f,np.column_stack((a[2],b[2],b[0][:,0]-a[0][:,0]))

def main(workers,n):
    c,z=reference()
    row=pd.read_csv(OUT/'fit.csv').iloc[0]
    ev,x,ok=Problem(c).simulate(z)
    assert ok
    a,b=paired(c,z,x[-1])
    pred=ev[:,:2]
    sd=np.sqrt(pred+pred**2/np.array([row.phi_tb,row.phi_hiv]))
    residuals=(OBS-pred)/sd
    residuals-=residuals.mean(axis=0)
    rng=np.random.default_rng(20261215)
    idx=((rng.integers(0,15,(n,5,1))+np.arange(3))%15).reshape(n,15)
    jobs=[]
    for i,ix in enumerate(idx):
        sample=np.rint(pred+residuals[ix]*sd)
        assert sample.min()>0
        jobs.append((i,c,z,sample,ix))
    records=[];years=[]
    with ProcessPoolExecutor(workers) as pool:
        for f,annual in pool.map(run_one,jobs,chunksize=3):
            records.append(f)
            years.append(annual)
            if len(records)%50==0:print('Completed',len(records),'of',n,flush=True)
    t=pd.DataFrame(records)
    assert t.converged.all() and len(t)==n and len(t.replicate.unique())==n
    t.to_csv(OUT/'bootstrap.csv',index=False)
    annual=np.array(years)
    summary=pd.DataFrame(dict(year=np.arange(2026,2036),A=a[2],B=b[2],extra=b[0][:,0]-a[0][:,0]))
    for j,name in enumerate(('A','B','extra')):
        vals=np.quantile(annual[:,:,j],[.025,.50,.975],axis=0)
        for k,label in enumerate(['lo','median','hi']):summary[name+'_'+label]=vals[k]
    summary.to_csv(OUT/'projections.csv',index=False)
    pd.DataFrame(annual.reshape(-1,3),columns=['A','B','extra']).assign(replicate=np.repeat(np.arange(n),10),year=np.tile(summary.year,n)).to_csv(OUT/'annual_bootstrap.csv',index=False)
    report=t.select_dtypes(include='number').drop(columns=['replicate']).quantile([.025,.50,.975]).T
    report.columns=['lo','median','hi']
    report.to_csv(OUT/'bootstrap_ranges.csv')
    print(report.loc[['beta_T','cum_A','cum_B','extra','A35','B35']].to_string())
    print('Positive contrasts',(t.extra>0).sum(), 'Boundaries',t.boundary_parameters.value_counts().to_dict())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--n',type=int,default=300)
    opt=parser.parse_args()
    main(opt.workers,opt.n)
