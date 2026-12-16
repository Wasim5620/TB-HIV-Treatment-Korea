"""Add the 10-compartment fixed-fraction refits to the six saved bootstrap series.

Run in the existing project with the virtual environment's Python and -B.
The model and resampling routines are imported unchanged. No project output
other than the files in this script's own directory is written.
"""
from pathlib import Path
import os,sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / 'Model'
sys.dont_write_bytecode = True
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['NUMBA_CACHE_DIR'] = str(HERE/'_cache')
sys.path.insert(0, str(SRC))
import bootstrap as engine
from experiment import Problem,np,pd,OUT,ProcessPoolExecutor
N = 300
order = ['10-free','10-stock','11-free','11-korea','12-free','12-korea','12-stock_korea']
phis = ['phi_tb','phi_hiv']

def read(path):
    return pd.read_csv(path, float_precision='round_trip')

def main():
    saved = read(OUT/'bootstrap.csv')
    original = saved[(saved.states==10)&(saved.trial=='free')].sort_values('replicate')
    assert len(original)==N
    expected = original.indices.tolist()
    engine.CHOICES=[(10,'stock'),(10,'free')]
    jobs=engine.prepare(N)
    fit_jobs=[j for j in jobs if j[2]=='stock']
    assert len(fit_jobs)==N and all('.'.join(map(str,j[5])) == expected[j[0]] for j in jobs)
    controls=[j for j in jobs if j[2]=='free' and j[0] in [0,149,299]]
    print('Checking original refits and fitting 300 matched 10-stock datasets',flush=True)
    controls_results = [engine.draw(j) for j in controls]
    checked = Problem(10,'free').names+phis+['objective','R_T35','extra']
    for row in controls_results:
        check=original.iloc[row['replicate']]
        actual=np.array([row[k] for k in checked])
        target=check[checked].to_numpy(float)
        print('Control',row['replicate'],'max relative deviation',np.max(abs(actual/target-1.)),
              'objective difference',abs(row['objective']-check.objective),flush=True)
        np.testing.assert_allclose(actual,target,rtol=1.e-4,atol=1e-8)
        assert abs(row['objective']-check.objective)<1.e-6
    print('Three control refits reproduced',flush=True)
    if '--verify-only' not in sys.argv:
        out=[]
        with ProcessPoolExecutor(3) as pool:
            for r in pool.map(engine.draw,fit_jobs,chunksize=3):
                out.append(r)
                if len(out)%75==0: print('Completed',len(out),flush=True)
        fresh=pd.DataFrame(out).reindex(columns=saved.columns)
        fresh.to_csv(HERE/'bootstrap_10_stock.csv',index=False)
    # Read the new series through the same parser so empty boundary strings
    # have exactly the same representation as in the six original series.
    fresh=read(HERE/'bootstrap_10_stock.csv')
    allrows=pd.concat([saved,fresh],ignore_index=True)
    allrows['model']=allrows.states.astype(str)+'-'+allrows.trial
    assert sorted(allrows.model.unique())==sorted(order)
    allrows=allrows.sort_values(['model','replicate']).reset_index(drop=True)
    assert allrows.shape[0]==N*7
    checks=[]
    mainfit=read(OUT/'summary.csv').set_index(['states','trial'])
    for name in order:
        g=allrows[allrows.model==name]
        assert g.replicate.tolist()==list(range(N))
        assert g.indices.tolist()==expected
        s,t=name.split('-',1)
        s=int(s)
        p=Problem(s,t)
        row=mainfit.loc[s,t]
        assert (g.free_mean==len(p.names)).all()
        assert (g.parameter_count==len(p.names)+2).all()
        assert np.isfinite(g[p.keys+phis+['objective','R_T35','extra']].to_numpy(float)).all()
        assert (g[phis]>0).all().all()
        assert (g[p.keys].to_numpy(float)>=p.lo-1e-8).all() and (g[p.keys].to_numpy(float)<=p.hi+1e-8).all()
        for param,value in p.fix.items():
            np.testing.assert_allclose(g[param],value,atol=1e-12,rtol=0)
        assert all(g[k].nunique()>1 for k in p.names+phis)
        assert (g.converged==True).all() and (g.successful_starts>=1).all()
        np.testing.assert_allclose(g.cum_B-g.cum_A,g.extra,atol=1e-6,rtol=1e-7)
        vals=g[p.names+phis]
        cor=vals.corr(method='spearman')
        assert np.isfinite(cor.to_numpy()).all()
        (i,j)=max(((i,j) for i in range(len(cor)) for j in range(i+1,len(cor))),key=lambda p:abs(cor.iloc[p[0],p[1]]))
        checks.append(dict(model=name, n=len(g),converged=g.converged.sum(),
                           below_one=(g.R_T35<1).sum(),at_bound=g.boundary_parameters.fillna('').ne('').sum(),
                           free_means=len(p.names),pairs=len(cor)*(len(cor)-1)//2,
                           first=vals.columns[i],second=vals.columns[j],spearman=cor.iloc[i,j],
                           betaT=row.beta_T,betaT_lo=g.beta_T.quantile(.025),betaT_hi=g.beta_T.quantile(.975),
                           extra=row.extra,extra_lo=g.extra.quantile(.025),extra_hi=g.extra.quantile(.975)))
    allrows.to_csv(HERE/'bootstrap_all.csv',index=False)
    check=read(HERE/'bootstrap_all.csv')
    assert check.shape==allrows.shape
    pd.testing.assert_frame_equal(check,allrows,check_dtype=False,check_exact=True)
    df=pd.DataFrame(checks)
    df.to_csv(HERE/'checks.csv',index=False)
    print(df.to_string(index=False))

if __name__=='__main__': main()
