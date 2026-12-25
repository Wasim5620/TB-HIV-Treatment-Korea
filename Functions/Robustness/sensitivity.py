"""Local and joint sensitivity to inputs without re-estimating parameters."""
from study import *
from scipy.stats import qmc, rankdata
from concurrent.futures import ProcessPoolExecutor
import argparse,functools
labels=['TB transmission','Initial untreated share','Initial HIV transmission','HIV transmission decline','Initial undiagnosed HIV','Reactivation decline']
fixed={'r0':'Initial reactivation','latent_fraction':'Initial infected fraction','recent_years':'Recent stage duration',
 'early':'Early progression','risk':'HIV late multiplier','rapid_rr':'HIV early multiplier','floor_fraction':'Long-run rate fraction','return_years':'Mean time to ART return','interruption':'ART interruption','pre_days':'Pre-recognition duration','pre_relative':'Pre-recognition weight','art_hr':'ART risk ratio','tb_median':'General TB wait',
 'delay_art':'TB wait on ART','tb_days':'Course duration','fail_joint':'Joint failure','death_joint':'Joint fatality',
 'diagnosis_years':'Time to HIV diagnosis','mortality_u':'Undiagnosed mortality','mortality_d':'Diagnosed mortality',
 'treated_annual':'Starting treatment flow','advanced_rr':'Advanced HIV multiplier','resolved':'Prior TB at start'}
master=['beta_T','initial_untreated_tb_fraction','hiv_beta_0','hiv_pressure_decay','undiagnosed_hiv_0','reactivation_decay']+list(fixed)
names=KEYS+list(fixed)
columns=[master.index(p) for p in names]
outputs=['TB','HIV','Excess']
@functools.lru_cache
def ref():
    return (*reference(),series(15))
def evaluate(row,detail=False):
    cfg,orig,arr=ref()
    z=orig*row[:6]
    changes={p:getattr(cfg,p)*float(m) if p!='mortality_d' else tuple(v*float(m) for v in cfg.mortality_d)
             for p,m in zip(fixed,row[6:])}
    c=replace(cfg,**changes)
    e,x,ok=sim(c,z,arr)
    if not ok:raise ArithmeticError('Invalid history')
    v=comparison(*paired(c,z,x[-1],check=False))
    if detail:
        return dict(**v,beta_T=z[0],fit_pct=100*np.sqrt(np.mean(((e[:,:2]-OBS)/OBS.mean(axis=0))**2)))
    return [v['A35'],v['H35'],v['extra']]
def partial(X,y):
    a=rankdata(np.column_stack([X,y]),axis=0)
    p=np.linalg.inv(np.corrcoef(a.T))
    return -p[-1,:-1]/np.sqrt(p[-1,-1]*np.diag(p)[:-1])
def run(workers):
    k=len(names)
    ones=np.ones(k)
    base=np.array(evaluate(ones))
    sweep=[]
    for v in np.linspace(-10,10,81):
        w=ones.copy()
        w[0]+=v/100
        sweep.append(dict(change_pct=v,**evaluate(w,True)))
    pd.DataFrame(sweep).to_csv(OUT/'beta_sweep.csv',index=False)
    batches=np.vstack([.9+.2*qmc.LatinHypercube(len(master),seed=s).random(512)[:,columns] for s in range(1451,1455)])
    paths=[]
    for j in range(k):
        for bg in [ones,*batches[::256]]:
            for v in np.linspace(.9,1.1,7):
                w=bg.copy()
                w[j]=v
                paths.append(w)
    with ProcessPoolExecutor(workers) as pool:
        Ytest=np.asarray(list(pool.map(evaluate,np.vstack([batches,paths]),chunksize=18)))
    y=Ytest[:len(batches)]
    trace=Ytest[len(batches):].reshape(k,9,7,3)
    assert np.isfinite(Ytest).all()
    pd.DataFrame(np.column_stack([batches,y]),columns=names+outputs).to_csv(OUT/'lhs.csv',index=False)
    ans=[]
    for i,outcome in enumerate(outputs):
        b=np.array([partial(batches[t:t+512],y[t:t+512,i]) for t in range(0,2048,512)])
        p=partial(batches,y[:,i])
        for j,par in enumerate(names):
            t=trace[j,:,:,i]
            d=np.diff(t)
            tol=1e-8*max(1,base[i])
            turn=bool((d>tol).any() and (d < -tol).any())
            flips=b[:,j].min()<0<b[:,j].max()
            ans.append(dict(parameter=par,label=(labels+list(fixed.values()))[j],outcome=outcome,baseline=base[i],
                       minus10=100*(t[0,0]/base[i]-1),plus10=100*(t[0,-1]/base[i]-1),
                       prcc=p[j],warning=bool(turn or flips),group='Fitted' if j<6 else 'Fixed',
                       reversal=turn,sign_change=flips,min_prcc=b[:,j].min(),max_prcc=b[:,j].max()))
    a=pd.DataFrame(ans)
    a.to_csv(OUT/'sensitivity.csv',index=False)
    print(a[a.outcome=='Excess'][['parameter','minus10','plus10','prcc','warning']].round(4))
    print('LHS extrema',y.min(axis=0),y.max(axis=0))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    run(p.parse_args().workers)
