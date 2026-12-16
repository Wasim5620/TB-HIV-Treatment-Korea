"""Run from project root with python -B Study/Fixed/Sensitivity/analyze.py"""
from dataclasses import replace
from pathlib import Path
import os, sys, time, json, csv
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[2]/'Model'
# Use already-compiled model functions only when their source is byte-identical.
sys.path.insert(0,str(SRC))
import numpy as np
from scipy.stats import qmc, rankdata
from model import Simulation, Inputs, NAMES, validate
from calibration import data_and_observations, art_schedule
data,years,observed=data_and_observations()
past=data['births'],data['background_mortality'],art_schedule(years,2025)
future=tuple(np.full(10,x[-1]) for x in past)
main=Inputs(reactivation_trend=True,hazard_mapping=True)
structures={'10':Inputs(latency=False,recent_years=0.),'11':replace(main,recent_years=0.),'12':main}
outputs=['tb35','hiv35','extra']
base_assumptions=['relative_tb_risk','art_risk_ratio','tb_start','joint_tb_start','recovered_tb_0','delay_days']
latent=['rapid_fraction','initial_latent_fraction','reactivation']
recent=['recent_years','recent_initial_scale']
def table(name):
    with (SRC/'Results'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
defaults=['10-stock','11-korea','12-korea','12-stock_korea','10-free','11-free','12-free']
refs={r['states']+'-'+r['trial']:r for r in table('summary.csv') if r['states']+'-'+r['trial'] in defaults}
assert len(refs)==7
def save(file,rows):
    with (HERE/(file+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def simulators(cfg,wait,steps):
    mean=wait/np.log(2.)
    a=replace(cfg,existing_wait_days=mean)
    b=replace(cfg,art_tb_delayed=True,art_tb_start_delay_days=mean)
    assert abs(a.rates()[17]-b.rates()[17])<1e-12
    return (Simulation(*past,inputs=cfg,steps=steps),Simulation(*future,inputs=a,steps=steps),Simulation(*future,inputs=b,steps=steps))
def run(sims,x,check=False):
    h,a,b=sims
    e,y,v=h(x)
    assert v
    first,u,va=a(x,y[-1].copy(),15)
    second,w,vb=b(x,y[-1].copy(),15)
    assert va and vb
    if check:
        for ev,st,sim in [(e,y,h),(first,u,a),(second,w,b)]:validate(ev,st,sim.births)
        np.testing.assert_array_equal(u[0],w[0])
    mid=.5*(u[-1]+u[-2]).sum()
    err=100*np.sqrt(np.mean(((e[:,:2]-observed)/observed.mean(axis=0))**2))
    return np.array([1e5*first[-1,0]/mid,first[-1,1],(second[:,0]-first[:,0]).sum(),
                     first[:,0].sum(),second[:,0].sum(),err])
def solve(m,group='fit',steps=24):
    state,trial=m.split('-',1)
    cfg=structures[state]
    row=refs[m]
    if state!='10':cfg=replace(cfg,reactivation=float(row['r0']))
    names=list(NAMES)+(['reactivation_decay'] if state!='10' else [])
    x=np.array([float(row[k]) for k in names])
    # No multiplicative variation for kR at its numerical zero boundary.
    fixed=set(row['fixed'].split(','))
    fit=[k for k in names if k not in fixed and float(row[k])>1e-10]
    if state!='10' and 'r0' not in fixed:fit+=['reactivation']
    ass=base_assumptions+(latent if state!='10' else [])+(recent if state=='12' else [])
    ass=[k for k in ass if k not in fit]
    if NAMES[1] in fixed:ass=ass+[NAMES[1]]
    keys=fit if group=='fit' else ass
    def level(k):
        if k in names:return float(row[k])
        if k=='art_risk_ratio':return 1-cfg.art_tb_risk_reduction
        if k=='delay_days':return 22.
        return getattr(cfg,k)
    center=np.array([level(k) for k in keys])
    sims=simulators(cfg,22.,steps)
    def evaluate(point,check=False):
        z=x.copy()
        options=dict(zip(keys,point))
        for j,key in enumerate(names):
            if key in options:z[j]=options.pop(key)
        if not options:return run(sims,z,check)
        wait=options.pop('delay_days',22.)
        if 'art_risk_ratio' in options:options['art_tb_risk_reduction']=1.-options.pop('art_risk_ratio')
        if 'relative_tb_risk' in options:options['art_tb_reference_multiplier']=options['relative_tb_risk']
        return run(simulators(replace(cfg,**options),wait,steps),z,check)
    return keys,center,evaluate
def histories():
    rows=[]
    for m,row in refs.items():
        state=m.split('-')[0]
        cfg=structures[state]
        if state!='10':cfg=replace(cfg,reactivation=float(row['r0']))
        x=np.array([float(row[k]) for k in list(NAMES)+(['reactivation_decay'] if state!='10' else [])])
        sim=Simulation(*past,inputs=cfg,steps=24)
        e,y,v=sim(x)
        assert v
        validate(e,y,sim.births)
        assert abs(100*np.sqrt(np.mean(((e[:,:2]-observed)/observed.mean(axis=0))**2))-float(row['fit_pct']))<1e-7
        for yr,t,b in zip(years,e,observed):rows.append(dict(model=m,year=yr,tb=t[0],hiv=t[1],tb_obs=b[0],hiv_obs=b[1]))
    save('histories',rows)
def lhs(n,d,seed):
    return .9+.2*qmc.LatinHypercube(d=d,seed=seed).random(n)
def prcc(x,y):
    rx=rankdata(x,axis=0);ry=rankdata(y,axis=0)
    coefs=[]
    for i in range(rx.shape[1]):
        ctrl=np.column_stack([np.ones(len(x)),np.delete(rx,i,axis=1)])
        sub=np.column_stack([rx[:,i],ry])
        b,_,r,_=np.linalg.lstsq(ctrl,sub,rcond=None)
        assert r==ctrl.shape[1]
        residual=sub-ctrl@b
        coefs.append(np.corrcoef(residual,rowvar=False)[0,1:])
    coefs=np.array(coefs)
    for k in range(y.shape[1]):
        mat=np.linalg.inv(np.corrcoef(np.column_stack([rx,ry[:,k]]),rowvar=False))
        np.testing.assert_allclose(-mat[:-1,-1]/np.sqrt(np.diag(mat)[:-1]*mat[-1,-1]),coefs[:,k],atol=1e-9)
    return coefs
def direction(v):
    span=np.ptp(v)
    if span<=max(1e-8,1e-8*np.max(np.abs(v))):return 'flat'
    up=max(v-np.minimum.accumulate(v));down=max(np.maximum.accumulate(v)-v)
    if min(up,down)>.05*span:return 'reversal'
    return 'increasing' if up>down else 'decreasing'
def analyze(group):
    start=time.perf_counter()
    seed=271127 if group=='fit' else 271128
    seeds=[int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(5)]
    oats=[];co=[];sweeps=[];baselines=[];mesh=[];curves=[]
    for m in defaults:
        keys,center,ev=solve(m,group)
        _,_,fine=solve(m,group,48)
        d=len(keys)
        baseline=ev(center,True)
        ref=refs[m]
        np.testing.assert_allclose(baseline[[0,2,3,4]],[float(ref[k]) for k in ['A35','extra','cum_A','cum_B']],rtol=1e-10,atol=1e-7)
        outnames=outputs+['A','B','nrmse']
        baselines.append(dict(model=m,**dict(zip(outnames,baseline))))
        print(group,m,'baseline',baseline,'elapsed seconds',round(time.perf_counter()-start,1),flush=True)
        for j,key in enumerate(keys):
            for f in [.9,1.1]:
                trial=center.copy();trial[j]*=f
                z=ev(trial,True)
                z2=fine(trial,True)
                for k,out in enumerate(outputs):
                    oats.append(dict(model=m,parameter=key,factor=f,outcome=out,base_input=center[j],trial_input=trial[j],
                           base_value=baseline[k],value=z[k],change_pct=100*(z[k]/baseline[k]-1.),nrmse=z[-1]))
                    mesh.append(dict(model=m,parameter=key,factor=f,outcome=out,steps24=z[k],steps48=z2[k],
                            gap_pct_of_baseline=100*(z2[k]-z[k])/baseline[k]))
        if group=='fit':
            for f in np.linspace(.9,1.1,81):
                v=center.copy();v[0]*=f
                z=ev(v)
                curves.append(dict(model=m,factor=f,**dict(zip(outnames,z))))
        rows=[];sub=[];results=[];samples=[]
        for b,bs in enumerate(seeds[:4]):
            xx=center*lhs(512,d,bs)
            zz=np.array([ev(v) for v in xx])
            assert np.isfinite(zz).all()
            samples.extend(xx);results.extend(zz[:,:3])
            rows.extend([dict(batch=b+1,draw=i+1,**dict(zip(keys,v)),**dict(zip(outnames,z))) for i,(v,z) in enumerate(zip(xx,zz))])
            sub.append(prcc(xx,zz[:,:3]))
        save(group+'_draws_'+m,rows)
        pooled=prcc(np.array(samples),np.array(results));sub=np.array(sub)
        anchors=np.vstack([np.ones(d),lhs(8,d,seeds[4])])*center
        for i,a in enumerate(anchors):
            for j,key in enumerate(keys):
                values=[]
                for f in np.linspace(.9,1.1,21):
                    point=a.copy();point[j]=center[j]*f;values.append(ev(point))
                for k,out in enumerate(outputs):
                    v=np.array(values)[:,k]
                    sweeps.append(dict(model=m,anchor=i,parameter=key,outcome=out,shape=direction(v),minimum=v.min(),maximum=v.max()))
        for j,key in enumerate(keys):
            for k,out in enumerate(outputs):
                shapes=[r['shape'] for r in sweeps if r['parameter']==key and r['model']==m and r['outcome']==out]
                warn=('reversal' in shapes or ('increasing' in shapes and 'decreasing' in shapes))
                batches=sub[:,j,k]
                flip=min(batches)<=0<=max(batches)
                flat=all(t=='flat' for t in shapes)
                co.append(dict(model=m,parameter=key,outcome=out,prcc=pooled[j,k],
                      warning=warn,batch_sign_flip=bool(flip),flat=flat,minimum_batch=min(batches),maximum_batch=max(batches),
                      n_increasing=shapes.count('increasing'),n_decreasing=shapes.count('decreasing'),n_reversal=shapes.count('reversal'),n_flat=shapes.count('flat')))
        print('Done',m,'max percentage-point step gap',max(abs(r['gap_pct_of_baseline']) for r in mesh),'elapsed seconds',round(time.perf_counter()-start,1),flush=True)
    for suffix,vals in [('oat',oats),('prcc',co),('sweeps',sweeps),('baseline',baselines),('mesh',mesh),('profile',curves)]:
        if vals:save(group+'_'+suffix,vals)
    (HERE/(group+'.json')).write_text(json.dumps(dict(oat=oats,prcc=co,baseline=baselines,profile=curves),allow_nan=False),encoding='utf-8')
if __name__=='__main__':
    histories()
    for g in (sys.argv[1:] or ['fit','assumptions']):
        assert g in ('fit','assumptions')
        analyze(g)
