"""Offline checks of manuscript results, with no estimation and no third-party dependencies."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import math, csv, hashlib, ast, json, runpy, statistics

root=Path(__file__).resolve().parent
pair=root/'Study/Pairwise'
case='12-korea'

def read(path):
    with (root/path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def close(a,b,t=1.e-6):
    if not math.isclose(float(a),float(b),rel_tol=t,abs_tol=t):
        raise ValueError((a,b))
def quantile(values,p):
    vals=sorted(values)
    i=(len(vals)-1)*p
    return vals[int(i)]*(1-(i%1))+vals[math.ceil(i)]*(i%1)
def pair_id(rec):
    return rec['model'],*sorted([rec['x'],rec['y']])
def check():
    if not __debug__:raise RuntimeError('Please enable Python assertions.')
    for f in root.rglob('*.py'):ast.parse(f.read_text(encoding='utf8'))
    saved=read('Model/Results/summary.csv')
    fixed={r['states']+'-'+r['trial']:r for r in saved}
    summary={r['model']:r for r in read(pair/'Forecast/summary.csv')}
    assert len(fixed)==39 and len(summary)==7
    b=read(pair/'Bootstrap/bootstrap_all.csv')
    assert len(b)==2100 and all(z['converged']=='True' for z in b)
    idx=defaultdict(set)
    for z in b:
        idx[z['replicate']].add(z['indices'])
        close(float(z['cum_B'])-float(z['cum_A']),z['extra'])
    assert len(idx)==300 and max(map(len,idx.values()))==1
    h=read(pair/'Forecast/history.csv')
    u=read(pair/'Forecast/rolling.csv')
    f=read(pair/'Forecast/forecast.csv')
    assert (len(h),len(u),len(f))==(105,42,70)
    for model,v in summary.items():
        chosen=lambda data:[r for r in data if r['model']==model]
        draws=chosen(b)
        assert len(draws)==len(set(r['replicate'] for r in draws))==300
        for name in ['fit_pct','rolling_pct','extra','beta_T','A35','B35','R_T35']:close(v[name],fixed[model][name])
        for field in ['extra','beta_T','A35','B35','R_T35']:
            series=[float(w[field]) for w in draws]
            for quant,num in [('lo',.025),('median',.5),('hi',.975)]:
                close(quantile(series,num),v[field+'_'+quant])
        close(sum(float(z['extra']) for z in chosen(f)),v['extra'])
        for key,arr in [('fit_pct',h),('rolling_pct',u)]:
            err=[]
            for a in chosen(arr):
                for disease in ['tb','hiv']:
                    base=statistics.mean(float(z[disease+'_obs']) for z in chosen(h) if key=='fit_pct' or z['year']<a['year'])
                    err.append(((float(a[disease])-float(a[disease+'_obs']))/base)**2)
            close(100*math.sqrt(statistics.mean(err)),v[key])
    assert len(read(pair/'Forecast/reactivation_full_grid.csv'))==135
    v=summary[case]
    for k,val in dict(beta_T=142.6420118,extra=61.51037669,fit_pct=4.09650975,rolling_pct=5.95055884,R_T35=.88313,B48_both=133,B61_both=175).items():
        close(v[k],val,2.e-5)
    print('Seven fitted baselines, 42 one-year forecasts and 2,100 matched bootstrap refits checked.')
    pr=read('Study/Profiles/Deliverables/Profile_ranges.csv')
    g=read('Study/Profiles/Deliverables/Profile_points.csv')
    params=defaultdict(list)
    for row in pr:
        if row['status']!='estimated':continue
        m=row['model'];k=row['parameter']
        params[m].append(k)
        close(row['estimate'],fixed[m][k])
        points=[a for a in g if a['model']==m and a['parameter']==k]
        assert len(points)==int(row['evaluations']) and min(float(a['LR']) for a in points)<1.e-6
        for a in points:
            close(a['target'],a[k]);close(a['LR'],2*(float(a['objective'])-float(fixed[m]['objective'])))
    assert sum(map(len,params.values()))==54
    assert sum(z['lower_bound']=='True' for z in pr)==4
    allpairs={(m,*sorted(t)) for m,pa in params.items() for t in combinations(pa,2)}
    assert len(allpairs)==185 and allpairs=={pair_id(q) for q in read(pair/'Bootstrap/rank_pairs.csv')}
    featured=json.loads((pair/'Joint/contours.json').read_text(encoding='utf8'))
    other=json.loads((pair/'Likelihood/all_contours.json').read_text(encoding='utf8'))
    members=[dict(model=k,**z) for k,z in featured.items()]+other
    assert len(members)==185 and {pair_id(q) for q in members}==allpairs
    grid=defaultdict(list)
    for z in read(pair/'Joint/featured_points.csv')+read(pair/'Likelihood/joint_points.csv'):
        grid[z['model'],z['x'],z['y']].append([float(z[k]) for k in ('x_value','y_value','LR')])
    for z in members:
        key=z['model'],z['x'],z['y']
        assert len(grid[key])==z['points'] and min(a[2] for a in grid[key])<1.e-5
        assert z['contours']['5.99'] and all(len(seg)>1 for seg in z['contours']['5.99'])
    # Reconstruct each secondary surface from portable CSV and verify its contour geometry.
    test=runpy.run_path(str(pair/'Likelihood/verify.py'))['test']
    for q in other:
        m,x,y=q['model'],q['x'],q['y']
        test((m,x,y),[float(fixed[m][x]),float(fixed[m][y])],dict(q,grid=grid[m,x,y]))
    print(len(g),'profile evaluations across 54 free coordinates and',sum(map(len,grid.values())),'grid points across 185 pairs checked.')
    oat=read('Study/Fixed/Deliverables/Fixed_Models_OAT_PRCC.csv')
    assert len(oat)==306
    for s in oat:
        for direction in ['minus10','plus10']:
            close(100*(float(s['outcome_'+direction])/float(s['base_outcome'])-1),s['OAT_'+direction+'_percent'])
        assert -1<=float(s['PRCC'])<=1 and int(s['PRCC_draws_per_group'])==2048
    assert len(read('Study/Fixed/Sensitivity/fit_profile.csv'))==567
    method=read('Model/Results/methods_summary.csv')
    assert len(method)==31 and len(read('Model/Results/methods_predictions.csv'))==186
    z=read('Model/Results/prevention_boot.csv')
    assert len(z)==1800
    for arm in 'AB':
        for policy,target in [('base',0),('minimum',133),('higher',175)]:
            subs=[a for a in z if a['arm']==arm and a['policy']==policy]
            assert len(subs)==300 and sum(a['both']=='True' for a in subs)==target
    for s in read('Model/Results/prevention.csv'):close(float(s['rapid'])+float(s['late']),s['cumulative'])
    print('306 sensitivity summaries, 567 transmission sweep points, 30 methodological comparisons and prevention results checked.')
    print('Primary estimate: %.2f excess onsets. Conditional bootstrap limits: %.2f to %.2f.' % tuple(float(v[k]) for k in ('extra','extra_lo','extra_hi')))
if __name__=='__main__':
    if root.name=='Functions':
        from study_api import Study
        Study(root.parent).check()
    else:
        check()
