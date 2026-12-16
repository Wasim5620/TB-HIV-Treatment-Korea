"""Regenerate the selected-model projection for the five matched scenarios."""
from pathlib import Path
import sys, os, json
import csv
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SRC = REPO / "Model"
sys.dont_write_bytecode = True
os.environ["NUMBA_CACHE_DIR"] = str(HERE / "_cache")
sys.path.insert(0,str(SRC))
from article import take,forecast,minimum,bench,np,pd,OBS,hp,S,U,brentq
def selected(name):
    return pd.read_csv(SRC/'Results'/(name+'.csv')).query("states==12 and trial=='korea'")
item=selected('summary').iloc[0].to_dict()
assert item['free_mean']==6 and item['r0']==.00175
c,v,e,x=take(item)
hist=selected("annual").set_index(["scenario","year"])
fit=e[:,0]*1e5/hp
obs=OBS[:,0]*1e5/hp
np.testing.assert_allclose(hist.loc['Fit'].rate,fit,rtol=1e-9)
np.testing.assert_allclose(hist.loc['Fit'].observed_rate,obs,rtol=1e-9)
h=minimum(c,v,x,'B')
hazards=dict(A_none=0., B_none=0., B_example=.01, B_minimum=h, B_higher=1.25*h)
names={'A_none':'A_base','B_none':'B_base','B_minimum':'B_minimum','B_higher':'B_higher'}
rates={}; counts={}; checks=[]
for k,u in hazards.items():
    flows,stocks,series=forecast(c,v,x,k[0],u)
    rates[k]=series; counts[k]=flows[:,0].sum()
    if k in names:
        ref=hist.loc[names[k]]
        np.testing.assert_allclose(ref.rate,series,atol=1e-8,rtol=1e-9)
    entries=u*np.sum(stocks[:-1,S,U]+stocks[1:,S,U])/2
    checks.append(dict(series=k,hazard_per_100_susceptible_person_years=u*100,rate2030=series[4],rate2035=series[9],TB_onsets_2026_2035=counts[k],approx_total_entries=entries))
np.testing.assert_allclose(counts['B_none']-counts['A_none'],item['extra'],atol=1e-6)
np.testing.assert_allclose(rates['B_minimum'][9],bench[1],atol=1e-8)
assert rates["B_minimum"][4]<bench[0]
rows=[]
for year in range(2011,2036):
    r=dict(year=year,observed=obs[year-2011] if year<=2025 else None,fit=fit[year-2011] if year<=2025 else None)
    for k,series in rates.items():
        r[k]=None if year<2025 else (fit[-1] if year==2025 else series[year-2026])
    r.update(benchmark30=bench[0],benchmark35=bench[1])
    rows.append(r)
for fn,data in [('forecast',rows),('forecast_summary',checks)]:
    with (HERE/(fn+'.csv')).open('w',encoding='utf-8',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
    (HERE/(fn+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
print(bench)
print(pd.DataFrame(checks).round(6).to_string(index=False))
def response(z):
    return forecast(c,v,x,"B",z)[2][[4,9]]
thresholds=[brentq(lambda z:response(z)[i]-bench[i],0,1,xtol=1.e-11) for i in (0,1)]
assert abs(max(thresholds)-h)<1.e-8 and thresholds[0]<thresholds[1]
test=[]
for name,u in zip(['2030 alone','2035 alone','below to two decimals','rounded to two decimals','upper bound for search'],
                   [*thresholds,.4879,.4880,1.]):
    y=response(u)
    test.append(dict(label=name,hazard_per_100_susceptible_person_years=100*u,rate2030=y[0],rate2035=y[1],
                     difference2030=y[0]-bench[0],difference2035=y[1]-bench[1],meets_both=bool(np.all(y<=bench+1.e-7))))
pd.DataFrame(test).to_csv(HERE/'threshold_check.csv',index=False)
print(pd.DataFrame(test).to_string(index=False))
refits=pd.read_csv(SRC/'Results'/'prevention_boot.csv').query("arm=='B'")
for key,grp in refits.groupby('policy'):
    hit=((grp.rate30<=bench[0]+1.e-7)&(grp.rate35<=bench[1]+1.e-7))
    assert np.array_equal(hit,grp.both) and len(grp)==300
    print(key,int(hit.sum()),'of',len(grp))
