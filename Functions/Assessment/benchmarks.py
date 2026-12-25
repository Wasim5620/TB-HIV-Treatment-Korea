"""Rebuild the forecast comparison from the saved annual tables."""
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
rw=out.parent
ref=rw/'Model11 revised'
population=pd.read_csv(ref/'Data/resident_population.csv').set_index('year').iloc[:,0]
y2015=pd.read_csv(ref/'Results/history.csv').set_index('year').loc[2015,'tb_obs']
rate=100000*y2015/population.loc[[2014,2015]].mean()
assert [round(rate*f,2) for f in [.2,.1]]==[11.9,5.95]
tables=[]
for label,folder in [('Revised 9','Model9 revised'),('Revised 10','Model10 revised'),('Revised 11','Model11 revised'),('Combined 11','Model11 robustness')]:
    root=rw/folder/'Results'
    y=pd.read_csv(root/'projections.csv').set_index('year')
    events=pd.read_csv(root/'events.csv')
    for arm in 'AB':
        ev=events.query('arm==@arm').set_index('year')
        y[arm+'_onsets']=ev.tb_onsets
    np.testing.assert_allclose(y.B_onsets-y.A_onsets,y.extra,atol=1e-6)
    np.testing.assert_allclose(y.extra.sum(),pd.read_csv(root/'fit.csv').extra.iloc[0],atol=1e-6)
    y['structure']=label
    y['benchmark']=y.index.map({2030:rate*.2,2035:rate*.1})
    tables.append(y.reset_index()[['structure','year','A','B','B_lo','B_hi','A_onsets','B_onsets','extra','benchmark']])
t=pd.concat(tables)
t.to_csv(out/'notification_comparison.csv',index=False)
print(t[t.benchmark.notna()].round(3).to_string(index=False))
