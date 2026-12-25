"""Check all profile grids, then combine the two conditional interval tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
HERE=Path(__file__).resolve().parent
RESULTS=HERE/'Results'
CUTOFF=chi2.ppf(.95,1)
COORDS=['beta_T','hiv_beta_0','hiv_pressure_decay','undiagnosed_hiv_0','reactivation_decay','phi_tb','phi_hiv']
def check(label):
    points=pd.read_csv(RESULTS/label/'profiles.csv')
    ranges=pd.read_csv(RESULTS/label/'profile_ranges.csv')
    fit=pd.read_csv(HERE.parent/'Results/fits.csv').set_index('case').loc[label]
    assert set(ranges.parameter)==set(points.parameter)==set(COORDS)
    assert points.case.eq(label).all() and points.converged.all()
    for k in ['r0','mu1','mu2','mu3','initial_untreated_tb_fraction']:
        np.testing.assert_allclose(points[k],fit[k],atol=1.e-13,rtol=0)
    np.testing.assert_allclose(points.LR,np.maximum(0,2*(points.objective-fit.objective)),
                                atol=1.e-6,rtol=0)
    rows=[]
    for p in ranges.itertuples():
        pts=points[points.parameter==p.parameter].sort_values('target')
        assert p.evaluations==len(pts)
        assert not p.lower_bound and not p.upper_bound
        assert p.search_lower<p.lower<p.estimate<p.upper<p.search_upper
        np.testing.assert_allclose(pts[p.parameter],pts.target,atol=1.e-10,rtol=1.e-10)
        np.testing.assert_allclose(p.estimate,fit[p.parameter],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(p.cutoff,CUTOFF)
        for side in ['lower','upper']:
            limit=getattr(p,side)
            probe=pts.iloc[np.argmin(abs(pts.target.to_numpy()-limit))]
            diff=abs(probe.LR-CUTOFF)
            assert diff<.0011
            near=pts[(pts.LR<=CUTOFF)&(pts.target<=p.estimate)] if side=='lower' else pts[(pts.LR<=CUTOFF)&(pts.target>=p.estimate)]
            assert len(near)>0
            rows.append(dict(case=label,parameter=p.parameter,endpoint=side,limit=limit,
                             probe=probe.target,LR=probe.LR,absolute_LR_gap=diff))
    return ranges,rows

def main():
    limits=[];rows=[]
    for label in ['care_240','care_175']:
        ranges,edges=check(label)
        limits.append(ranges)
        rows.extend(edges)
    allranges=pd.concat(limits,ignore_index=True)
    frame=pd.DataFrame(rows)
    allranges.to_csv(RESULTS/'profile_ranges.csv',index=False)
    frame.to_csv(RESULTS/'threshold_checks.csv',index=False)
    print('Two-sided intervals',len(allranges),'grid rows',allranges.evaluations.sum(),
          'max threshold distance',frame.absolute_LR_gap.max())
if __name__=='__main__':main()
