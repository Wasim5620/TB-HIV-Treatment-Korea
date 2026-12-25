"""Paired residual-block bootstrap at two fixed care-study reactivation rates."""
import sys, subprocess, tempfile, json
from pathlib import Path
from dataclasses import asdict
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.dont_write_bytecode=True
import run_care as care
import pandas as pd
import numpy as np
import argparse

def run(root,out,workers,source):
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        temp=Path(d)
        care.stage(root,temp)
        import model as m, study as s
        # The archived bootstrap refits all six mean parameters. For these two
        # five-parameter fits keep the supplied initial untreated share fixed.
        template=(root/'Functions/Robustness/bootstrap.py').read_text(encoding='utf8')
        assert template.count('    p=Problem(c)\n')==1
        template=template.replace('    p=Problem(c)\n',"""    p=Problem(c,fix={'initial_untreated_tb_fraction':float(z[1])})
""")
        (temp/'bootstrap.py').write_text(template,encoding='utf8')
        fits=pd.read_csv(source/'fits.csv').set_index('case')
        tab=[]
        for name in ['care_240','care_175']:
            v=fits.loc[name]
            cfg=m.Inputs(calendar_mortality=True,pre_days=v.pre_days,pre_relative=v.weight,rapid_rr=v.multiplier_early,
                 risk=v.multiplier_late,interruption=v.interrupt,return_years=v.return_years,
                 r0=v.r0,floor_fraction=v.reactivation_floor_fraction,mortality_d=(v.mu1,v.mu2,v.mu3))
            z=v[m.KEYS].to_numpy(float)
            f0=(cfg.pre_days+365.25/cfg.start)/(cfg.pre_days+365.25/cfg.start+cfg.tb_days)
            np.testing.assert_allclose(z[1],f0,rtol=1e-12)
            ev,x,ok=m.sim(cfg,z,s.series(15))
            assert ok
            m.validate(ev,x,s.series(15)[0])
            check=s.comparison(*s.paired(cfg,z,x[-1]))
            np.testing.assert_allclose(check['extra'],v.extra,rtol=1e-8)
            path=temp/'Results'
            (path/'inputs.json').write_text(json.dumps(asdict(cfg),indent=2),encoding='utf8')
            fits.loc[[name]].to_csv(path/'fit.csv')
            print('Starting',name,'at',v.extra,flush=True)
            subprocess.run([sys.executable,'-B',str(temp/'bootstrap.py'),'--workers',str(workers),'--n','300'],cwd=temp,check=True)
            data=pd.read_csv(path/'bootstrap.csv')
            assert len(data)==300 and data.converged.all() and (data.parameter_count==7).all()
            np.testing.assert_allclose(data.initial_untreated_tb_fraction,f0,rtol=1e-12)
            np.testing.assert_allclose(data.initial_untreated,v.initial_untreated,rtol=1e-12)
            annual=pd.read_csv(path/'annual_bootstrap.csv')
            np.testing.assert_allclose(data.extra,annual.groupby('replicate').extra.sum().values,atol=1e-7)
            np.testing.assert_allclose(data.extra,data.early+data.late,atol=1e-7)
            np.testing.assert_allclose(data.extra,data.cum_B-data.cum_A,atol=1e-7)
            assert len(annual)==3000
            output=out/name
            output.mkdir(parents=True,exist_ok=True)
            for f in path.glob('*.*'):care.shutil.copyfile(f,output/f.name)
            for metric in ['extra','early','late','ART_extra','cum_A','cum_B','A35','B35','beta_T','reactivation_decay','ART_coverage_end']:
                lo,med,hi=data[metric].quantile([.025,.50,.975])
                tab.append(dict(case=name,quantity=metric,central=v[metric],lo=lo,median=med,hi=hi,n=len(data),positive=int((data[metric]>0).sum())))
            pd.DataFrame(tab).to_csv(out/'summary.csv',index=False)
            print(name,pd.DataFrame(tab).query("quantity=='extra'").tail(1).to_string(index=False),flush=True)
        a=pd.read_csv(out/'care_240/bootstrap.csv')
        b=pd.read_csv(out/'care_175/bootstrap.csv')
        assert np.array_equal(a.indices,b.indices)
        print('Checked matched block indices across fits',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=HERE.parents[2]/'BioRelease')
    parser.add_argument('--fits',type=Path,default=HERE.parent/'Results')
    parser.add_argument('--out',type=Path,default=HERE/'Results')
    parser.add_argument('--workers',type=int,default=4)
    a=parser.parse_args()
    if not __debug__:raise ValueError('Use Python with assertions enabled.')
    run(a.root.resolve(),a.out.resolve(),a.workers,a.fits.resolve())

