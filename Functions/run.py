"""Public checks and internal full-estimation pipeline.

Use python -B Functions/run.py, or import Study from Functions.
The numerical workers run in a temporary copy of the combined study tree.
"""
from pathlib import Path
import argparse, os, shutil, subprocess, sys, tempfile

root=Path(__file__).resolve().parent
def invoke(dirname,*args):
    env=os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONUTF8']='1'
    print('Running',*args,flush=True)
    subprocess.run([sys.executable,'-B',*args],check=True,cwd=dirname,env=env)

def duplicate(dst):
    if root==dst or root in dst.parents or dst.exists():
        raise ValueError('Use a new folder outside the extracted analysis directory.')
    for src in root.rglob('*'):
        if src.is_file() and (src.suffix in ('.py','.csv','.json','.md') or src.name=='requirements.txt'):
            if any(k.startswith('.') or k=='__pycache__' for k in src.relative_to(root).parts):continue
            dest=dst/src.relative_to(root)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    act=p.add_mutually_exclusive_group()
    act.add_argument('--simulate',action='store_true',help='Reintegrate at archived estimates in a temporary copy.')
    act.add_argument('--refit',metavar='NEW_FOLDER',type=Path,help='Run the full, compute-intensive pipeline outside this folder.')
    p.add_argument('--workers',default=4,type=int,help='Worker count for stages supporting a pool-size argument.')
    opt=p.parse_args()
    if opt.workers<1:p.error('Use at least one worker.')
    if root.name=='Functions':
        from study_api import Study
        study=Study(root.parent)
        if opt.refit:
            study.refit(opt.refit, workers=opt.workers)
        elif opt.simulate:
            with tempfile.TemporaryDirectory() as tmp:
                study.reconstruct(Path(tmp)/'replayed')
        else:
            study.check()
        return
    if opt.simulate:
        with tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp).resolve()/'Analysis'
            duplicate(dst)
            for script in ('Model/verify.py','Study/Pairwise/Forecast/series.py','check.py'):
                invoke(dst,script)
    elif opt.refit:
        dst=opt.refit.resolve()
        duplicate(dst)
        n=str(opt.workers)
        for args in [
            ['Model/experiment.py','--workers',n],
            ['Model/profiles.py','--workers',n],
            ['Model/bootstrap.py','--workers',n,'--n','300'],
            ['Model/verify.py'],
            ['Model/methods.py','--workers',n],
            ['Model/article.py'],
            ['Study/Condensed/Forecast/forecast.py'],
            ['FreeSurface/study.py'],
            ['FreeSurface/profiles.py','--workers',n],
            ['Study/Fixed/indices/indices.py'],
            ['Study/Fixed/Sensitivity/analyze.py'],
            ['Study/Fixed/Sensitivity/check_rate.py'],
            ['Study/Fixed/build/collect.py'],
            ['Study/Profiles/Means/run.py'],
            ['Study/Profiles/Means/extend.py'],
            ['Study/Profiles/Dispersion/profile_dispersion.py'],
            ['Study/Profiles/build/assemble.py'],
            ['Study/Pairwise/Bootstrap/refits.py'],
            ['Study/Pairwise/build/prep.py'],
            ['Study/Pairwise/Forecast/series.py'],
            ['Study/Pairwise/Forecast/reactivation.py'],
            ['Study/Pairwise/Joint/compute.py',n],
            ['Study/Pairwise/Joint/extract.py'],
            ['Study/Pairwise/Likelihood/grid.py',n],
            ['Study/Pairwise/Likelihood/refine.py'],
            ['Study/Pairwise/Likelihood/verify.py','--finalize'],
            ['check.py']]:
            invoke(dst,*args)
    else:
        invoke(root,'check.py')
if __name__=='__main__':main()
