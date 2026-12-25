"""Rebuild the six cross-model comparisons in an isolated working tree."""
from pathlib import Path
import argparse, subprocess, shutil, tempfile, sys, os
from run import ROOT, stage

def compare(destination):
    destination=Path(destination).resolve()
    if destination.exists() or ROOT in destination.parents:
        raise FileExistsError("Choose a new destination outside this release.")
    with tempfile.TemporaryDirectory() as d:
        work=Path(d)
        for model in ("Model9","Model10","Model11","Robustness"):
            label=model+' revised' if model!='Robustness' else 'Model11 robustness'
            stage(model,work/label)
        study=work/'Assessment'
        study.mkdir()
        for name in ('benchmarks.py','confirm.py','recheck.py'):
            shutil.copyfile(ROOT/'Functions/Assessment'/name,study/name)
            subprocess.run([sys.executable,'-B','-X','utf8',name],cwd=study,check=True,
                           env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        destination.mkdir(parents=True)
        for template in (ROOT/'Results'/'Assessment').glob('*.csv'):
            shutil.copyfile(study/template.name,destination/template.name)
    print('Rebuilt cross-model comparisons:', destination)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination')
    compare(p.parse_args().destination)
