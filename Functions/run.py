from pathlib import Path
from contextlib import contextmanager
import argparse, os, sys, shutil, subprocess, tempfile, hashlib

ROOT=Path(__file__).resolve().parents[1]
MODELS=("Model9","Model10","Model11","Robustness")

def integrity():
    """Compare each distributed file with its recorded digest."""
    for line in (ROOT/"SHA256.txt").read_text(encoding="utf-8").splitlines():
        digest, name=line.split('  ',1)
        file=ROOT/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"File differs from the release: {name}")
    print("All archived files match their SHA-256 records.")

def stage(model,dst,include_saved=True):
    """Create a self-contained working model from a clean release."""
    if model not in MODELS:
        raise ValueError(model)
    dst=Path(dst).resolve()
    if dst.exists():
        raise FileExistsError("Select a new destination.")
    dst.mkdir(parents=True)
    for src in (ROOT/"Functions"/model).glob("*.py"):
        shutil.copyfile(src,dst/src.name)
    shutil.copytree(ROOT/"Data"/model,dst/"Data")
    if include_saved:
        shutil.copytree(ROOT/"Results"/model,dst/"Results")
    else:
        (dst/"Results").mkdir()
    return dst

@contextmanager
def workspace(model):
    """Inspect one study without modifying data, results or functions."""
    with tempfile.TemporaryDirectory() as d:
        yield stage(model,Path(d)/model)

def compute(folder,fit=False,workers=4):
    """Perform internal audits or all estimation tasks in a staged study."""
    if workers<1:
        raise ValueError("Specify at least one worker.")
    folder=Path(folder).resolve()
    multi={'profiles','reactivation','bootstrap','sensitivity','assumptions','cases'}
    cases=(folder/'cases.py').is_file()
    todo=[]
    if fit:
        todo.extend(['study','cases' if cases else 'assumptions','profiles'])
        if (folder/'reactivation.py').is_file():todo.append('reactivation')
        todo.extend(['bootstrap','sensitivity'])
    todo.extend(['audit','external'] if cases else ['diagnostics','verify'])
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
             NUMBA_NUM_THREADS='1',NUMBA_CACHE_DIR=str(folder/'.jit'))
    for script in todo:
        cmd=[sys.executable,'-B','-X','utf8',script+'.py']
        if script in multi:
            cmd+=['--workers',str(workers)]
        print(f'{folder.name} / {script}',flush=True)
        subprocess.run(cmd,check=True,cwd=folder,env=env)

def main():
    parser=argparse.ArgumentParser(description="Audit the archived TB-HIV results or refit models outside the release.")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--hashes',action='store_true',help="Check the original release checksums only.")
    mode.add_argument('--refit',type=Path,help="New working directory to store fresh numerical estimates.")
    parser.add_argument('--model',choices=MODELS,nargs='+',default=MODELS)
    parser.add_argument('--workers',type=int,default=4)
    opt=parser.parse_args()
    if opt.hashes:
        return integrity()
    if opt.refit:
        dst=opt.refit.resolve()
        if dst.exists() or ROOT in dst.parents:
            parser.error("Choose a new directory outside this release.")
        dst.mkdir(parents=True)
    for model in dict.fromkeys(opt.model):
        if opt.refit:
            compute(stage(model,dst/model,False),True,opt.workers)
        else:
            with workspace(model) as w:compute(w)
    print("Completed:",', '.join(opt.model))

if __name__=='__main__':
    main()
