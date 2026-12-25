"""Stage a private working copy for the conditional care profiles."""
from pathlib import Path
import sys,os,argparse,subprocess,tempfile,shutil
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run_care import stage

def main():
    if not __debug__:raise RuntimeError('Run with assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parents[2]/'BioRelease')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--cases',nargs='+',choices=['care_240','care_175'],default=['care_240','care_175'])
    args=p.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE) as t:
        tmp=Path(t)
        stage(args.root.resolve(),tmp)
        shutil.copyfile(HERE/'profile_tasks.py',tmp/'profile_tasks.py')
        cmd=[sys.executable,'-B','-X','utf8','profile_tasks.py','--book',str(HERE.parent/'Results/fits.csv'),
             '--out',str(HERE/'Results'),'--workers',str(args.workers),*args.cases]
        subprocess.run(cmd,cwd=tmp,check=True,env=dict(os.environ,NUMBA_CACHE_DIR=str(tmp/'cache'),PYTHONDONTWRITEBYTECODE='1'))
if __name__=='__main__':main()
