from pathlib import Path
import os,sys,subprocess
wd=Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
for name in sys.argv[1:] or ['study','bootstrap','profiles','reactivation']:
    if name not in ('study','bootstrap','profiles','reactivation','check'): raise ValueError(name)
    print('Running',name,flush=True)
    args=[] if name in ['study','check'] else ['--workers','3']
    subprocess.run([sys.executable,'-B',str(wd/(name+'.py'))]+args,cwd=wd,check=True)
