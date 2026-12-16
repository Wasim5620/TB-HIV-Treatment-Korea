"""Profile 2 parameters at a time for 7 fits, transferring a conditional optimum along each row."""
from pathlib import Path
import os,sys,math,time,json,csv,itertools,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
for e in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[e]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'Model'
sys.path.insert(0,str(SRC))
import experiment as ex, calibration as cal
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
REF=pd.read_csv(SRC/'Results'/'summary.csv').set_index(['states','trial'])
RANGE=pd.read_csv(ROOT/'Study/Profiles/Deliverables/Profile_ranges.csv')
PTS=pd.read_csv(ROOT/'Study/Profiles/Deliverables/Profile_points.csv')
SIZES=['phi_tb','phi_hiv']
ORIG=cal.update_sizes
def evaluate(s,t,params,starts):
    prob=ex.Problem(s,t,fix={k:v for k,v in params.items() if k not in SIZES})
    if len(set(params)&set(SIZES)):
        def prof(y,mean,w):
            return np.array([params[k] if k in params else ORIG(y[:,[j]],mean[:,[j]],w[:,[j]])[0] for j,k in enumerate(SIZES)])
        cal.update_sizes=prof
    try:
        try:f,z,*_=prob.fit(initial=starts)
        except ArithmeticError:f,z,*_=prob.fit(initial=ex.seeds(s))
    finally:cal.update_sizes=ORIG
    assert f['converged'] and all(abs(f[k]-v)<1e-8 for k,v in params.items())
    return f['objective'],z
