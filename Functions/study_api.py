"""Portable interface to the TB–HIV results and scientific analysis pipeline.

Use Study() from the package root in a notebook. Only the table accessors
need pandas. All integrations and estimations run in isolated subprocesses
using the current interpreter. The distributed inputs remain read-only.
"""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import sys


TABLES = {
    'summary': 'Study/Pairwise/Forecast/summary.csv',
    'history': 'Study/Pairwise/Forecast/history.csv',
    'rolling': 'Study/Pairwise/Forecast/rolling.csv',
    'forecast': 'Study/Pairwise/Forecast/forecast.csv',
    'profiles': 'Study/Profiles/Deliverables/Profile_points.csv',
    'ranges': 'Study/Profiles/Deliverables/Profile_ranges.csv',
    'reactivation': 'Study/Pairwise/Forecast/reactivation_full_grid.csv',
    'bootstrap': 'Study/Pairwise/Bootstrap/bootstrap_all.csv',
    'pairs': 'Study/Pairwise/Bootstrap/rank_pairs.csv',
    'sweeps': 'Study/Fixed/Sensitivity/fit_profile.csv',
    'sensitivity': 'Study/Fixed/Deliverables/Fixed_Models_OAT_PRCC.csv',
    'all_fits': 'Model/Results/fits.csv',
    'all_summary': 'Model/Results/summary.csv',
    'all_profiles': 'Model/Results/profiles.csv',
    'all_support': 'Model/Results/support.csv',
    'prevention': 'Model/Results/prevention.csv',
    'annual': 'Model/Results/annual.csv',
}


class Study:
    """Read a distributed analysis or a new results directory.

    Study() infers the package directory from this module, independently
    of the working directory. Study(results=path) reads a replicated run.
    """

    def __init__(self, root=None, *, results=None):
        self.root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
        self.functions = self.root / 'Functions'
        self.data = self.root / 'Data'
        self.results = self.root / 'Results' if results is None else Path(results).resolve()
        for path in (self.functions/'Model/model.py', self.data/'Model/data/observations.csv',
                     self.results/TABLES['summary']):
            if not path.is_file():
                raise FileNotFoundError(f'Missing study file: {path}')

    def table(self, name):
        """Return an independent DataFrame for a named table or a relative CSV path."""
        import pandas as pd
        path = (self.results / TABLES.get(name, name)).resolve()
        if self.results not in path.parents or path.suffix != '.csv':
            raise ValueError('Use a CSV path relative to the results directory.')
        return pd.read_csv(path)

    def _matched(self, name, model):
        frame = self.table(name)
        if model is None:
            return frame
        if model not in set(frame['model']):
            raise ValueError(f'{model} is unavailable in {name}. Options: {sorted(set(frame.model))}')
        return frame.loc[frame.model==model].reset_index(drop=True)

    def summary(self, model=None):
        """Matched point estimates and conditional percentile intervals."""
        return self._matched('summary', model)

    def fits(self, model=None, rolling=False):
        """Annual fitted counts or one-year predictions for each held-out year."""
        return self._matched('rolling' if rolling else 'history', model)

    def forecasts(self, model=None):
        """Annual projections for A, B, B1, B48 and B61 with bootstrap percentiles."""
        return self._matched('forecast', model)

    def profiles(self, model=None, parameter='beta_T'):
        """Conditional likelihood scores. Pass parameter=None for all coordinates."""
        df = self._matched('profiles', model)
        return df if parameter is None else df.loc[df.parameter==parameter].reset_index(drop=True)

    def reactivation(self, model=None):
        """Conditional curves for 11-free, 12-free and the additional 12-stock case."""
        return self._matched('reactivation', model)

    def bootstrap(self, model=None):
        """Matched paired-residual bootstrap coefficients and projected outcomes."""
        return self._matched('bootstrap', model)

    @contextmanager
    def _workspace(self):
        # The source programs use the original relative paths. Mirror their
        # layout temporarily without duplicating data in the package's code.
        with TemporaryDirectory(prefix='tb_') as folder:
            dst = Path(folder).resolve()/'Analysis'
            for src, suffixes in ((self.functions, {'.py'}), (self.data, {'.csv'}),
                                  (self.results, {'.csv','.json'})):
                for file in src.rglob('*'):
                    if not file.is_file() or file.suffix not in suffixes:
                        continue
                    rel = file.relative_to(src)
                    if '__pycache__' in rel.parts or any(p.startswith('.') for p in rel.parts):
                        continue
                    target = dst/rel
                    if target.exists():
                        raise ValueError(f'Conflicting inputs for {rel}')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(file,target)
            yield dst

    @staticmethod
    def _invoke(dst, *args):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
        env.pop('NUMBA_CACHE_DIR', None)
        subprocess.run([sys.executable,'-B', *map(str,args)], check=True,cwd=dst,env=env)

    def _output(self, output_dir):
        out = Path(output_dir).resolve()
        for source in (self.results, self.data, self.functions, self.root/'Results'):
            if out==source or out in source.parents or source in out.parents:
                raise ValueError('Use an output folder separate from Data, Functions and Results.')
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise FileExistsError(f'Choose a new or empty results folder: {out}')
        return out

    def _publish(self, work, out):
        # Preserve the exact relative paths of the 49 published result files.
        originals = self.root/'Results'
        names = [f.relative_to(originals) for f in originals.rglob('*')
                 if f.is_file() and f.suffix in ('.csv','.json')]
        for rel in names:
            if not (work/rel).is_file():
                raise FileNotFoundError(work/rel)
        for rel in names:
            (out/rel).parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(work/rel, out/rel)
        return out

    def check(self):
        """Check supplied tables offline with only the Python standard library."""
        with self._workspace() as tree:
            self._invoke(tree, 'check.py')
        return True

    def reconstruct(self, output_dir):
        """Reintegrate the figure series and profile scores at saved estimates.

        No new statistical fits. Nonfigure analyses, including rank diagnostics,
        and the ancillary 12-stock curve are preserved from the archive. Returns a Path to
        a new results tree. Use Study(results=returned_path) to read it.
        """
        out = self._output(output_dir)
        with self._workspace() as tree:
            self._invoke(tree, 'replay.py')
            self._invoke(tree, 'check.py')
            return self._publish(tree, out)

    def refit(self, output_dir, workers=4):
        """Run every estimation stage and export the matching results. Expensive."""
        if not isinstance(workers,int) or workers<1:
            raise ValueError('workers must be a positive integer')
        out = self._output(output_dir)
        with self._workspace() as tree:
            dest = tree.parent/'full'
            self._invoke(tree, 'run.py','--refit',dest,'--workers',workers)
            return self._publish(dest, out)
