# Conditional uncertainty for two treatment-timing comparisons

**How to run this module**

Start in the extracted package root with the [top-level instructions](../../../README.md). Run `python -B Functions/repeat_extensions.py ../TBchecks` for verification or `python -B Functions/repeat_extensions.py ../TBextensions --refit` for a new analysis. Choose a new output directory for each command. The runner creates the BioRelease and supplementary working folders. Commands below that assume this layout apply inside that working copy. The archived [results](../../../Results/Care/Bootstrap/) are available before any new run.

This folder extends the local care stress test to 300 paired block-bootstrap refits for each fixed initial reactivation rate. It covers only care_240 and care_175. In both fits, the fixed assumptions include 30 mean days before recognition at half infectiousness, annual TB-care death fractions, 5 interruptions per 100 ART-years, a one-year mean return time, and the duration-based initial untreated fraction. The diagnosed HIV mortality rates are fixed at each original fit's calibrated values.

The [bootstrap code](../../../Functions/Robustness/bootstrap.py) is used in a temporary copy. Only the choice of free parameter coordinates differs. Each refit estimates five mean parameters and two negative-binomial dispersion parameters. The earlier calendar mortality modification is inherited from run_care.py.

## Results

| Initial reactivation per year | Extra first episodes, 2026–2035 | Bootstrap median | Central 95% range | Positive |
|---|---:|---:|---:|---:|
| 0.00240 | 17.76 | 17.61 | 14.71–20.86 | 300/300 |
| 0.00175 | 40.63 | 40.66 | 37.80–43.11 | 300/300 |

The estimates are national first TB episodes under delayed versus immediate treatment at recognition during ART. The [full precision summary](../../../Results/Care/Bootstrap/summary.csv) gives further outcomes. In each setting, 39 of 300 refits reached the upper HIV dispersion bound. No fitted mean parameter reached its bound. The contrast is more sensitive to the choice of reactivation rate than its conditional sampling variation within either setting.

## Procedure

1. Fit-specific TB and HIV residuals use the negative-binomial standard deviation for each year and series. The paired standardized residuals are centered by series.
2. Sample five three-year blocks with replacement and circular wraparound. Both series share the same years. The two fits use the same index sequences, with seed 20261215, and their own residuals, fitted means and variances.
3. Restore the standard deviations, add fitted means and round to whole numbers. Refit each synthetic series and project the two treatment pathways from the same fitted January 2026 population.
4. Calculate the difference in first TB onsets across the full decade separately within each refit. Report its 2.5th and 97.5th percentiles. These limits cannot be obtained by subtracting marginal endpoints or adding annual percentiles.

The ranges reflect perturbations to the two observed series conditional on the chosen equations and fixed inputs. They exclude uncertainty in care assumptions, the choice of initial reactivation rate, measurement bias, the selection of screening cohorts and estimated mortality inputs. A narrow interval cannot establish that the clinical assumptions are correct.

## Files and reproduction

The summary file lists each central estimate and conditional bootstrap percentiles. For each fit, the corresponding folder contains the original fit, fixed inputs, 300 refit records, percentile summaries, 3,000 annual records and pointwise trajectories. In annual_bootstrap.csv and projections.csv, A and B are annual rates per 100,000 people. The column extra is the annual number of first TB episodes in B minus A. In bootstrap.csv, extra is the national cumulative difference from 2026 through 2035.

Use the environment and release specified in ../README.md. Run from this folder after generating ../Results/fits.csv. Use a fresh destination to preserve the original results.

```
python -B run_bootstrap.py --root "path/to/release" --fits ../Results --workers 4 --out Repeat
```

Checks verify that all optimizations converge, the untreated fraction stays fixed, cumulative differences equal the sum of annual differences and of the two biological sources, and the two settings use the same resampled year sequences.

