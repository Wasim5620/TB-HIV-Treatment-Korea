# Conditional profile likelihoods for the two care settings

**How to run this module**

Start in the extracted package root with the [top-level instructions](../../../README.md). Run `python -B Functions/repeat_extensions.py ../TBchecks` for verification or `python -B Functions/repeat_extensions.py ../TBextensions --refit` for a new analysis. Choose a new output directory for each command. The runner creates the BioRelease and supplementary working folders. Commands below that assume this layout apply inside that working copy. The archived [results](../../../Results/Care/Profiles/) are available before any new run.

Every estimated coordinate has a two-sided conditional likelihood range in both fits. The TB acquisition coefficient changes substantially with the assumed initial reactivation rate. At 0.00240 per year its estimate is 46.63, compared with 95.24 at 0.00175. The corresponding ten-year treatment contrasts are 17.76 and 40.63 additional first active TB onsets nationally. These ranges describe uncertainty **within each setting**. The profiles cannot resolve which initial reactivation rate applies to the population.

| Fitted parameter | Initial rate 0.00240 | Initial rate 0.00175 |
| --- | ---: | ---: |
| TB acquisition per year | 46.63 (38.87–54.22) | 95.24 (90.08–100.31) |
| Initial HIV transmission per year | 0.21284 (0.18073–0.24826) | 0.21152 (0.17955–0.24677) |
| HIV transmission decline per year | 0.07753 (0.05318–0.10191) | 0.07697 (0.05260–0.10135) |
| Initially undiagnosed HIV | 5,479.7 (4,947.5–6,053.8) | 5,507.6 (4,974.7–6,082.6) |
| Reactivation decline per year | 0.08874 (0.08231–0.09524) | 0.09740 (0.09184–0.10304) |
| TB dispersion | 716.14 (312.34–1,397.78) | 986.19 (425.32–1,961.76) |
| HIV dispersion | 679.66 (211.55–4,086.00) | 685.30 (212.78–4,194.70) |

Entries give the fitted value and connected support limits at twice the negative log-likelihood increase of 3.84146, the usual approximate 95% cutoff for one coordinate. Each point fixes the displayed coordinate and optimizes the other six estimates. The search stops at a likelihood-ratio statistic of eight or a parameter bound on each side. It does not rule out distant alternative optima.

The steady untreated share is 25.1239% in both fits. It uses the sum of 30 days before recognition and 31.74 days of mean waiting time, divided by that sum plus 184 days of treatment. Each fit retains its three diagnosed HIV mortality rates, the calendar schedule for deaths during TB care, and its ART interruption and return assumptions. The initial reactivation hazard and the untreated share have no profiles because they are fixed.

## Reproduction

Run from this directory with the analysis environment, the parent `run_care.py` and its saved `Results/fits.csv`. Replace RELEASE with the extracted [analysis package](../../../README.md) root. The first script stages temporary model code, verifies each archived optimum and its treatment contrast, and estimates the profiles.

```sh
python -B run_profiles.py --root RELEASE --workers 3
python -B check_profiles.py
```

The [combined limits](../../../Results/Care/Profiles/profile_ranges.csv) summarize 435 points across 14 profiles. All 28 endpoints are inside the search bounds. The [threshold checks](../../../Results/Care/Profiles/threshold_checks.csv) record the closest evaluated points. Their maximum absolute deviation from the likelihood-ratio cutoff is 7.16e-06. The full grids are in [care_240](../../../Results/Care/Profiles/care_240/profiles.csv) and [care_175](../../../Results/Care/Profiles/care_175/profiles.csv).
