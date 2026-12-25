# Conditional inference and screening comparison

**How to run this module**

Start in the extracted package root with the [top-level instructions](../../README.md). Run `python -B Functions/repeat_extensions.py ../TBchecks` for verification or `python -B Functions/repeat_extensions.py ../TBextensions --refit` for a new analysis. Choose a new output directory for each command. The runner creates the BioRelease and supplementary working folders. Commands below that assume this layout apply inside that working copy. The archived [results](../../Results/Inference/) are available before any new run.

Run each command from this directory in a working copy, with the Python environment specified in ../../BioRelease/requirements.txt. The supplied output tables are in Results.

    python -B run.py
    python -B external_check.py
    python -B check.py

The first command calls study, bootstrap, profiles and reactivation in separate processes. The principal exploratory fit fixes the initial reactivation rate at 0.00240/year and uses the steady-flow untreated fraction, about 14.71%. Five mean parameters and two negative binomial dispersions are fitted. The fixed share is held throughout the refits. See fit.csv, projections.csv, stocks.csv, strata.csv, events.csv, beta_perturbation.csv and resolution.csv.

The profiles in profiles.csv refer to these seven free parameters. The separate reactivation.csv scan fixes the same untreated share and keeps the mortality inputs common across reactivation values while reoptimizing the free parameters. Use the nominal single-parameter likelihood-ratio threshold of 3.84 as a diagnostic. A limit at a bound deserves separate interpretation. The annual and endpoint bootstrap tables use 300 refits of paired residual blocks of length three.

The second command matches the Korean screening rate ratio or individual rates in sensitivity analyses. The 300 ratio-based resamples combine residual blocks with Poisson event-count draws at fixed person-time. They illustrate counting and fitting uncertainty under those assumptions. They do not cover selection, age composition, or dependence between national and cohort data. The results are in screening_anchors.csv and screening_resamples.csv. The final command checks the calculations.

The separate Care directory contains two other sets of 300 conditional bootstrap refits and their profiles. Across the new analyses, the four sets of 300 should be interpreted separately.
