# XY O(2)-SNF equal-ESS analysis

Primary common absolute ESS: **1750.481286**.

The primary L=128 estimate includes all 28 immutable chunks.  The final chunk is
not removed even though its single-chunk ESS is unusually small and it lowers
the terminal cumulative ESS.  `equaless_pre_tail` is a labelled sequential
stability diagnostic, not the preferred result.

Primary log-corrected fit:

- central eta = 0.21758191
- covariance-only eta error = 0.02379799
- block-bootstrap eta median [16%,84%] = 0.21665431 [0.19404095,0.23917754]
- fixed eta=1/4 chi2/dof = 2.914367868310033

Uncertainties use delete-one-pass (512 trajectories) jackknife.  For L=128 the
reported error is the larger of pass-jackknife and whole-chunk jackknife.
Finite-size fit bootstraps resample pass blocks for L<128 and whole chunks for
L=128.

`provenance.json` initially records paths, sizes, and prior ZIP-CRC validation.
Run this script with `--mode hash` to add SHA256 digests.  Run `--mode helicity`
for the systematic-resampling helicity diagnostic.

## Helicity diagnostic

The helicity figure uses repeated systematic resampling from the terminal equal-ESS SNIS weights. It is a computationally bounded diagnostic, explicitly not an exact all-configuration SNIS helicity sum. The JSON reports resampling spread and Monte Carlo error.
