# XY SNF weight-tail prefix audit

This audit reads only the stored work arrays for the manuscript's critical
sequence at beta 1.12.  L=64 uses the legacy 100352-trajectory ensemble;
L=96 and L=128 use the unified 50176- and 100096-trajectory ensembles.
Prefixes follow stored generation order.  The PSIS tail count is
`ceil(min(0.2*N, 3*sqrt(N)))`.  Terminal uncertainty uses 200 contiguous
generation-order block-bootstrap replicates with block size 128.

The terminal ESS fractions are 0.207941, 0.0377143, and 0.00413934 for
L=64, 96, and 128.  The corresponding PSIS shape estimates are 0.270,
0.475, and 0.772.  At L=128, the largest normalized weight is 0.0196;
the largest 0.1% and 1% of weights carry 35.1% and 71.6% of the total
weight.  The 95% block-bootstrap intervals are [0.003157, 0.006323] for
ESS/N and [0.675, 0.871] for the PSIS shape estimate.

The L=128 screening, intermediate-validation, critical, and long-production
datasets use the same checkpoint with independently generated reference
pools.  Their sample counts are 512, 2048, 100096, and 2809856, and their
realized ESS fractions are 0.0136, 0.00816, 0.004139, and 0.000623.  These
values are separate data layers and are not pooled.  The prefix sequence is
not monotone; individual rare-weight arrivals produce discrete changes.
The supported conclusion is tail sensitivity at L=128, rather than a general
monotonic law for ESS/N as sample size grows.

The formal run used no GPU, completed in about three seconds, and recorded
about 86 MB resident memory.  The versioned JSON, CSV, and figure are retained
under this analysis directory, while the complete run directory is
`E:\xy_snf_submission_experiments_20260809\tail_audit_v2`.
