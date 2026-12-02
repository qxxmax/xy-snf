# L=32 energy residual diagnostic

This post-hoc analysis reads the saved high-statistics trajectories without modifying them. It recomputes self-normalized importance-sampling energies, effective sample sizes, contiguous production-batch jackknives, circular moving-block bootstraps, and time-ordered segment estimates.

The original and independently initialized SNF productions contain 100352 and 100352 trajectories. Their corrected energy difference is -4.160e-06, or -0.03 standard errors under the conservative independence approximation based on four-batch moving-block bootstrap errors. The matched NE-MCMC estimate shifts in the same direction relative to the external reference.

The external reference used 384 parallel Wolff chains and 300 measurement passes per chain, but its reported error was obtained by resampling the flattened chain-by-time array. The chain-resolved reference arrays were not retained, so its uncertainty cannot be reconstructed with a chain-aware procedure. The residual is therefore retained as unresolved and is not used as correctness evidence.

Machine-readable results, input paths, file sizes, SHA-256 hashes, ZIP checks, and software versions are in `l32_energy_residual_diagnostic.json`.
