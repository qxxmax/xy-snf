# sector_analysis: is the L=128 weight tail topological?

Closes the manuscript's open sentence (Sec. "Rare-weight resolution at
L=128"): spin-wave vs vortex vs winding-sector origin of the heavy
importance-weight tail. Theory + writeup: `../theory/sector_tail.tex`
(+ `sector_tail_notes.md`). Everything here is new code; no raw production
file is ever modified.

## Pipeline

1. `make_scan_list.py` -> `scan_list.txt` (priority-ordered stored chunks;
   `make_sub_lists.py` derives targeted sub-lists for parallel scanners).
2. `scan_stored.py` (numpy) / `scan_stored_fast.py` (torch-CPU, `--reverse`)
   stream every stored chunk (float16 endpoint configs + works) and write
   per-sample sector summaries to `out_scan/sector_*.npz`:
   plaquette-vorticity counts, per-row/column winding labels and medians,
   winding-disagreement counts, link margins to the wrapping boundary +-pi,
   spin-wave covariates. Multiple scanner instances may run concurrently on
   the same list: complete outputs are skipped, writes are atomic.
   float16 note: recomputed vortex counts differ from the stored float32
   `vortex` in ~5% of configs (<= 6 counts of ~300): analysis uses the
   stored values; winding labels are exact (closed loops).
3. `ckpt_bounds.py` -> `out/ckpt_bounds.json`: certified transport bound
   arcsin(0.24) = 0.242366 rad and realized per-checkpoint bounds
   (max |Z_x| over layers/passes/sublattices; L=128: delta_max = 2.03e-3,
   worst layer margin = 6.86e-3 rad).
4. `wolff_ref.py`: independent equilibrium sector reference (batched Wolff +
   local sweeps) at beta = 1.12 / 1.02 -> `out_wolff*/wolff_*.npz`.
5. `instrumented_gen.py`: fresh production-checkpoint SNF trajectories with
   per-substep instrumentation of all 256 deterministic checkerboard
   substeps (realized rotations, pre-substep margins, +-pi link crossings,
   vorticity flips, winding labels per layer; stochastic-kernel flips for
   contrast) -> `out_instr/instr_*.npz`. Substep replication vs
   `layer.forward` verified on the first batch (must be 0).
6. `run_gpu_queue.ps1` / `run_gpu_queue2.ps1`: sequential GPU job queues
   (one job at a time; VRAM-gated >= 6000 MiB via nvidia-smi BEFORE any
   CUDA init; peak `torch.cuda.max_memory_allocated()` logged per chunk;
   budget <= 2 GiB). Queue2 adds retry-on-rc3 (transient CUDA-init failure
   on this shared card) and writes Wolff data to `out_wolff_gpu/`.
   NOTE: the first queue's initial Wolff step predates the gate-first fix,
   silently fell back to CPU, and cannot be interrupted (process-protection
   rule); it burns CPU harmlessly and its eventual chunks are valid data.
7. `analyze_sectors.py`: aggregates everything ->
   `out/sector_results.json`, `out/sector_numbers.tex` (macros for the
   writeup), `figs/fig_sector_dependence.(pdf|png)`,
   `figs/fig_transport_crossing.(pdf|png)`. Safe to re-run at any time on
   partial data.

## Statistics implemented

- PSIS Pareto k-hat: Zhang-Stephens posterior-mean fit, identical algebra
  to `eta_channels.py`, with both the manuscript's standard tail rule
  M = ceil(min(0.2N, 3 sqrt(N))) and the fixed-20% variant.
- Winding labels: median-row label (topological rare-event class including
  wide dipoles) and a strict label (nonzero median with <= L/8 disagreeing
  rows: unambiguously wound). Both path-vs-target rates with Wilson CIs.
- W-vs-sector dependence: Spearman (vectorized tie-corrected ranks) with
  delete-one-chunk jackknife; Mann-Whitney z; conditional decile means.
- Exact identity check: per-sector mean-weight shift Lambda_sigma =
  log(E[w|sigma]/E[w]) against log(P_tar/P_path) from the Wolff reference.
- Weight-variance decomposition: between-sector chi^2 (winding, n_v
  deciles) vs realized total N/ESS - 1.
- Top-K localization (K = 10/100/1000): sector counts vs base rates
  (binomial), n_v/E/margin percentiles, KS vs uniform, chunk dispersion.
- Crossing statistics: deterministic +-pi link crossings per trajectory,
  det vs stochastic vorticity flips, deterministic winding-label changes
  (theory: Markov-bounded; expected zero), realized max |dtheta| vs bound.

## Resume after interruption

Re-run the same commands; every stage skips complete outputs. See
`../theory/sector_tail_notes.md` for the full reproduction block.
