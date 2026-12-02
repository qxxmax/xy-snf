# staging_next_experiments — next experiment round (2026-07-31)

Staged, **not yet executed**. Nothing in the repo root was modified; every
script writes only to new files/dirs (`configs_eta_v2` gains new
`L64_snf_*` / `*_snfada_*` / `L192_*` entries, new ckpt dirs are created).
All GPU steps are VRAM-gated (wait politely, never touch other processes)
and skip-if-done / resumable, matching the `run_eta_boost*.ps1` conventions.
Python: `C:\Users\mxq\miniconda3\envs\torch_env\python.exe`. Each script
carries a full header (purpose / inputs / outputs / runtime / launch line).

## Files

| File | What | Why (tie to open questions) | Est. GPU time |
|---|---|---|---|
| `run_next_experiments_queue.ps1` | Master serial queue: stages 1→2→3, stages 4/5 staged but commented out | One approved launch covers the GPU-heavy round | ~19–23 h total |
| (stage 1 in queue) | L=64 regen via existing `eta_boost_gen.py`: 100k configs, batch 512 → `configs_eta_v2` | **L=64 protocol homogeneity** — last ladder point still on the old `configs_eta` protocol (16/32/48/96/128 already unified) | ~1–1.5 h |
| `retrain_l128_adaptive.py` | Wrapper around existing `matrix_o2_adaptive.py`: L=128, bt=1.12, g=0.10, schedule=adaptive, `lambda_varw=0.2`, production hyperparams → NEW `ckpts_matrix_adaptive_L128` | **L=128 ESS rescue** — linear model gives ESS 0.0041 on the unified 100k sample; L=96 A/B showed adaptive+varW lifts ESS 0.0348→0.0476 | ~4 h |
| `gen_from_ckpt.py` | Generation wrapper taking an explicit `--ckpt` path; reuses `eta_boost_gen`'s chunked/resumable logic by import; rebuilds the flow on the **stored adaptive beta grid** | `eta_boost_gen.py` only finds ckpts via `loading.py` `DEFAULT_SEARCH_DIRS`; this uses the new adaptive ckpts without touching `loading.py` | (part of stages 2/3) L=128 100k: ~0.5–3.5 h |
| (stage 3 in queue) | L=192 adaptive train (`matrix_o2_adaptive.py`) + 50k gen (batch 128, chunk 4096) + NE 20k baseline | **η–c degeneracy** — a new, larger volume extends the η(L) lever arm beyond L=128 | train ~8–9 h, gen ~4 h, NE ~1 h |
| `nstep_scaling_l128.py` | n_step ∈ {64,128,256} at L=128: reuse ns=64 production ckpt, train the others into `ckpts_nstep_L128_ns*`; json + table of var(W), ESS, var(W)·n_step/V | **n_step scaling** — verify var(W) ~ V/n_step, making n_step a predictable ESS lever orthogonal to the adaptive schedule | ~22 h (0.2 h + 7.5 h + 15 h) |
| `seed_variance_study.py` | Retrain L=48, bt=1.12, g=0.10 with seeds 101–104 → ESS/var(W) spread json | **Seed variance** — how much of the single-seed ladder scatter is training luck; complements `crit112_multiseed_20260731` (L=32/64, disjoint seeds) | ~2.5–3 h |
| `upsilon_beta_scan.py` | Υ(β, L) on β∈[1.06,1.18] via reweighting from EXISTING ckpts (bt∈{1.00,1.12,1.25}; on disk: all three at L=16/32/64, {1.12,1.25} at L=128) + reuse of saved 1.12 configs; Weber–Minnhagen χ²(β) fit → β_BKT. `--mode localmc` = CPU-only fallback sampling directly at each β | **β_BKT localization** — an intersection determination of the transition point from our own data, instead of assuming β=1.12 | ~0.5 h GPU (snf mode) or several h CPU (localmc) |
| `README.md` | this file | — | — |

## Run order

1. **Stage 1–3 (GPU-heavy):** launch the master queue once approved:
   `powershell -ExecutionPolicy Bypass -File D:\thermohmcsnf2d\xy_snf\staging_next_experiments\run_next_experiments_queue.ps1`
   Order inside: L64 regen → L128 adaptive train → L128 gen → L192 train → L192 gen → L192 NE.
   Safe to kill/relaunch at any point (every step resumes or skips).
2. **Stage 4/5 (optional GPU):** uncomment in the queue, or run
   `nstep_scaling_l128.py` / `seed_variance_study.py` standalone.
3. **Any time (light):** `upsilon_beta_scan.py --mode snf` — independent of
   stages 1–3; it only reads existing ckpts + saved configs. Run the
   `localmc` fallback only if the reported `rw_ess` collapses at grid edges.

## Individual approval

- [ ] Stage 1 — L=64 regen (100k, ~1–1.5 h GPU, ~1.7 GB disk)
- [ ] Stage 2 — L=128 adaptive retrain + 100k regen (~4.5–7.5 h GPU, ~3 GB disk)
- [ ] Stage 3 — L=192 adaptive train + 50k gen + NE 20k (~13–14 h GPU, ~3.7 GB disk)
- [ ] Stage 4 — n_step scaling at L=128 (~22 h GPU)
- [ ] Stage 5 — seed variance at L=48 (~3 h GPU)
- [ ] Υ(β) scan, snf mode (~0.5 h GPU, negligible disk)
- [ ] Υ(β) scan, localmc fallback (CPU, several hours — only if needed)
