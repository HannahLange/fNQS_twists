# fNQS_twists — superfluid stiffness of the attractive Hubbard model with a foundation NQS

One transformer SBP wavefunction (`foundation_sbp.py`) is trained on a whole batch of
Hamiltonians at once: a **U sweep** (`--mode U`), or one Hamiltonian at several small
**boundary twists** (`--mode flux`). The twist runs give E(θ) and the current dE/dθ, and
`stiffness.py` turns their curvature into the superfluid stiffness ρ_s.

The lattice is the t–t′ Hubbard model on an L×L torus at U < 0. The current campaign is at
t′ = 0, 8×8 with Ne = 50 and 12×12 with Ne = 114, U = 0 … −12.

Most modules have long docstrings that explain *why* they are built the way they are.
Read them before changing anything. This file is the map.

---

## Conventions (read these first)

| quantity | convention |
|---|---|
| twist θ | the **full** twist across the torus, ψ(r + L e_x) = e^{iθ} ψ(r). Stored and printed **in units of π** (`thx0.05` = 0.05π). |
| gauge | **uniform Peierls gauge**: every bond carries the phase θ·δ/L, and the boundary has no seam. So [H, T_d] = 0 at every twist. `hamiltonian.hubbard_square_twisted`. |
| hopping term | `_hop`: −w c†_j c_i − w* c†_i c_j with j = i + δ and w = t e^{iφ·δ}, φ = θ/L. |
| site index | s = y·Lx + x, x fastest. This is tachys `square(shape=(Lx, Ly))`, checked for 8×10. The pair class of (s, t) is the displacement t − s, cy·Lx + cx. |
| stiffness | D_θ = (1/N) d²E/dθ² (falls off like 1/L²). **ρ_s = L² D_θ** is the one to compare across sizes. For an x-twist on Lx×Ly it is ρ_s = (Lx²/N) d²E/dθx². |
| ansatz momentum | the SBP ansatz is an **exact K = 0 translation eigenstate** (⟨T_d⟩ = 1). The phase head is a sum over tokens, so it keeps that. |
| network conditioning | (cos, sin) of the bond flux θ/L, not of θ (see `Twist.couplings`). |

### Which current is ρ_s
- `current` is the Hellmann–Feynman term J_HF = ⟨dH/dθ⟩. Its error is first order in the state's error.
- `current_full` adds the response term R = 2 Re⟨(O_θ − ⟨O_θ⟩)* (E_loc − E)⟩, with O_θ = ∂ log ψ/∂θ.
- **J_HF + R is the derivative of the variational energy, so its slope gives ρ_s.**

### Measurement groups of a flux run
The drivers' default since 2026-12-21: `FLUX_GROUPS="energy current current_full curvature reweight"`.
`run_fnqs.py`'s own default without `--measure_groups` is unchanged: energy, current, translation.

| group | what it measures |
|---|---|
| `energy` | E(θ) of each twist, on its own batch |
| `current` | J_HF |
| `current_full` | J_HF and R, stored apart |
| `curvature` | d²E/dθ² from one batch, **at θ = 0 only** (since 2026-12-22; `calculate_curvature(origin_only=True)`, the other members skip it like `reweight`): the estimator of `current_full`, differentiated by a central difference θ ± δ on the same samples |
| `reweight` | E(θ_k) − E(0) for every twist of the same U, on the θ = 0 member's samples, with weights \|ψ_k/ψ_0\|² |

More on `reweight`:
- Only the θ = 0 member does any work; it writes `energy_rw_<θ=0 stem>.npy`, one row per twist:
  [θx, θy, dE, var_dE, E_k, ess, N_mc], whole lattice.
- One batch serves every twist, so its noise cancels in the differences.
- ess is the effective sample fraction. Well below 1, the reweighting cannot be trusted.

`stiffness.collect` reads both new files into each row (`_curvature`, `_reweight`). The
summary stiffness page adds one row per group when that group's files exist.

**Checked 2026-12-21** on a 4×4, Ne = 10, U = −4 flux run on CPU (10 training steps, 2048
measurement chains; scratch only):
- `reweight`: the θ = 0 row gives dE = 0, and the effective sample fraction is 0.998 or more
  at every twist. The error on the differences is 2e-5 to 2.4e-4 per site, against 6.4e-3 for
  one direct E(θ).
- Reweighting to θ = ±δ (δ = 1e-3 rad) on the samples that `current_full` and `curvature` use:

  | | reweighted | estimator on the same samples |
  |---|---|---|
  | slope along x | 0.0417 | J_HF + R = 0.0423(78) |
  | slope along y | −0.0033 | J_HF + R = −0.0029(24) |
  | curvature along y | 0.29406 | d²E = 0.29428(69) |
  | curvature along x | 16.5 (error roughly 5) | d²E = 7.5(3.5), about 1.5σ |

  The x curvature is noisy because this network is barely trained: R is large.
- On the summary page the inner reweighted points sit on the integrated J_HF + R fit, which
  comes from separate batches at each twist.

**Cost per twist** on that CPU test: `current_full` 38 s, `curvature` 240 s (6.3×). `reweight`
took 91 s, once, at θ = 0 for 6 targets. Scaled to the production runs this is an estimate:
`curvature` at every twist may add roughly 2–3 h of measurement per U on 8×10 with 13 twists.
**Measured (job 7757174, 8×10, 4 H100, 8192 chains per twist):** per twist `energy` ~5 s,
`current` ~10 s, `current_full` ~3 min, `curvature` ~20 min; `reweight` ~13 min once. That
is 5.4 h of measurement per U, 4.4 h of it `curvature`, against 3.1 h of training. Only
its θ = 0 value enters ρ_s, so since 2026-12-22 it is measured there alone (about 1.3 h of
measurement per U). Its d²E/dθ² row on the stiffness page then has one point per run.
Runs measured before keep their files at every twist.
- What the current measurements already give: the diamagnetic part ⟨∂²H/∂θ_a²⟩ = −K_a/L_a²
  (K_a the kinetic energy on the a-bonds), so ρ_s^dia = −K_a/N (8×10 U = −0.1:
  0.892 + 0.688 = 1.580 = −K/N). The one-batch `hf` and `dia` columns agree to every printed
  digit (U = −0.1 and −2), so the J_HF-only ρ_s is essentially −K_a/N. The full d²E needs the
  wavefunction's response (∂ log ψ at the hopped configurations, ∂² log ψ), which only the
  θ ± δ re-evaluation provides.

### Trust checks (printed by `stiffness.py report`)
- **R(0) = 0** within 2σ. Time reversal requires it. If it fails, the state at θ = 0 is not stationary.
- **The cubic term of the J fit = 0** within 2σ. If not, J is not linear over the window: the twists are not stationary, or a level crossing is near.
  **`--trim` (default on, since 2026-12-21):** where it fails, every current fit of that run and
  axis (J_HF + R, J_HF, R) is redone once without the twists at ±θ_max, leaving 5 of 7. The
  cut is decided on J_HF + R, or on J_HF where there is no `current_full`. The report prints
  `TRIMMED`, and the figures cross the left-out points with ✕. `--no-trim` reproduces the old
  output byte for byte. Expect the ρ_s error bar to roughly double: a cubic fit to 5 points is
  much looser than to 7.
- The linear term b of the E(θ) fit must vanish. The quartic d must be small.

E(θ) fits are usually uninformative: the errors on c are much larger than c. The current
fits carry the information.

### Closed shells, sectors, crossings
- Use a closed shell, so that E(θ) is analytic and even about the expansion point.
- The ansatz is momentum projected: it is K = 0 only. So level crossings into other K sectors
  at finite θ do **not** matter. What matters is:
  - the θ = 0 interacting ground state lies in the sector the ansatz represents;
  - the same-K gap is large. At U = 0 the lowest same-K excitation is about 2 × the shell gap
    (two opposite particle–hole pairs).
- A 2π step of θ, applied to both spins, is a gauge transformation. It leaves the spectrum
  unchanged and shifts the uniform-gauge momentum label by Ne (mod L) per direction.

---

## Layout

| file | role |
|---|---|
| `run_fnqs.py` | the driver. Modes `U`, `V`, `Vd`, `UV`, `UVd`, `hopping` (coupling sweeps) and `flux` (twists). It trains, checkpoints and measures. |
| `hamiltonian.py` | `System`; the fixed-template Hamiltonians `hubbard_square_pbc` and `hubbard_square_twisted`; `current_operator` = dH/dθ. |
| `twist.py` | `Twist` (θ in units of π, flux θ/L, conditioning vector, file tag); `build_twists`; `flux_twists`. Also re-exported by `fNQS_k`. |
| `foundation_sbp.py` | `FoundationSBP` (FiLM-conditioned trunk + `PairingHead`) and `TwistedFoundationSBP` (+ the zero-initialised `PhaseHead`). |
| `warmstart.py` | starts a flux run from a trained sweep at one point (`--from_phase_diagram RUN --at 'U=-4.0' --from_step N`). It folds that point's FiLM conditioning into the bias. Also `transfer_lattice`: a coupling sweep started from a sweep on another lattice size (`--transfer_from RUN [--transfer_step N]`, see "Transfer learning to a bigger lattice"). |
| `observables.py` | correlation measurements (density, spin, pair, pair_onsite, bonds, paircond, mixed, translation). |
| `observables_twist.py` | the twisted energy, `current` and `current_full`. |
| `per_system.py` | per-system energies of a batch, and the measurement state. |
| `stiffness.py` | fits E(θ) and J(θ) of every flux run, prints the checks, draws the stiffness pages. |
| `exact.py`, `benchmark_ed.py`, `benchmark_flux.py` | exact diagonalization and benchmarks (`benchmark_flux.py`: a 1D ring with L = 8). |
| `compare_runs.py`, `summary.py`, `sweep_panel.py` | cross-run tables and panels. |
| `compare_uflux.py`, `comparison_Uflux_flux.py` | the joint U × twist run against the per-U flux runs: diagnostics vs \|U\| (`figures/uflux_<lattice>.pdf`), and training curves, currents, ρ_s and m*/m on one page (`figures/comparison_Uflux_flux.pdf`). |
| `runs.py`, `runs_attractive.py` | submission helpers for whole sweeps. |
| `stiffness_pipeline.sh` | **sourced** by `job_stiffness_L{8,12}.sh`. Stage `sweep` resumes and remeasures the U sweep; stage `flux` runs one flux run per U, stamped in `log_output/stamps/`. Its header explains resume behaviour. |
| `job_*.sh` | Slurm scripts (H100; 1 node for L8, 2 nodes × 4 GPUs for L12). |
| `figures_U.sh` | builds `figures/summary_U_square.pdf` (L×L, PBC) and `figures/summary_U_rectangle.pdf` (Lx×Ly, spin APBC; twist pages only); its header documents every non-default option. |
| `notes/stiffness_notes.tex` | working notes on the stiffness: Hamiltonian and definitions; estimators (energy, currents and how each part is evaluated, one-batch curvature, reweighting); the checks; boundary conditions (closed shells, spin APBC, re-gauged observables); n_d and S(π,π) vs Kyung et al. PRB 74, 024501; the highlights pages. It includes pages of `figures/summary_U_{square,rectangle}.pdf` by number (macros at the top), so check them if those files gain pages. Build with `latexmk -pdf` (module `texlive/20240312`), or save in VS Code: LaTeX Workshop is set up in `SingleBand/.vscode/settings.json`. |
| `plotting_scripts/` | **copies** of `~/FH+V_AFQMC/fNQS/plotting_scripts`, taken 2026-12-14. A fix wanted in both places has to be made twice. Style lives in `Tachys/plotstyle.py`. |
| `fNQS_twist_tests/` | a frozen copy of `fNQS/` as of 2026-12-13, with its own README. It is reference only; do not edit it. |

**Not in git** (see `.gitignore`):
- `states/<run>/`: `checkpoints/` (one, keep = 1), `energy.npy`, `energy_<tag>.npy` (columns
  step, E per site, Var per site) and `foundation.json` (the batch manifest).
- `results/<run>/<observable>/…npy`: measured observables.
- `figures/` and `log_output/`.

### Run names
- Sweep: `fNQS_U_L{L}_Ne{Ne}_t{t}_Nmc{per-system}_sbp{nhead}_{f}_{layers}_lr{eta}`
- Flux: `fNQS_flux_L{L}_Ne{Ne}_U{U}_t{t}_tp{t′}_tn{tn}_Nmc{per-twist}_sbp16_4_6_lr{eta}`
- Observable stems: `L{L}_Ne{Ne}_{system tag}[_thx…_thy…]_Nmc{measure chains}_…`

`foundation.json` lists every stem. Readers find files through it, so never hand-edit stems.

---

## Workflow

```bash
source ~/Emery_Project/tachys_arch_env/bin/activate        # tachys + tachys_architectures, JAX

# 1. the U sweep: one network, 13 U values
python run_fnqs.py --L 8 --Ne 50 --mode U --values_a 0.0 -1.0 ... -12.0 --grid zip \
    --N_mc 8112 --nhead 16 --f 4 --num_layers 6 --film_hidden 64 --add_pairing_bias 0 \
    --N_steps 5000 --eta 0.005
# 2. flux runs warm-started from it (normally via job_stiffness_L*.sh -> stiffness_pipeline.sh)
python run_fnqs.py --L 8 --Ne 50 --U -4.0 --mode flux --n_twist 3 --flux_max 0.05 \
    --from_phase_diagram states/fNQS_U_L8_Ne50_... --at 'U=-4.0' --from_step 6000 \
    --N_mc_per_system 512 --N_mc_measure 8192 --N_steps 2000 --eta 0.002 \
    --measure_groups energy current current_full
# 3. fits, checks, pages
python stiffness.py --run '*flux_L8*'
bash figures_U.sh                                           # figures/summary_U_{square,rectangle}.pdf
```

Standard settings (the defaults of `stiffness_pipeline.sh` and `job_sapbc_L8x10.sh`; updated 2026-12-22):
- **sweep:** 5000 steps at lr 0.005 (`ETA`, `N_STEPS_TOTAL` / `SWEEP_STEPS`).
  **Measures `szq` (the full-spin S(q)) by default** since 2026-12-22 (`run_fnqs.OPT_IN`
  is empty; `szq` is last, so the other groups keep their RNG stream), and **`pair` is cheap
  at every size** (x axis, y axis and the diagonal; before, only for N > 64).
  `stiffness_pipeline.sh`'s sweep stage still passes `--no-pair_cheap`, so re-measuring the
  L8/L12 sweeps does not replace their full maps.
- **flux:** 7 twists per axis over |θ| ≤ 0.05π, **1000 steps at lr 0.002** (`FLUX_STEPS`,
  `FLUX_ETA`; the sweep keeps its own `ETA`), 512 chains per twist, 8192 for the measurement,
  warm-started from the sweep's last step (`FLUX_FROM_STEP`, default = the sweep's steps).
  1000 steps since 2026-12-22 (2000 from 2026-12-21). `run_fnqs.py --mode flux` without
  `--eta`/`--N_steps` now also defaults to 0.002 / 1000 (a sweep: 0.005 / 3000, as before).
- **A flux run trained to `FLUX_STEPS` or beyond** (e.g. a 2000-step run under the 1000-step
  default) is measured, never retrained, and stamped `_s<the steps it has>` (both drivers,
  2026-12-22). `job_sapbc_L8x10.sh` then measures only the twists missing a file of
  `FLUX_GROUPS` (`--only_systems`), so a job killed while measuring picks up where it stopped;
  with a flux stage it refuses to start while another running job has its name.
- **`job_sapbc_L8x10.sh` stage `remeasure`** (not in the default `STAGES`): `--measure_only
  $REMEASURE_GROUPS` (default `szq pair`) on the sweep's checkpoint `REMEASURE_STEP`
  (default the newest; the load restores the newest, so another step is refused).
- **`job_12x15_szq_pair_flux.sh`** (2026-12-22, H200, 3 days): on the 12×15 transfer-learned
  sweep at its final step 2000, remeasure `szq pair`, then flux at U = −0.1, −2, −4, −6, −8,
  −10, −12 (1000 steps, lr 0.002, warm started from step 2000), then figures. Submit with
  `--dependency=afterok:7757781` (the sweep job). The remeasure stage skips a group whose
  files exist for every system (`missing_groups`; `REMEASURE_FORCE=1` measures anyway); the
  sweep job measures cheap `pair` itself, so normally only `szq` is added. Estimated ~7 h per
  flux U (not measured yet). Dry-run with `LAUNCH=echo` on a stand-in step-2000 checkpoint.
- **`job_8x10_szq_pair_flux.sh`** (2026-12-22; job name `sapbc_L8x10_szq_flux`, so it can run
  beside job 7757174, with which it shares no run directory): remeasure `szq pair` on the
  8×10 sweep at step 6000; new flux runs at U = −10, −12 (1000 steps, lr 0.002, curvature at
  θ = 0 only); figures. Dry-run with `LAUNCH=echo` and checked on CPU: the remeasure command
  loads step 6000 and measures `pair, szq`. The twist-resume path was checked on a copy of the
  U = −2 run (loads step 2000, trains 0 steps, measures only the 9 unfinished twists).
- **Earlier runs used other settings.** The L8, L12 and 8×10 sweeps on disk are at step 6000
  (5000, then 1000 more with U = 0 excluded from the gradient). Their first flux runs took
  1000 steps at lr 0.005. checkpoints keep = 1, so a flux stage on these sweeps needs
  `FLUX_FROM_STEP=6000`.
- **Flux stamps** are now `log_output/stamps/flux_<run dir>_s<steps>.done`. The run directory
  carries the lr, so a run at a new lr or step count is no longer skipped as already done.
  The old stamps were renamed to this scheme on 2026-12-21.

### Transfer learning to a bigger lattice (2026-12-21)
`run_fnqs.py --transfer_from <sweep dir>` starts a NEW coupling sweep (step 0, fresh MARCH
state) from a trained sweep on a smaller lattice (`warmstart.transfer_lattice`). The
architecture must match, and so must `--spin_apbc`; Ne and the lattice may differ.
- **Copied unchanged** (84 of 94 leaves for sbp16_4_6): everything that does not depend
  on the lattice.
- **Re-indexed**, 8 leaves: the displacement-indexed `trunk/layers_k/attn/alpha` and
  `output_layer/W`, `W_imag`, whose last axis is the cell count.
  - Each target displacement is mapped to the source's cell at the same minimum-image
    displacement.
  - It is rescaled by the ratio of the softmax distance decays, so that the kernel the
    forward pass uses (leaf × decay) equals the source's.
  - A source L/2 cell, which holds both ±L/2 on its torus, is split evenly over the
    target cells it becomes.
  - Displacements beyond the source's reach start at zero.
- **FiLM input** re-standardised exactly when the coupling tables differ (the identity for
  the same U list).
- **Checked on the 8×10 sweep at step 6000** (scratch `test_transfer.py`):
  - 8×10 → 8×10 is the identity: parameters to 4e-16, log ψ to 2e-12.
  - 8×10 → 12×15 reproduces every attention and pairing kernel within the source's reach
    to 3e-10 relative, and conserves its total weight.
  - 55% of the 12×15 displacements are within reach; 4% of the trained pairing kernel's
    weight sits on the 8×10 L/2 shells.
- **Job:** `job_sapbc_L8x10.sh` with `TRANSFER_FROM=` (see its header for the 12×15
  command: 2000 steps, sweep stage only, H200). `foundation.json` records
  `transferred_from` (run, step, lattice, Ne), and keeps it on resume and re-measurement.

Things that bite:
- `--measure_only` with a different `--N_mc_measure` changes the stems. `foundation.json` is then
  not rewritten and the files land beside the old ones.
- A flux run is **not** a resume (`--from_phase_diagram` restarts the step counter). The
  pipeline's stamps prevent retraining. A finished checkpoint without a stamp is measured,
  not retrained.
- The `--pair_cheap` default is on at every size since 2026-12-22 (before: L > 8 only). n(k) needs the full pair map
  (`--no-pair_cheap`).
- Chains per device must be a multiple of 4, and `--N_mc` must divide by the number of systems.
- **Hardware:** full fp64 conv throughput is low; an H100 is only about 2× an A6000. The 2-node
  L12 jobs need nodes from one InfiniBand fabric. `ib-h100p` exists only on the `gpu`
  partition's icelake H100 nodes, not on `gpuxl`.

---

## State of the runs (2026-12-21)

| lattice | sweep | flux runs (U) | status |
|---|---|---|---|
| 8×8, Ne = 50 | `fNQS_U_L8_Ne50_…_lr0.005`, 6000 steps | −2, −3, −4, −6, −8, −10, −12 | checks pass. U = −4 cubic at 2.0σ (borderline); U = −12 R(0) at −2.6σ but tiny (3e-5). |
| 12×12, Ne = 114 | `fNQS_U_L12_Ne114_…_lr0.005`, 6000 steps | −2, −3 (lr 0.002), −4, −6 (lr 0.005) | U = −4 and −6 pass. U = −2, −3 at lr 0.002 and 2000 steps: each still fails one check, but only just (U = −2 cubic at 2.3σ, U = −3 R(0) at 2.8σ), down from ~4–5σ at 1000 steps; at lr 0.005 they had failed with R(0) at 6.7σ / 7.2σ and the energy rising. See below. |

- **L12 retrain at lr 0.002** (`job_retrain_L12_flux.sh`, job 7722740, finished 2026-12-18):
  U = −2 and −3 from the sweep at step 6000, 1000 steps. The energy stays flat at the warm start
  (no upward drift). Checks (θ_x):

  | | R(0) | cubic | χ²/dof full | ρ_s HF | ρ_s HF + R |
  |---|---|---|---|---|---|
  | U = −2, lr 0.005 | +0.0070(11) ✗ | −6.5(16) ✗ | 15.9 | 0.767(26) | 0.933(29) |
  | U = −2, lr 0.002 | −0.0046(9) ✗ | +7.4(17) ✗ | 1.6 | 0.769(26) | 0.722(30) |
  | U = −3, lr 0.005 | +0.0111(15) ✗ | −12.6(32) ✗ | 8.0 | 0.722(32) | 0.822(42) |
  | U = −3, lr 0.002 | +0.0002(4) ✓ | +14.7(39) ✗ | 0.8 | 0.725(36) | 0.572(54) |

  HF is unchanged by the step size; R and the cubic term **flip sign** with it, so J_HF + R at
  U = −2, −3 is still set by the twist optimisation, not settled. Next: `FLUX_STEPS=2000` or
  lr 0.001 and see whether R(0) and the cubic converge.
- **Joint U × twist run (new 2026-12-18, not yet submitted):** `run_fnqs.py --mode flux --flux_U U1 U2 …`
  trains one network on every (U, θ) pair. The conditioning is [System couplings (5), twist (8)]
  (`Twist.with_system`). `--from_phase_diagram` without `--at` warm-starts every U at once
  (`warmstart.transfer_joint`), with the FiLM coupling rows exactly re-standardised and the twist
  rows set to zero.
  - **Checked (CPU):** on the real L8 sweep at step 6000, all 91 members (13 U × 7 θ) reproduce
    the sweep's log ψ exactly (difference 0). A U subset differs by 1e-7 (float32). Without
    `--flux_U`, a 4×4 flux run is byte-identical to the old code (29 `.npy` files + manifest).
  - **Stems and readers:** joint stems carry `_Uflux`, because `obs_path` finds files by stem
    across all of `results/`. `stiffness.py` reads a joint run as one `JointSlice` per U, and
    only when `--run` contains `Uflux`, so the `summary_U_*.pdf` files are unaffected.
  - **Job and figure:** `job_uflux_L8.sh` runs all 13 U, 96 chains per member (8736 in total),
    2000 steps at lr 0.005 with U = 0 excluded, then measures energy, current and current_full
    (N_mc_measure 8160). `compare_uflux.py` compares the joint run with the per-U runs:
    ρ_s, E(0) − E_sweep, R(0)/σ and Var(E_loc).
- **Joint U × twist run on L8 finished** (job 7733981, 2000 steps, all 91 members measured).
  `comparison_Uflux_flux.py` → `figures/comparison_Uflux_flux.{pdf,png}` (2026-12-21):
  - From U = −4 down to −12, ρ_s (J_HF + R) and m*/m agree with the per-U runs well inside the
    error bars. For example, U = −8 gives 0.454(44) against 0.461(44).
  - At U = −2 and −3 the joint run's J_HF + R gives a lower ρ_s, 0.668(60) and 0.661(64),
    than its own J_HF does, 0.77 and 0.72. The response term R is large at the outer twists
    (θ = ±0.05π), so these states are not yet stationary there (the same symptom as L12 at
    small |U|).
  - The ρ_s numbers are from `stiffness.collect`'s `--trim` (on by default): wherever the cubic
    term of J_HF + R is beyond 2σ, the fit drops θ = ±0.05π and uses 5 twists. That happens at
    joint U = −2 (3.4σ) and −3 (2.5σ), at per-U U = −4 (2.0σ), and at the untrained joint U = 0.
    Even after the trim, joint U = −2 and −3 have J_HF + R below J_HF. The figure crosses out
    the dropped twists and draws each fit line only over the twists it used.
  - E(θ = 0) at the end of training: the joint run is within 0.5e-4 of the sweep at every U.
    The per-U runs sit higher at U = −4 (+2.1e-4) and U = −8 (+1.6e-4).
  - Var(E_loc) during training is about the same for both (compare running means, not
    medians: on 96 chains a median reads low).
  - The joint run's U = 0 members were excluded from training. Their J_HF + R gives
    ρ_s ≈ 29, which is meaningless, so the figure leaves them out.
- **L12 U = −2, −3 lr 0.002 continued to 2000 steps** (`FLUX_STEPS=2000 job_retrain_L12_flux.sh`,
  job 7732950, finished 2026-12-19). The step-1000 states and results are backed up in
  `backup/flux_L12_lr0.002_step1000/`; the step-2000 files replaced them under the same stems, so
  `summary_U_square.pdf` uses step 2000 (redrawn 2026-12-21; the step-1000 PDF is
  `figures/summary_U_lr0.002_step1000.pdf`). Checks (θ_x), step 1000 → step 2000:

  | | R(0) | cubic | χ²/dof full | ρ_s HF | ρ_s HF + R |
  |---|---|---|---|---|---|
  | U = −2 | −0.0046(9) → −0.0009(6) ✓ | +7.4(17) → +3.2(14) ✗ (2.3σ) | 1.6 → 1.9 | 0.769(26) | 0.722(30) → 0.725(28) |
  | U = −3 | +0.0002(4) → +0.0010(4) ✗ (2.8σ) | +14.7(39) → +2.4(21) ✓ | 0.8 → 1.5 | 0.725(36) → 0.724(32) | 0.572(54) → 0.713(38) |

  Both moved toward passing; each still fails one check at 2–3σ. ρ_s HF + R now agrees with HF.
- `stiffness.collect` now keeps, of runs that differ only in `_lr<eta>`, the one at the
  **smallest** eta (`supersede_lr`; `--all_lr` reads both). So `summary_U_square.pdf` and every
  `stiffness.py` page use the lr0.002 runs at L12 U = −2, −3. Side-by-side figures:
  `figures/L12_flux_U23_lr0.00{2,5}/`.
  **Since 2026-12-21 a run with no measured energy** (no `results/<run>/energy_meas/*.npy`:
  a job that died or is still training) **never supersedes a measured one.** Before that, the
  empty lr0.002 directory of the failed 8×10 U = −0.1 job (7754378, out of GPU memory on its
  first step) had silently dropped the measured lr0.005 U = −0.1 run from every stiffness
  page. Checked on every flux run: that is the only selection the fix changes.
  **Tightened 2026-12-22:** a run counts as measured only when every stem of its
  `foundation.json` has its `energy_meas` file, so a run whose measurement is still under way
  (8×10 U = −2 at lr 0.002 had 2 of 13) does not supersede either. Once job 7757174 has
  measured the 8×10 lr 0.002 runs, `bash figures_U.sh` picks each one up as it completes.
- **8×10 flux at lr 0.002, 2000 steps (job 7757174, running 2026-12-22):** U = −0.1 done and in
  `summary_U_rectangle.pdf`. ρ_s (J_HF + R) = 0.892(1) θ_x and 0.688(2) θ_y, which is the free
  band (m*/m = 1.000). R(0) and the cubic pass on both axes. It is the first run with the
  `curvature` and `reweight` rows: d²E/dθ² per site = 0.0139 / 0.0069, and L²·that matches
  the current-fit ρ_s. The reweighted E(θ) − E(0) lies on the integrated fit.
- **12×15 sweep in `summary_U_rectangle.pdf` (2026-12-22):** page 3 has its optimization curves
  (13 U) and the variance page has its Var(E_loc)/N against |U|. The sweep is still training
  (job 7757781, step 1310 when drawn) and is not measured yet, so its variance points are
  the mean of the last 100 training steps (`plot_curves.sweep_variance`'s fallback), not a
  measurement. At U = −0.1 it is still far from converged (Var/N ≈ 2.5e-2, E/N drifting up).
  Rerun `bash figures_U.sh` as it trains.
- **Flux training pages (2026-12-22):** in both summaries, each U sweep's curves page is
  followed by `plot_V_phi.flux_curves_page`: one column per measured U of that lattice, the
  run the stiffness pages use (`stiffness.supersede_lr`, and only if every twist is measured),
  its θ = 0 member's training E/N (top) and Var(E_loc)/N (bottom). Lines: the mean over the
  last 200 steps (dotted), θ = 0 measured (orange, MC band), and the U sweep's measured value
  at that U, the warm start (grey dashed), with Δ = flux − sweep in σ. A sweep with no
  measured flux run (12×15) gets no such page. Square file: 14 pages (L12 curves, L12 flux,
  L8 curves, L8 flux, variance, Φ, gap, maps…, stiffness p11, highlights p12, two scales
  p13, n_d p14). Rectangle file: 7 pages (8×10 curves, 8×10 flux, 12×15 curves, variance,
  stiffness, highlights p6, n_d p7). `notes/stiffness_notes.tex` updated to these numbers.
- **ρ_s by two more routes on the ρ_s panel (2026-12-22)**, drawn only where a run measured the
  group (`stiffness.RHO_EXTRA`, `rho_extra`; the standalone stiffness page too, not m*/m),
  moved sideways by ±0.12 in |U| so they do not hide the current-fit points:
  - diamonds: `fit_reweight`, the reweighted E(θ) − E(0) fitted as bθ + ½(d²E/dθ²)θ² + qθ⁴
    through the origin (ess < 0.5 dropped). **Its error bar is an upper bound**, Σ|w_i|σ_i: the
    twists share one batch and the file keeps only their variances. `stiffness.py report`
    also prints the uncorrelated error (about half);
  - down triangles: `curvature_at_origin`, the one-batch full d²E/dθ² at θ = 0, with no fit.
  - 8×10 U = −0.1 (lr 0.002): current fit 0.8921(13) / 0.6882(16); reweighted 0.8925(18) /
    0.6880(38); one batch 0.89203(13) / 0.68838(82) (θ_x / θ_y). The square runs have neither
    group, so `summary_U_square.pdf` is drawn exactly as before.
- **n_d and S(π,π) page (2026-12-21)**, the last page of both summaries
  (`plot_V_phi.spin_docc_page`, `--spin_docc`, default on; square page 14, rectangle page 7
  since the flux-curves and 12×15 pages were added on 2026-12-22,
  which `notes/stiffness_notes.tex` includes by number):
  - n_d = ⟨n↑n↓⟩ from R = 0 of the onsite_pair file, with the limits n²/4 and n/2.
  - S(π,π) = (1/N) Σ_ij e^{iQ·(r_i−r_j)} ⟨S_i·S_j⟩, the **full** spin. Read from the new `Sq`
    file where one exists (per-sample errors); otherwise from the `spin` group's SS file:
    S^zS^z over all pairs plus the transverse channel from its 4 central origins. That gives
    the same mean but no error bar (open markers).
  - Squares: T/(2S_zz) = 0.96–1.05 (L8, U = −1 … −8), so the states are close to singlets.
  - Untrained members (`excluded_training_tags`: U = 0 on the squares, whose n_d is 6–7% above
    the exact (n/2)²) are left out.
  - 8×10 has no S yet: `spin` is refused under the spin APBC. `job_8x10_szq_pair_flux.sh` (not
    yet submitted; it supersedes `job_measure_szq_L8x10.sh`) measures `szq` and `pair` on the
    step-6000 sweep; then rerun `figures_U.sh`.
- **New measurement group `szq`** (`observables.calculate_spin_structure`, 2026-12-21):
  S(q) = S_zz(q) + T(q) at every q, per sample. S_zz is |FFT S^z|²/N over all pairs; T is
  ½⟨S⁺_0S⁻_R + h.c.⟩ from the 4 central origins, Fourier summed per sample. Stored as
  [res, var] of shape (Lx, Ly, 3), channels (S, S_zz, T), in `results/<run>/Sq/`.
  - **Opt-in** (`run_fnqs.OPT_IN`), last in the measurement order, so the default sets and
    the RNG streams are unchanged. Checked: a 4×4 PBC sweep with the default groups gives the
    same 18 files byte for byte with the old and the new code (CPU).
  - **Under the spin APBC** the spin flips are dressed, ½(e^{iθ}S⁺_iS⁻_j + e^{−iθ}S⁻_iS⁺_j),
    θ = −(φ↑−φ↓)·R in the minimum image (`spin_flip_dressing`, `SPIN_FLIP_SIGN = −1`).
    S^z is gauge invariant.
  - **Checks (ED, 3×4, Ne = 8, U = −4; scratchpad):**
    - Gauge: the dressed spin-APBC transverse correlations equal the charge-APBC ones to
      1.2e-16; with the other sign they differ by 6.4e-2, and the raw ones by 3.2e-2.
    - End to end: on the 3×4 spin-APBC test network, S, S_zz and T match ED at every q within
      0.86σ (median 0.3σ). The exact ground state has T = 2 S_zz (a singlet).
  - A static χ_sp(π,π) was tried first and dropped at the user's request. Its single-mode
    bound 4S_zz²/f with f = −E_kin/N was 91–100% of exact on 4×4 and 2×4 (ED).
- **Fixed 2026-12-18: the E(θ) error bars in `stiffness.read_run` were √N too large** (8 on
  L8, 12 on L12): it took √(file[1]/N_mc) for the error of E/N, but the file stores
  Var(E_loc)/N, so the error is √(file[1]/(N·N_mc)) (as `plot_curves.measured_energy` has it).
  Only the energy route was affected, not ρ_s from the currents. With the right bars, the energy fits come out at
  χ²/dof ≈ 1 and show three new flags: L8 U = −8 χ²/dof = 24, L12 U = −4 linear term
  at 3.3σ, and at L12 U = −2, −3 (lr 0.002) the energy and current routes differ by 2.2σ.
- θ = 0 measured energy, flux run against the sweep's step 6000 (correct errors, no
  autocorrelation): L12 U = −2/−3 at lr 0.005 are higher by +3.5e-4 (4.1σ) / +1.7e-4 (2.1σ); at lr
  0.002 they match (−0.1σ / −1.0σ). L12 U = −4/−6 match. L8: all within 1.2σ, except
  U = −4 (+2.1σ) and **U = −8 (+1.5e-4, 4.2σ)**.
- `figures_U.sh` must run in `tachys_arch_env`: in another env `stiffness.py` does not import
  and the stiffness, highlights and two-scales pages are silently dropped (9 pages instead of 11).
- **`summary_U.pdf` is split (2026-12-21)** by `plot_V_phi.py --geometry {square,rectangle}`,
  which filters the sweeps and every lattice the stiffness, highlights and two-scales pages
  collect. `summary_U_square.pdf` has the 11 pages that `summary_U.pdf` had before the 8×10
  flux runs existed.
  `summary_U_rectangle.pdf` has only the on-site pair observable (spin APBC), so `twist_summary` writes the
  sweep's optimization curves (lattices with flux runs, plus any sweep at least as large as the
  smallest of them, so 12×15 but not 4×5: `sweep_lattices`, 2026-12-22; smallest lattice
  first), Var(E_loc)/N against
  |U| with the 8×8 and 12×12 sweeps as thin grey references (`rect_variance_page`), the
  stiffness page, and a highlights page (`rect_highlights_page`): Φ on-site only, ρ_s and m*/m
  per axis, Δ from the on-site plateau |U|√P₀(∞) only (the n(k) fit needs the bond pair
  files), and T* = Δ_os/1.764 with T_BKT = (π/8)ρ_s. The squares are drawn on it in thin grey
  with the same estimators; `onsite_rows` reproduces `gap_estimates.onsite_gap` exactly on
  both square sweeps. On 8×8 the plateau Δ is ~20% above the BCS+Z Δ that the square
  summary's T* uses, so compare T* across the two files with that in mind. The stiffness
  page has ρ_s and m*/m per axis in its bottom row. `plot_V_phi.highlights_page` sorts lattices with `_lattice_order` (int and
  `'8x10'` keys crashed `sorted`) and draws one line per twist axis (θ_y dash-dot, open markers).
- **Trimmed by `--trim` (2026-12-21), ρ_s from J_HF + R, all 7 twists → without ±0.05π:**

  | run | cubic, all 7 | ρ_s HF + R | ρ_s HF |
  |---|---|---|---|
  | L8 U = −4 θ_x | 2.0σ | 0.628(39) → 0.619(69) | 0.671(37) → 0.670(68) |
  | L12 U = −2 θ_x (lr 0.002, 2000 steps) | 2.3σ | 0.725(28) → 0.736(49) | 0.769(26) → 0.769(49) |
  | 8×10 U = −2 θ_x | 2.7σ | 0.694(79) → 0.881(106) | 1.031(30) → 1.031(54) |
  | joint L8 U = −2 θ_x | 3.4σ | 0.674(44) → 0.668(60) | 0.767(27) → 0.767(50) |
  | joint L8 U = −3 θ_x | 2.5σ | 0.652(49) → 0.661(64) | 0.723(33) → 0.726(60) |

  Every other run and axis is unchanged. The joint run's U = 0 member is also trimmed (it is
  untrained and not drawn anyway). After the cut, the joint U = −2, −3 J_HF + R is still about
  0.07–0.1 below J_HF, so that gap does not come from the outer twists alone. The 8×10
  U = −2 θ_y J_HF + R has a far-off point at −0.05π, but with an error bar so large that its
  cubic is only 0.7σ, so it is not trimmed. Redrawn with the trim: both `summary_U_*.pdf` and
  `comparison_Uflux_flux.pdf` (whose U = −4 per-U entry is now the trimmed 0.619(69)).
- `plot_V_phi.pick_runs` skips spin-APBC sweeps (no pair observables, and their stems do not
  parse with `TAG_RE`); before that, `figures_U.sh` crashed once the `_sapbc` sweeps existed.
- `summary_U_square.pdf`, page 11 (the stiffness page; page 9 before the flux-curves pages of 2026-12-22):
  - top row: E(θ) for L8 and L12 side by side, with the integrated J_HF + R fit;
  - middle row: J_HF and J_HF + R in separate panels per lattice;
  - bottom row: ρ_s for L8 and L12 side by side, on shared axes. m*/m is no longer on
    this page (changed 2026-12-18); the standalone `stiffness.py` page still draws it.
  - **only where a run measured the `reweight` group** (added 2026-12-21): a second row,
    E(θ) − E(0) per site reweighted from the θ = 0 samples, with the integrated J_HF + R fit.
    Points whose effective sample fraction is below 0.5 are drawn open.
  - **only where a run measured the `curvature` group** (added 2026-12-21): a row of
    d²E/dθ² per site between the currents and ρ_s.
    - It shows d²E/dθ² from one batch per twist (`observables_twist.calculate_curvature`):
      filled is the HF part, open is the full derivative. The curve is the J_HF + R fit,
      differentiated; its value at θ = 0 is the quoted ρ_s.
    - `stiffness.collect` reads the files into each row as `manifest["_curvature"]`
      (`read_curvature_cut`).
    - Before any run had these files the pages were unchanged (checked pixel for pixel,
      square and rectangle). The first real files, 8×10 U = −0.1 at lr 0.002 (2026-12-22), are
      consistent with the current fit (see the 8×10 lr 0.002 entry above).
    - The `curvature` group itself is uncommitted, and no record shows it was ever tested
      against the current-fit ρ_s or against ED. Validate it before you rely on it.

---

## In progress: rectangular lattices with a spin APBC

Decided 2026-12-17; the specification is §8 of `fNQS_twist_tests/notes/fnqs_architecture.pdf`.
**`--spin_apbc` is implemented, uncommitted** (2026-12-17), on top of the uncommitted rectangle
support (`--Lx/--Ly`, per-axis flux) in `hamiltonian.py`, `twist.py`, `run_fnqs.py`,
`observables*.py`, `warmstart.py`, `exact.py`, `stiffness.py`. Without the flag the driver
reproduces the committed version **byte for byte**. Checked on a 4×4 sweep plus a warm-started
flux run, all 55 output `.npy` files, with `XLA_FLAGS=--xla_gpu_deterministic_ops=true`; without
that flag even two runs of the committed code differ from step 1 on.

**Goal:**
- **Systems:** 8×10 with Ne = 64, 12×15 with Ne = 144 and 16×20 with Ne = 256 (n = 0.8).
- **Sweeps:** U = −0.1, −1, …, −12.
- **Flux runs:** U = −0.1, −2, −4, −6, with `--flux_max 0.05`.

**Spin APBC: θ↑ = (π, π), θ↓ = (−π, −π), in the uniform gauge.**
- It differs from charge APBC by a 2π twist of the down spins, which is a gauge transformation,
  so the physics is identical.
- In this gauge the up sea is centred at +π/L and the down sea at −π/L. The pairs are (k, −k),
  so Q = 0 and K = 0, which the `PairingHead` can build.
- With charge APBC in the uniform gauge the pairs would carry Q = 2π/L, which the head cannot build.
- The flux runs add a charge twist δ to both spins; E(δ) is even.

Twist ranges at (π, π), for free fermions. Each entry is the largest |δ|/π up to which the
ground state stays at K = (0, 0), for a charge twist along x / along y. In brackets: an earlier
change of the ground state inside K = 0, which also matters for the K-projected ansatz.
A flux run needs |δ| ≤ 0.05.

| lattice | Ne | t′ = −0.2 | t′ = 0 | t′ = +0.2 |
|---|---|---|---|---|
| 8×10 | 64 | **0.009 / 0.010** | any (0.240) / 0.604 (0.266) | **0.007** / 1.000 (**0.007**) |
| 12×15 | 144 | 0.359 (0.108) / 0.143 | 0.068 / 0.132 | 0.139 / 0.183 |
| 16×20 | 256 | 0.197 / 0.263 | 0.300 / 0.430 | 0.082 / 0.076 |

8×10 fails the window at t′ = ±0.2, so it is t′ = 0 only. These come from a free-fermion scan
(2026-12-17): the occupied sets of both spins at ±(π, π) + δ, with K from their momentum sums.

**What `--spin_apbc` does** (`run_fnqs.py`, `warmstart.py`, `stiffness.py`):
- the sweep's Hamiltonians are `hubbard_square_twisted` at θ_s = (1, 1); every flux twist
  carries the same θ_s;
- the pairing kernel is complex (`--complex_pairing 1` is forced) and MARCH runs `mode="complex"`;
- names carry `_sapbc`, and the manifest records `spin_apbc` and `theta_s`;
- refused: open shells (free-shell check), `--couplings auto`, and a warm start whose source
  differs in `spin_apbc`;
- observables that move one spin alone carry a gauge phase e^{±iφ·R}, so they are **skipped**,
  not corrected: `spin`, `holespin`, `holeholespin`, `bonds`, `paircond`, `mixed`;
- **`szq` (the full-spin S(q)) is measured, with the spin flips dressed** by e^{∓i(φ↑−φ↓)·R}
  (2026-12-21, checked against ED; see "n_d and S(π,π) page" above);
- **`pair` (extended s, d, p) is measured since 2026-12-21, dressed with the Peierls phases**
  (`observables.pair_dressing`, `calculate_paircorrs(bond_phase=...)`, passed by `run_fnqs.py`
  from the run's own `Twist.flux_of`). A pair block (d1, d2) gets e^{iφ↑·R} e^{iφ↓·(R+δ2−δ1)}, which
  under the spin APBC is e^{iφ↓·(δ2−δ1)}: R-independent, but π/8 per bond on 8×10, so an
  undressed s or d correlation is partly rotated into p. The up and down one-body slots get
  e^{iφσ·R} with R in the minimum image (their sign at R = L/2 is the APBC itself). Checks:
  - `check_spin_apbc_pair.py` (exact, 3×4): the dressed correlations of the spin-APBC and the
    charge-APBC ground states (same physics, different gauge) agree to 6e-17 and are real to
    4e-17 at Ne = 8 (6e-16 at Ne = 6). The raw ones differ by up to 1e-1. With the dressing sign
    flipped they disagree by 1e-1, so the test can fail.
  - End to end (3×4, Ne = 8, U = −4, 4 heads, 2 layers, 800 steps, 8192 samples; scratchpad):
    E/N = −2.204095(65) vs ED −2.204270. Every channel and slot matches ED within 0.9σ
    (|NQS − ED| ≤ 1.2e-3); the dressed means are real to 1e-7.
  - `--pair_cheap` is dressed the same way (same state re-measured cheap: pair terms at 8 of 12
    displacements, NaN elsewhere; the one-body slot at all 12; every measured value within
    0.9σ of ED). 8×10 is cheap by default (Lx·Ly > 64).
  - Without `--spin_apbc` the output is byte-identical to the old code (4×4 PBC, all 5 files,
    deterministic XLA ops).
  - The error bars of spin-APBC files are conservative: `_stats` stores ⟨|O|²⟩ − |⟨O⟩|², which
    for a complex ψ includes the imaginary part of the local estimator (median |pull| 0.2
    instead of 0.67 in the end-to-end test).
  - Not done yet: re-measuring the 8×10 sweep (`--measure_only pair`, a Slurm job), and
    reading the files in `plot_V_phi` (`pick_runs` still skips `_sapbc` sweeps, whose stems
    `plot_nqs.TAG_RE` does not parse).
- `stiffness.py`: the free reference uses the band shifted by θ_s (checked against finite
  differences to 1e-7).

Why the kernel must be complex: a formal proof in §8 of the pdf (S ≠ −S, lemmas 1–3,
proposition 4, corollary 5), with numbers in `fNQS_twist_tests/notes/spin_apbc_pairing_kernel.md`.
The committed `PairingHead(complex=True)` is enough; `foundation_sbp.py` is unchanged.

**Tests** (A6000, 4 heads, 2 layers, U = 0 and −4 in one batch, 800 steps, 4096-sample
measurement):

| run | U = 0: E/N vs ED | U = −4: E/N vs ED |
|---|---|---|
| 3×4, Ne = 8, spin APBC | −1.609479(2) vs −1.609476 | −2.204207(96) vs −2.204270 |
| 4×4, Ne = 8, spin APBC | −1.414212(2) vs −1.414214 | −1.773066(87) vs −1.773009 |
| 3×4, Ne = 8, PBC (open shell at U = 0) | −1.499654(120) vs −1.5 (+2.9σ) | −2.159213(124) vs −2.159152 |
| 4×4, Ne = 8, PBC (open shell at U = 0) | −1.249402(190) vs −1.25 (+3.2σ) | −1.682206(125) vs −1.682471 (+2.1σ) |
| 4×4, Ne = 10, PBC (closed shell) | −1.499995(5) vs −1.5 | −2.045452(205) vs −2.045850 (+1.9σ) |

- **Translation:** ⟨T_d⟩ = 1 to 3e-6 in every run. The exact spin-APBC ground states are
  non-degenerate at K = 0.
- **PBC open shells at U = 0 stall:** a real translation-invariant pair function can reach
  their K = 0 ground state only as a singular limit (remark in §8).
- **Flux (3×4, U = −4, spin APBC):**
  - the warm start copies `W_imag`;
  - the training E(θ) along x and y follows ED (ρ_s = 0.576 / 0.797);
  - the current measurement was stopped before it finished.
- **Not yet run:** the refusal paths.
- The scripts and runs are in the session scratchpad, not in the repo.

**Still to do:**
1. Rectangles: review the working-tree changes, then commit them together with `--spin_apbc`.
2. Observables under the spin APBC: `pair` and `szq` are done (see above). `spin`,
   `holespin`, `holeholespin` would need the same e^{−i(φ↑−φ↓)·R} as `szq`
   (`spin_flip_dressing`); `bonds`, `paircond` need the bond's own phase.
3. A complete flux test (currents → ρ_s against ED), and the refusal paths.
4. A job driver with the lattice in the stamp names.

---

## For Claude sessions

- **Slurm:** submit, resubmit or `scontrol update` a job **only with the user's explicit
  approval**, after stating the resources. Never repeat a Slurm query without a sleep of at
  least 30 s. Scope `squeue`/`sacct` to the user or to a job.
- Keep recursive traversals of `/mnt/home` under `~`, with `timeout 120` and maxdepth ≤ 7.
  `states/` and `results/` are large; `du` on this directory timed out.
- **Optimizations must preserve results:** compare old and new numerically, keep the RNG
  streams, and flag any approximation.
- **Always make the figures:** they are part of the result. Use the paper style: serif CM,
  ticks on all sides, no grid, black-edged diamonds (`Tachys/plotstyle.py`).
- Run scratch checks (free fermions, ED) in the session scratchpad. Anything worth keeping
  belongs in the repo or in this file.
- Don't edit `fNQS_twist_tests/`. Don't commit `states/`, `results/`, `log_output/` or figures.
- Commit or push only when asked.
