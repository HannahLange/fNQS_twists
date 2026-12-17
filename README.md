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

### Trust checks (printed by `stiffness.py report`)
- **R(0) = 0** within 2σ. Time reversal requires it. If it fails, the state at θ = 0 is not stationary.
- **The cubic term of the J fit = 0** within 2σ. If not, J is not linear over the window: the twists are not stationary, or a level crossing is near.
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
| `warmstart.py` | starts a flux run from a trained sweep at one point (`--from_phase_diagram RUN --at 'U=-4.0' --from_step N`). It folds that point's FiLM conditioning into the bias. |
| `observables.py` | correlation measurements (density, spin, pair, pair_onsite, bonds, paircond, mixed, translation). |
| `observables_twist.py` | the twisted energy, `current` and `current_full`. |
| `per_system.py` | per-system energies of a batch, and the measurement state. |
| `stiffness.py` | fits E(θ) and J(θ) of every flux run, prints the checks, draws the stiffness pages. |
| `exact.py`, `benchmark_ed.py`, `benchmark_flux.py` | exact diagonalization and benchmarks (`benchmark_flux.py`: a 1D ring with L = 8). |
| `compare_runs.py`, `summary.py`, `sweep_panel.py` | cross-run tables and panels. |
| `runs.py`, `runs_attractive.py` | submission helpers for whole sweeps. |
| `stiffness_pipeline.sh` | **sourced** by `job_stiffness_L{8,12}.sh`. Stage `sweep` resumes and remeasures the U sweep; stage `flux` runs one flux run per U, stamped in `log_output/stamps/`. Its header explains resume behaviour. |
| `job_*.sh` | Slurm scripts (H100; 1 node for L8, 2 nodes × 4 GPUs for L12). |
| `figures_U.sh` | builds `figures/summary_U.pdf`; its header documents every non-default option. |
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
    --N_mc_per_system 512 --N_mc_measure 8192 --N_steps 1000 \
    --measure_groups energy current current_full
# 3. fits, checks, pages
python stiffness.py --run '*flux_L8*'
bash figures_U.sh                                           # figures/summary_U.pdf
```

Standard settings:
- **sweep:** 5000 steps, then extended to 6000 with U = 0 excluded from the gradient (`--exclude_training`).
- **flux:** 7 twists over |θ| ≤ 0.05π, 1000 steps, 512 chains per twist, 8192 for the measurement, lr 0.005.

Things that bite:
- `--measure_only` with a different `--N_mc_measure` changes the stems. `foundation.json` is then
  not rewritten and the files land beside the old ones.
- A flux run is **not** a resume (`--from_phase_diagram` restarts the step counter). The
  pipeline's stamps prevent retraining. A finished checkpoint without a stamp is measured,
  not retrained.
- The `--pair_cheap` default is on for L > 8. n(k) needs the full pair map
  (`--no-pair_cheap`).
- Chains per device must be a multiple of 4, and `--N_mc` must divide by the number of systems.
- **Hardware:** full fp64 conv throughput is low; an H100 is only about 2× an A6000. The 2-node
  L12 jobs need nodes from one InfiniBand fabric. `ib-h100p` exists only on the `gpu`
  partition's icelake H100 nodes, not on `gpuxl`.

---

## State of the runs (2026-12-17)

| lattice | sweep | flux runs (U) | status |
|---|---|---|---|
| 8×8, Ne = 50 | `fNQS_U_L8_Ne50_…_lr0.005`, 6000 steps | −2, −3, −4, −6, −8, −10, −12 | checks pass. U = −4 cubic at 2.0σ (borderline); U = −12 R(0) at −2.6σ but tiny (3e-5). |
| 12×12, Ne = 114 | `fNQS_U_L12_Ne114_…_lr0.005`, 6000 steps | −2, −3, −4, −6 | **U = −2 and −3 fail**: R(0) at 6.7σ and 7.2σ, cubic at −4.1σ and −3.9σ. Their energies *rose* during flux training at lr 0.005. U = −4 and −6 pass. |

- `job_retrain_L12_flux.sh` retrains L12 U = −2 and −3 from the sweep at step 6000 with lr
  0.002, 1000 steps. Its outputs carry `lr0.002`, so the lr0.005 runs are untouched. Job
  7722613 was cancelled before it started, so this retrain has **not run**.
- `stiffness.py` / `figures_U.sh` currently read the lr0.005 runs. Choosing lr0.002 per U
  once those runs exist is not implemented.
- `summary_U.pdf`, page 9 (the stiffness page):
  - top row: E(θ) for L8 and L12 side by side, with the integrated J_HF + R fit;
  - middle row: J_HF and J_HF + R in separate panels per lattice;
  - bottom row: ρ_s and m*/m, L8 only.

---

## In progress: rectangular lattices with an antiperiodic base twist

**Goal:**
- **Systems:** 8×10 with Ne = 64 and 12×15 with Ne = 144, i.e. 20% doping, t′ = 0, closed shells.
- **Sweeps:** U = −0.1, −1, …, −12.
- **Flux runs:** U = −0.1, −2, −4, −6, with `--flux_max 0.05`, about the base twist **θ_b = (π, −5π)**.

**Why −5π.** The base twist must be antiperiodic for the shell to be closed. The Hamiltonian
must stay translation invariant, so it uses the uniform gauge; **a seam gauge is not
acceptable**. In the uniform gauge the momentum label of the free closed shell is
−Ne/2 mod L (convention: T_d eigenvalue e^{+iK·d}, as in `fNQS_k`'s projector
P = (1/N) Σ_d e^{−iK·d} T_d):

| lattice | label at (π, π) |
|---|---|
| 8×10 | (0, 8) |
| 12×15 | (0, 3) |
| 16×20 | (0, 12) |

Each 2π step of θ shifts the label by Ne. **θ = (π, −5π) gives label (0, 0) on all three**,
with an identical spectrum. This was checked numerically.

**Why the current ansatz cannot represent it.** In the uniform gauge the momenta stay
k = 2πn/L, but the occupied sea is centred at n = θ_b/2π, a half-integer. So the partner of
k is Q − k, with **pair momentum Q = 2θ_b/L**. The total momentum is K = N_↓·Q ≡ 0; that is
what −5π buys. But each pair carries Q, and the `PairingHead` kernel depends only on the
displacement class, so it builds only (k, −k) pairs. This holds for *any* antiperiodic
uniform-gauge run, 8×8 included. The small flux twists about θ = 0 never hit this, because
there the sea stays centred at 0.

**The fix: a fixed mask on the pairing matrix**, with φ = θ_b/L:

    F_Q[s, t] = e^{iQ·r_t} · e^{−iφ·c(t−s)} · F_net[s, t],     c ∈ [0, Lx) × [0, Ly)

- (a) multiply the kernel table class by class by e^{−iφ·c}; this makes it complex. The Pallas
  pairing kernel handles a complex K (`pallas/pairing_kernel.py:62`).
- (b) add i Q·Σ_{↓ electrons} r_j to log ψ; this factor comes out of the determinant.

There are no new parameters. Translating every site by d multiplies the determinant by
e^{iQ·d·N_↓} = 1, so ⟨T_d⟩ = 1 still holds. This was verified for 8×10 and 12×15 at
t′ = −0.2, 0 and +0.2, with g the real free pair function: the masked F has rank N_↓ and
row and column spaces equal to the occupied subspace, to 1e-14. Q comes from θ_b only; the
small δ of a flux run stays with the phase head.

**Changes still to make. Nothing is implemented yet.**
1. Rectangular lattices:
   - `run_fnqs.py`: `--Lx/--Ly`, keeping `--L` for square lattices; names like `L8x10`
     (square lattices keep `L8`); `N = Lx·Ly`; `square(shape=(Lx, Ly))`.
   - `hamiltonian.py`: the builders, `_bonds` and `current_operator` take (Lx, Ly); the current's bond factor is δ_axis/L_axis.
   - `twist.py`: bond flux (θx/Lx, θy/Ly); the same per-axis change in `observables_twist.dcouplings_dtheta`.
   - `observables.py`: gets (Lx, Ly) instead of (L, L).
   - `warmstart.py`: matches on Lx, Ly and θ_b.
   - `stiffness.py`: the Lx² normalisation and name parsing, also in `runs.py` and the plot scripts.
2. `--base_twist TX TY` (units of π), refused unless e^{iQ·N_σ} = 1:
   - the U sweep then also uses `hubbard_square_twisted` at θ_b;
   - flux runs use θ_b + δ;
   - `build_twists` must not force (0, 0) into the batch;
   - the `pair_cheap` default moves from `L > 8` to a size threshold.
3. A `PairingHead` subclass with the mask, used by both builders. Its `pairing_matrix()` applies the full mask. `pair_form` with a base twist is refused.
4. A sweep with a base twist runs MARCH in `mode="complex"`.
5. Observables that move charge over a distance carry the gauge phases and need them divided out: `pair_onsite`, `pair` (C(R) ∝ e^{−iQ·R}), `bonds`, `paircond`, `mixed`. Energy, the currents, density, spin and translation are unaffected.
6. Tests on the local A6000, with figures:
   - the U = 0 operator energy equals the free energy;
   - ⟨T_d⟩ = 1 for the untrained masked ansatz;
   - a short 4×4 base-twist run against ED.
7. A job driver like `stiffness_pipeline.sh`, with the lattice size and θ_b in the stamp names.

Free-fermion checks of the candidate lattices (from 2026-12-16):
- **8×10 is unusable at t′ = ±0.2**: its gap is 0.008.
- **20% doping:** 10×10 (antiperiodic both ways) is best, with gap ≥ 0.28. 10×20 and 14×20 are also good.
- **Allowing ±2%:** 18×18 (Ne = 256) and 13×13.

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
