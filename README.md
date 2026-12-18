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
  not corrected: `spin`, `holespin`, `holeholespin`, `pair`, `bonds`, `paircond`, `mixed`;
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
2. Observables under the spin APBC: divide out e^{±iφ·R} if the skipped groups are needed.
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
