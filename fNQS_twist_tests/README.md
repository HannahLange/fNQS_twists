# fNQS — a foundation SBP wavefunction for the extended Hubbard model

`NQS/` trains one network per Hamiltonian. `fNQS/` trains **one network across a
whole sweep**: a Monte Carlo batch that mixes several Hamiltonians, with the
network told which one each walker belongs to through a conditioning vector. It
is the `NQS/` code with the single system replaced by a list of them, following
[tachys' `examples/hubbard_foundation_model`](https://github.com/tachys-dev/tachys/blob/main/examples/hubbard_foundation_model/main.py)
but with the SBP ansatz of `NQS/run_nqs.py` in place of that example's RBM.

## The modes

| `--mode`  | varies                    | held at 0        |
|-----------|---------------------------|------------------|
| `V`       | the isotropic `V`         | `V^d`, `t'`, `t_n` |
| `Vd`      | the d-wave `V^d`          | `V`, `t'`, `t_n`   |
| `U`       | the on-site `U`           | `V`, `V^d`, `t'`, `t_n` |
| `UV`      | `U` and the isotropic `V`, as a plane | `V^d`, `t'`, `t_n` |
| `UVd`     | `U` and the d-wave `V^d`, as a plane  | `V`, `t'`, `t_n`   |
| `hopping` | `t'` and `t_n` together   | `V`, `V^d`         |
| `flux`    | a small boundary twist `theta`, at **one** fixed point of the phase diagram | — the Hamiltonian does not move at all |

**`V` and `V^d` get a foundation model each**, rather than sharing one batch. At
the attractive sign they are not the same physics — on the torus `V < 0` phase
separates where `V^d < 0` does not — so one network covering both would have to
carry two unrelated phases and interpolate across the boundary between them.
Sweeping one at a time keeps every batch inside one phase, which is the regime a
shared network actually helps in. The hoppings do share a batch: `t'` and `t_n`
deform the same state continuously.

**`U` shares a batch with either one.** `U/t` is already the first component of
the conditioning vector, and raising `U` does not carry the system across the
boundary that keeps `V` and `V^d` apart, so `UV` and `UVd` stay inside one phase
each exactly as `V` and `Vd` do. `U` on its own is the cheapest sweep here and is
the natural baseline to read the others against.

```bash
python run_fnqs.py --L 8 --Ne 56 --mode V       --values_a -1 -0.75 -0.5 -0.25
python run_fnqs.py --L 8 --Ne 56 --mode Vd      --values_a -1 -0.75 -0.5 -0.25
python run_fnqs.py --L 8 --Ne 56 --mode hopping --values_a -0.2 0.2 --values_b -0.5 0.5
python run_fnqs.py --L 8 --Ne 56 --mode U       --values_a 2 4 6 8 10 12
python run_fnqs.py --L 8 --Ne 56 --mode UV      --values_a 4 6 8 10 \
                                                --values_b 0 -0.25 -0.5 -0.75 -1
```

### The U sweeps do not use the `axes` grid

Every other mode is swept on `--grid axes`: the origin, plus one parameter off it
at a time. That grid asks what switching a coupling *on* does, and it only means
something for a coupling whose zero is the baseline. `U` has no such zero — `U = 0`
is the free model, not a reference the rest of the sweep is read against — so
`build_systems` **refuses** `axes` for any mode that varies `U` rather than
silently putting a free-fermion system in the batch.

Each mode therefore carries its own default grid (`hamiltonian.DEFAULT_GRID`):

| mode | default `--grid` | systems |
|------|------------------|---------|
| `V`, `Vd`, `hopping` | `axes`    | origin + one parameter off it at a time |
| `U`                  | `zip`     | the `--values_a` list exactly as written |
| `UV`, `UVd`          | `product` | every `(U, V)` pair, `V = 0` included as the per-`U` baseline column |

Watch the system count on the planes: `product` makes it the **product** of the
two list lengths, not their sum. `runs.py`'s default `UV` grid is 5 × 5 = 25
systems against 11 for a `V` sweep, so the same `N_mc` budget buys each of them
less than half the chains.

A run that sweeps `U` has no single `U` to name itself by, so **`_U...` is left
out of its `states/` directory**: `states/fNQS_U_L8_Ne56_t1.0_<arch>/`, not
`..._U8.0_t1.0_...`. `--U` on the command line is then only argparse's default and
does not enter the run. (`runs.py`'s `run_dir` mirrors this — change both together.)

`flux` is the odd one out and is documented in
[its own section](#superfluid-stiffness-from-a-small-flux): it varies no coupling,
it makes the wavefunction complex, and it normally starts from a state a `hopping`
sweep has already trained.

### `t_n` is not free: it renormalises U and t

A nonzero density-assisted hopping drags the other two parameters with it. The
order matters — the hopping first, and the interaction from the *renormalised*
hopping (`hamiltonian.effective_parameters`, the one place this convention lives):

```
t_eff = t - 2 t_n                 when t_n < 0, else t
U_eff = U * (t_eff + t_n)
```

So an attractive `t_n` **enhances** the hopping, `t_eff = t + 2|t_n| > t`, while a
repulsive one leaves it alone; either sign raises U by the same factor.
`t_n = 0` is left exactly alone, so the `V` and `Vd` modes are untouched whatever
`t` is. Every system is built from the **bare** `--U` / `--t` and carries the
effective pair: the stem, the plot labels and the conditioning vector all show
what was actually simulated, and the bare values stay in `systems.json`.

At the bare `U = 8, t = 1` this reproduces the two `t_n` runs already in
`NQS/states/`, which is the check that fixes the convention:

| `t_n` | `t_eff` | `U_eff` | `U/t` | stem |
|---|---|---|---|---|
| `-0.5` | 2 | 12 | 6  | `U12.0_t2.0_tp0.0_tn-0.5` |
| `0`    | 1 | 8  | 8  | `U8.0_t1.0_tp0.0_tn0.0` |
| `+0.5` | 1 | 12 | 12 | `U12.0_t1.0_tp0.0_tn0.5` |

so a `hopping` batch spans `U/t` from 6 to 12 around a baseline that stays at 8,
and its per-system stems line up by name with the single-system runs.

`--grid axes` (the default) sweeps one parameter off zero at a time and always
includes the `V = V^d = t' = t_n = 0` baseline once, so every run carries its own
reference point; `--grid product` and `--grid zip` are there for two-parameter
modes. `python runs.py` prints the three sbatch lines, `python runs.py --submit`
submits them.

## What is shared and what is not

```
log psi(x; c) = PairingHead( LayerNorm( Encoder( FiLM_c( Embedding( tokens(x) ))))) , x )
                └── system-independent ──┘           └── conditioned on c ──┘
```

`tachys.lattice.ansatz.rbm_foundation` keeps the Slater orbitals
system-independent and conditions only the backflow. The same split here: the
`PairingHead`'s bare pairing kernel (`W`, `alpha`, the optional d-wave prior) is
shared by every system, and the transformer trunk — the backflow — is what the
couplings modulate, through feature-wise linear modulation

    x_s  <-  x_s * (1 + gamma(c)) + beta(c)

per channel, shared across tokens, with `gamma` and `beta` the two halves of an
MLP of `c` whose last layer is **zero-initialised**. At initialisation the model
is therefore exactly the unconditioned `spin_token_sbp` of `NQS/run_nqs.py`, and
the conditioning grows from zero — the first optimization steps behave like a
single-system run's. `--film_every_layer 1` modulates before every encoder block
instead of only the input, so the depth of the network can respond to `c` too.

Two notes on the network: [`notes/fnqs_architecture.pdf`](notes/fnqs_architecture.pdf)
is the **delta** — only what fNQS changes in `spin_token_sbp`, which is one
inserted module and its consequences. [`ARCHITECTURE.md`](ARCHITECTURE.md) is the
full reference, every piece written out with shapes and parameter counts, for
when the baseline itself is what needs looking up.

`c` is the dimensionless Hamiltonian, `(U, t', t_n, V, V^d)/t` — all five
components in every mode, so the modes share one architecture and one checkpoint
signature. It is standardised against the run's own system table before the MLP
sees it, so the components a mode holds fixed map to zero and drop out, and the
varying ones arrive at order one however large `U/t` is. `--couplings auto` uses
`extract_system_couplings` on the combined Hamiltonian instead, as the tachys
example does; `physical` is the default because it is interpretable and scaled.

## Output: the same files `NQS/` writes

**One network, one directory.** Everything the run produces lives in it:

```
states/fNQS_<mode>_L8_Ne56_U8.0_t1.0_<arch>/
    checkpoints/              the shared model — one checkpoint for the whole
                              model, rewritten every 10 steps (max_to_keep=1),
                              never a step-numbered series
    energy.npy                the total: the batch-wide (step, E/N, Var(E)/N)
                              the optimizer descends, logged every step
    energy_<parameters>.npy    one per trained point, same three columns, e.g.
                                 energy_U8.0_t1.0_tp0.0_tn0.0_Vd-1.0.npy
                                 energy_U8.0_t1.0_tp0.0_tn0.0_Vd-0.5.npy
                                 energy_U8.0_t1.0_tp0.0_tn0.0.npy
    foundation.json           the batch: each system's parameters, file stem,
                              energy file and coupling vector
```

The observables live outside the model directory, grouped by the network that
produced them and then by observable:

```
results/<model directory name>/<obs>/<obs>_<per-system stem>.npy
```

e.g. `results/fNQS_V_L8_Ne56_U8.0_t1.0_Nmc736_sbp16_4_6_lr0.005/density/`.  The
file *names* are still `run_nqs.py`'s, so `plot_nqs.py` parses them unchanged;
only the two directory levels are new.  They matter because a stem names the
**system**, not the sweep: a `V` and a `Vd` sweep share their `V = 0` member, and
in one flat directory whichever ran second silently overwrote the other's
baseline.  One directory per network keeps them apart.

`plot_nqs.py` reads both this layout and the flat `results/<obs>_<stem>.npy` that
`run_nqs.py`'s single-system runs still write -- see `obs_path` and `obs_files`
there -- so `NQS/results/` is untouched and needs no migration.

Resume with `--load_checkpoint states/fNQS_<...>/checkpoints`; both the total and
the per-system curves are appended to, not restarted.

Observables are measured one system at a time, on that system's block of the
batch, by `observables.py` here -- `NQS/observables.py` plus this directory's own
groups (`bondkin`, `paircond`, `translation`, `mixed`, `energy_meas`) and the
`run=` argument that places a file under its network.  The plotting still needs
no conversion step:

```bash
python plot_fnqs.py            # = ../NQS/plot_nqs.py, pointed here
python plot_fnqs.py --list     # the systems found
python plot_fnqs.py --maps     # = ../NQS/plot_maps.py
```

`plot_fnqs.py` passes every flag through untouched and changes exactly one thing:
`plot_nqs.py` looks for a run's training curve in `states/<stem>/energy.npy`, one
directory per run, so the wrapper patches `Run.energy` to resolve a stem to its
`energy_<parameters>.npy` through `foundation.json` instead. Without that the
figures would still build, but with every training panel empty.

## Benchmark against exact diagonalization

```bash
python exact.py              # check the Hamiltonian convention against the repo's own ED
python benchmark_ed.py       # train all three modes at 2x2, Ne=2, and compare with ED
python plot_benchmark.py     # the summary figure of whatever benchmark_ed.py last wrote
```

Both land in `results/benchmark/`: `benchmark_ed.json` and `benchmark_ed.png`.
The figure puts the energies in one panel and the two correctness measures --
the relative error and the per-system `Var(E_loc)` -- in the other two, each
against the double-precision epsilon, because at this size the energies alone
lie on top of each other and show nothing.

`exact.py` diagonalizes **the very operator the network is trained on** —
`hamiltonian.hubbard_square_pbc`, through `tachys.lattice.exact_diag` — so a
discrepancy is variational error and not a difference of convention. That the
convention really is the project's own is checked against a result the repo
already stores, computed by `ED/exact_diagonalization.py` from a completely
separate Hamiltonian build:

```
ED/results/L2x2_pbc-pbc_N1-1_t1.0_U8.0_Vd-1.0.json   E = -7.148468499274307
```

which `exact.py` reproduces exactly. `benchmark_ed.py` refuses to run if that
check fails.

Two things the comparison has to be honest about:

* The SBP ansatz has `N_up = N_dn`, so it is compared against the **`S^z = 0`**
  ground state. `ground_state` returns the unrestricted minimum too and the
  benchmark flags any system whose global ground state sits in another sector.
* The convergence diagnostic is `Var(E_loc)` **per system**, measured at fixed
  parameters after training. The batch-wide `var/N` that `train` prints never
  goes to zero however converged the run is, because it also carries the spread
  of energies *between* the systems — that is physics, not error.

A 2×2 torus is geometrically degenerate: `+x` and `−x` are the same neighbour, so
every bond is traversed twice and the two diagonals coincide. Network and ED see
the identical Hamiltonian, so the comparison is exact — but the *physics* at 2×2,
especially of `t'` and `t_n`, says nothing about a larger lattice. This is a
correctness check, not a physics result.

## Things to know before running one

* **The batch is `n_systems` times as wide.** `--N_mc_per_system 1024` over 5
  systems is 5120 chains. Give the job that factor more GPUs than `NQS/job.sh`
  asks for, or lower `--N_mc_per_system`. It must be a multiple of the task
  count, because each system's block is sharded across all devices when its
  observables are measured.
* **The observables are measured on `--N_mc_measure` chains per parameter
  point**, the whole batch by default — *not* the `N_mc / n_systems` block that
  point was trained on. The error of every observable is `sqrt(var / chains)`,
  so measuring on a block would make the bars `sqrt(n_systems)` worse than the
  run paid for: 3.3x for the interaction sweeps, 11x for the `hopping` grid.
  The chains start from the batch's configurations, most of which were
  equilibrated against a *different* system, so they are burnt in (`--n_burn`)
  against this one first. The cost is that the measurement phase is now
  `n_systems` times wider than it used to be; lower `--N_mc_measure` if that
  dominates the job. An observable file stem always carries the number of
  chains it was *measured* on, because that is what `plot_nqs.py` turns the
  stored variances into error bars with; the model directory keeps the
  per-system training count.
* **`--N_mc` sets the total instead**, split evenly over the systems. The number
  of systems is a property of the mode — the interaction sweeps build 11, the
  `U` scan 10, the `UV`/`UVd` planes 25, the `hopping` sweep 121, the full
  t' x t_n plane — so a fixed `--N_mc_per_system`
  makes a wider sweep cost proportionally more, while a fixed `--N_mc` fixes the
  cost and lets the chains per system fall where they may. The total must divide by the number of systems
  and the quotient by the task count; `run_fnqs.py` rejects one that does not,
  because a `--N_mc` typed by hand is a request. The `N_mc` in `runs.py` is a
  *budget*, so there it is rounded per mode to the closest runnable total
  instead — never more than half a step away (22 chains for the interaction
  sweeps at 4 tasks, 242 for `hopping`), and the rounding is printed when it
  happens. The two flags are mutually exclusive, and the file stems always carry
  the *per-system* `Nmc`, as the single-system runs do.
* **Zero couplings still cost.** `combine_systems` needs every system's operator
  to have identical tree structure, so `hamiltonian.py` emits every term whatever
  its amplitude — unlike `NQS/run_nqs.py`, which drops a term whose amplitude is
  zero. The diagonal terms (`U`, `V`, `V^d`) are cheap — which is why the `U`
  sweeps are the cheapest per system here, varying nothing off-diagonal at all;
  the *off-diagonal* ones
  are not, so a `hopping` batch pays for the `t'` and `t_n` hops in every system,
  including the ones where they vanish.
* **Per-system energies are printed every step** as `E0 … En` (and the variances
  as `V0 … Vn`), which is the diagnostic that says whether one system is dragging
  the shared network. The gradient is already centred per system — tachys'
  optimizers do that for a `FoundationState` — but the *sampling* is not
  reweighted, so a system whose energy scale is much larger still dominates the
  loss. That is the main reason to keep a sweep inside one phase.
* **Resuming** works as in `NQS/run_nqs.py`: `--load_checkpoint
  states/fNQS_<...>/checkpoints`. The per-system energy curves are appended to,
  not restarted. The system list must match the one the checkpoint was trained
  with — the conditioning vector's standardisation is derived from it.

## Files

| file | what it is |
|---|---|
| `notes/fnqs_architecture.tex`, `.pdf` | what fNQS changes in the baseline ansatz, and nothing else |
| `ARCHITECTURE.md` | the network, piece by piece: shapes, kernels, parameter counts |
| `run_fnqs.py` | the driver: builds the batch, trains, measures each system |
| `hamiltonian.py` | the fixed-template extended Hubbard operator, and the modes' system grids |
| `foundation_sbp.py` | the SBP ansatz conditioned on a system's couplings (FiLM) |
| `per_system.py` | the per-system energy estimator, and slicing a batch back into systems |
| `observables.py` | near-copy of `NQS/observables.py` (the multi-host fixes of 2026-12 are here and not there) |
| `twist.py` | the `Twist`: its Peierls flux, its conditioning vector and its file tag, and the twist grids. `fNQS_k/twists.py` re-exports it |
| `warmstart.py` | start a run from a trained foundation state at one point of the phase diagram |
| `observables_twist.py` | the two observables that need the twist: the twisted energy, and `dE/dtheta` |
| `stiffness.py` | fits `E(theta)` and `J(theta)` of every `flux` run and compares them |
| `job_stiffness.sh` | submission for one stiffness point |
| `plot_fnqs.py` | wrapper pointing `NQS/plot_nqs.py` and `NQS/plot_maps.py` here |
| `plot_pair_binding.py` | do the two dopant holes **bind**? see below |
| `plot_bondkin.py` | the bond kinetic energy and the measured `t_eff` over a sweep; see below |
| `plot_gap.py` | `p(k)` by the mixed estimator and the BCS gap `Delta_d` fitted to it; see below |
| `sweep_panel.py` | one scalar per parameter point, drawn over the sweep: a line for a one-parameter run, a heatmap for two. Shared by the three pages that end in that picture |
| `plot_V_phi.py` | `Phi(|V|)` across every doping, `V` beside `V^d`; see below |
| `runs.py`, `job.sh` | submission |

## The pair correlations are measured `cheap` by default

`pair` is the most expensive group a plain run measures — about 170 s of a ~5 min
system at 7744 chains — and all of that is the loop over displacements, each of
which evaluates `N x 16` off-diagonal local estimators. `--pair_cheap`, **on by
default**, keeps only the displacements on the two axes and the main diagonal:
`(d,0)`, `(0,d)` and `(d,d)`, which under PBC is both directions of each line.
That is 22 of 64 at `L = 8` and 34 of 144 at `L = 12` — a factor 2.9 and 4.2.

Everything else is left **NaN**, not zero. A zero would pass silently into the
shell averages and drag the order parameter down; a NaN is skipped by
`plot_nqs.shell_profile`, which now averages with `nanmean` and drops a shell with
no measured member at all. A fully measured map is averaged exactly as before.

What survives is the radial profile and `Phi`, over fewer shells. Checked against
**287 real measured points** by masking their full maps down to the cheap set:

| | |
|---|---|
| far-shell `<C_p>` agreeing within 2 sigma | 269 of 287 |
| median error ratio, cheap / full | 1.38 |

The error grows ~40% because `Phi` averages 3 far shells instead of 6 at `L = 8`
(`(4,0)`, `(3,3)`, `(4,4)` survive). The two estimates share those shells, so the
comparison is not an independent z-test and a handful of points do differ by more;
treat a cheap `Phi` as comparable between cheap runs, and remeasure with
`--no-pair_cheap` before a number goes in a paper. The anti-diagonal is not
measured — it falls in the same distance shells as the main diagonal, so those
shells survive with fewer members.

`foundation.json` records `pair_cheap`, so a file's provenance says which map it
is. `NQS/observables.py` is untouched; this is the `fNQS` copy only.

## Superfluid stiffness from a small flux

`--mode flux` holds the Hamiltonian at one point — `--U --t --tprime --tn --V --Vd`
name it and every member of the batch *is* it — and sweeps the **boundary twist**
instead, in the uniform Peierls gauge (`hamiltonian.hubbard_square_twisted`:
phase `theta/L` on every bond, so `[H, T_d] = 0` and the ansatz stays the exact
`K = 0` eigenstate it is built to be). A twist is a phase gradient imposed on the
condensate, so what it costs is the stiffness:

```
E(theta) = E(0) + 1/2 (d2E/dtheta2) theta^2 + O(theta^4)
rho_s    = L^2 (d2E/dtheta2) / N        n/m* = rho_s,  so  m*/m = n / rho_s
```

The wavefunction is **complex** here, which is the one architectural difference:
a twisted Hamiltonian has a current in its ground state and a real state cannot
carry one. `foundation_sbp.twisted_foundation_sbp` adds a per-token phase head
summed over tokens — translation invariant, so the `K = 0` property survives —
and the optimizer runs in `mode="complex"`. The head is zero-initialised, so the
model still *starts* as the real one.

Two pieces make the measurement affordable.

First, **the run need not start from noise**: `--from_phase_diagram <run> --at
'tprime=0.0,tn=0.5'` copies the state a `hopping` sweep already trained at that
point. Every leaf but the FiLM input kernel is copied outright; that kernel is set
to zero and its bias to the trained pre-activation at the chosen couplings, so at
step 0 *every twist is exactly the trained state* and the steps go into the flux
response alone (`warmstart.py`). A consequence worth keeping in mind: an
under-trained run is biased towards **zero** stiffness, never away from it.

Second, **the curvature is read off the current, not off the energies**.
`observables_twist.calculate_current` measures `dE/dtheta = <dH/dtheta>` directly
by Hellmann–Feynman, so the second derivative is a *first* derivative of measured
data. Differencing energies divides their error by `theta^2`; the current route
divides by `theta`. At the window that keeps the quartic term small that is about
three orders of magnitude in the error bar:

| `flux_max/pi` | sigma(d2E/dtheta2), energy route | from the current slope |
|---|---|---|
| 0.05 | ~8 | ~0.03 |
| 0.25 | ~0.3 | ~0.006 |

(at 8096 chains and `Var(E_loc)/N = 0.02`; the signal is of order 0.3.) So the
energy curvature is kept only as a cross-check, and `stiffness.py` prints both and
flags them when they disagree by more than two sigma.

```bash
sbatch -J stiff_tp+0.2 job_stiffness.sh 8 1  0.2   0.0
sbatch -J stiff_tp-0.2 job_stiffness.sh 8 1 -0.2   0.0
sbatch -J stiff_tn-0.5 job_stiffness.sh 8 1  0.0  -0.5
python stiffness.py                     # fits every flux run and compares them
```

**`U` and `t` are the sweep's *bare* values — 8 and 1 — at every point, including
the `t_n` ones.** `run_fnqs.py` applies the `t_n` renormalisation itself
(`hamiltonian.effective_parameters`), so passing a point's *effective* `(U, t)`
renormalises it a second time: `12 1 0.0 0.5` builds `U = 18`, not the `U = 12`
that point was trained at.

`warmstart.check_matches` compares the **effective** parameters — what both sides
actually simulate — along with `L` and `Ne`, reports every mismatch at once, and
runs before a single array is allocated, so a wrong command line costs three
seconds rather than a queued job's wall clock.

Those effective values are what the points run at: `t_n = -0.5` is `U = 12, t = 2`
and `t_n = +0.5` is `U = 12, t = 1`, against `U = 8, t = 1` for the two `t'`
points. So they sit at `U/t = 8, 6, 12, 8`, and their stiffnesses are comparable
only in units of each system's own `t` — which is what `stiffness.py` quotes.

Two groups are deliberately **not** measured under `--mode flux`: `bonds` and
`paircond`. Both measure `<c^dag_i c_j + h.c.>` without the Peierls phase, which at
a twist is neither the bond energy nor the current but a mixture of the two, and
measuring them would write files that look like the untwisted ones and mean
something else. `translation` *is* measured, and `<T_d> = 1` is the check that the
gauge has not leaked into the ansatz.

## Two more pages: the bond kinetics and the pair gap

Both are pages of `summary_pdf.py` (`--pages bonds gap`) and both draw only where
the run measured the group they need, so a run without it is skipped with the
reason printed rather than drawing an empty figure.

**`bonds`, `plot_bondkin.py`.** `observables.calculate_bondkinetic` measures the
two pieces of the kinetic energy of the `t`-`t_n` model,

```
K_t  = < sum_s (c^dag_is c_js + h.c.) >
K_tn = < sum_s (n_{i,-s} + n_{j,-s}) (c^dag_is c_js + h.c.) >
```

and the bond term of `H` is `-(t K_t + t_n K_tn)`. The page draws, one panel each
over the run's own sweep, `E_kin/N = -sum_dir (t K_t + t_n K_tn)`, the two
amplitudes themselves, and `t_eff = t + t_n K_tn/K_t` — the hopping the state
*feels*, the mean-field `<n>` of the `t_n` model replaced by what was measured. The
`x` and `y` bonds are averaged (their difference is printed, not drawn). `rho`, off
by default, is the same ratio read in the **bare frame**: for `t_n < 0` the
simulated hopping is `t_rule = t - 2 t_n`, so part of the density assistance already
sits in the bare hopping and `rho -> 2 - rho` undoes that — see
[`tn renormalises U and t`](#t_n-is-not-free-it-renormalises-u-and-t) and
`observables.effective_hopping`. `E_kin` and `t_eff` are frame independent.

```bash
python plot_bondkin.py --run '*hopping*Ne50*'
python plot_bondkin.py --quantities kin teff rho
```

**`gap`, `plot_gap.py`.** `observables.calculate_mixed` measures `p(k)`, the
momentum-space pair amplitude of Roth, Chen, Sengupta and Georges, *Superconductivity
in the two-dimensional Hubbard model revealed by neural quantum states*
(arXiv:2511.07566), Eqs. 13-14; the fit that routine leaves "to the plotting layer"
is this page, done as their **Appendix B.2** does it.

Decoupling their separable d-wave interaction gives a self-consistent field
proportional to the form factor (their Eq. B5), so the gap is a *single number* times
`g_k`, and the mean-field solution (Eq. B6) is what is fitted:

```
Delta_k = Delta g_k,   g_k = (cos ky - cos kx)/2
p_BCS(k) = Delta_k / ( 2 [ (eps_k - mu)^2 + Delta_k^2 ]^(1/2) )
```

`mu` is **not** a free parameter. The paper adds `lambda (n - n_BCS(mu, Delta))^2` with
`lambda` extremely large, i.e. the number equation B8 as a constraint; here that is
done as the constraint itself — for each `Delta`, `mu` is solved from B8 at
`n = N_e/2N`, so the fit is one-dimensional in `Delta`. That is what stops `mu`
drifting to a Fermi surface the system does not have (and it is what makes the
residuals honest: freeing `mu` lowers them and means less).

One deliberate difference from the paper: their fit is **SNR weighted** by
`sigma_p(k)`, since `p(k)` is noisier outside the Fermi surface. `calculate_mixed`
stores no per-sample variance for `p(k)` — the variance slot of `mixed_*.npy` is NaN
throughout — so the fit here is unweighted. Measure `sigma_p(k)` and it is a one-line
change (`bcs_fit(..., weights=...)`).

Above the sheets: `|Delta|`, the condensate amplitude
`sqrt(Cbar_p) = (1/N) sum_k g_k p(k)` (the cross-check against `Phi` on the pairing
page), and the **fit residual**, RMS residual over RMS `p(k)`. Below, one sheet of
Brillouin-zone maps per `--maps` entry, `k = 0` at each cell's centre: `delta` the
extracted gap `Delta_k = Delta g_k`, `p` the measured amplitude, `bcs` the fitted one
(their Fig. 6c-d side by side) and `resid` their difference.

Read `Delta` with the residual beside it. A state with no pairing still has a `p(k)`
and the fit still returns a number; above a residual of ~0.5 the BCS form is not
describing the data and `Delta` is a parametrisation. The paper fits at `U = 2` and
says the fit "unsurprisingly degrades in quality" already at `U = 4` and `6` — these
runs are at `U = 8` and above, and the residuals say so. `eps_k` is the **bare**
`(t, t')` band, so `mu` is effective in that band, not the interacting one. A point
whose `Cbar_p` came out non-positive has no `p(k)` to fit — a result, not missing
data — and is left empty, as `Phi` is.

```bash
python plot_gap.py --run '*hopping*Ne50*'
python plot_gap.py --maps delta p bcs resid   # all four sheets
python plot_gap.py --no-maps                  # the fitted scales alone
```

`translation`, measured beside these two, is **not** a page: it is the check that
every `<T_d> = 1`, i.e. that the SBP ansatz really is the `K = 0` eigenstate it is
by construction, and a deviation means the sampling or the gauge is broken rather
than anything about the state. It is printed by the measurement, not plotted.

## Across the sweeps: `summary_V.pdf`

The per-run PDFs each answer "what does this sweep do". `plot_V_phi.py` answers
the two questions no single run can: whether `Phi` responds to the attraction the
same way at every doping, and whether the bond attraction `V` and the doublon
attraction `V^d` do the same thing. One row per channel -- `d`, the extended-`s`
control, and the two `p` components in one row -- one column per coupling, one
curve per doping, drawn against `|V|` so the axis runs outwards from the plain
Hubbard point.

A second page carries the same dopings and couplings as **maps**: the hole-doublon
asymmetry `<n^h n^h>_c - <n^d n^d>_c` at every point, a row per doping and
coupling, a column per `|V|`, on one colour scale so a paler map is a smaller
asymmetry anywhere on the page. `Phi` is one number per state and says whether it
pairs; this says what its density correlations look like while it does. The maps
are drawn raw, as the per-run pages draw them -- what the interaction does to the
*shape* of the correlations is the question, and a rotation average is what would
hide it. There is deliberately no `(pi, pi)` panel over the sheet: the staggered
sum of a difference of two projected densities is not a structure factor of
anything, which is why `plot_hd_plane.py` keeps that panel off for `hd` too.

```bash
python plot_V_phi.py                 # -> figures/summary_V.pdf, two pages
python plot_V_phi.py --share row     # a y scale per channel, to zoom the controls
python plot_V_phi.py --at nn         # the same panels read at r = 1
python plot_V_phi.py --map_scale row # a colour scale per sweep, not one page-wide
python plot_V_phi.py --no-maps       # the Phi page alone
```

`Phi` is read through `plot_pairing_map.phi`, so a point here is the point that
run's own page shows. Two things on the figure are worth knowing: a cross on the
floor line is a *measured* point whose `<C_p>` came out non-positive -- no order,
as against no run -- and the hollow marker at `|V| = 0` is the same file in both
columns, because a baseline system's stem carries no coupling and the two sweeps
of one doping write it to one name (`compare_runs.py` flags this).

A doping shows up here as soon as its pair files exist; the `L=12`, `N_e=112`
sweeps have none yet and are skipped with the reason printed.

## Pair binding: a page that needs three fillings

`plot_pairing_map.py` measures long-range pair *order*. Whether two dopant holes
bind is a different question, about one pair and the spectrum:

```
E_b = E(N-2) + E(N) - 2 E(N-1) < 0,   N = L*L
```

and the point of `plot_pair_binding.py` is which snapshot observable follows that
sign. Following L. Qiu's two-leg ladder study (*Does a positive hole–hole g2 mean
binding, or vice versa?*, 18.11.2026), where the rung hopping `t_perp` moves
`E_b` through zero twice, the raw hole–hole `g2` does **not** follow it — it is
set by the doublon–holon fluctuations and by the size of the box — while the pair
size and the bunching ratio do.

Every quantity on the page is a difference between particle-number sectors at the
same Hamiltonian, so it needs three foundation runs over one sweep:

| sector | run | what it is for |
|---|---|---|
| `N   = 64` | `--reference` | the half-filled background, subtracted from everything. **Without it the page draws nothing.** |
| `N-1 = 63` | `--one_hole`  | `E_b` and the bunching ratio `R(l)`; optional |
| `N-2 = 62` | `--run`       | the two-hole state the page is about |

Only the `density` observable group is used (`nn`: `<n_i n_j>` and `<n_i>`), from
which `<q_i q_j>` with `q = 1 - n` follows directly — the *net* hole, so a virtual
doublon–holon pair drops out of it.

```bash
sbatch job_fnqs_binding.sh 64         # half filling, first: nothing works without it
sbatch job_fnqs_binding.sh 63         # one hole, for E_b and R(l)
python plot_pair_binding.py --run '*Ne62*'
python summary_pdf.py --run '*Ne62*' --pages curves pairing nn binding
```

It is not a default page of `summary_pdf.py`: it says nothing for a run at any
other filling, and a run whose reference sectors are missing is skipped with the
reason printed.
