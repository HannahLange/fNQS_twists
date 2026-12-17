# The fNQS architecture

What the network actually is, from the occupation numbers in to `log psi` out.
`README.md` says what a foundation run *does*; this says what the thing being
trained is made of. The code is `foundation_sbp.py` here plus
`tachys_architectures` (`~/Emery_Project/tachys_architectures`); nothing in this
file is new physics, it is the pieces written down in one place.

```
log psi(x; c) = PairingHead( LayerNorm( Encoder( FiLM_c( Embedding( tokens(x) )))), x )
                └──────── the trunk: backflow, conditioned on c ────────┘  └ shared ┘
```

The single-system version (`NQS/run_nqs.py`) is the same line without `FiLM_c`:
`tachys_architectures.spin_token_sbp`. Everything below is that ansatz, plus the
one place `c` enters.

---

## 0. The three objects

| symbol | shape | what it is |
|---|---|---|
| `x` = `state.occupations` | `(M, 2 Ns)` | 0/1 per spin-orbital, up block then down block; `Ns = L*L` |
| `c` = `state.system_couplings` | `(M, 5)` | the dimensionless Hamiltonian of *that walker's* system |
| `log psi` | `(M,)` complex | `log|psi| + i arg psi`; the phase is the determinant's sign |

`M` is the whole batch, `n_systems * N_mc_per_system`, in contiguous per-system
blocks (see `per_system.py`). Only `c` differs between the blocks — the
*parameters are one set, shared by every system in the batch*. That is the whole
idea of the foundation run.

At the defaults (`--nhead 16 --f 4 --num_layers 6`, so `d_model = 64`, L = 8,
Ne = 56) the network has **288,129 parameters**; `--film_every_layer 1` makes it
340,353. The size does not depend on `n_systems`, and it barely depends on `L`
— only the three translation-invariant kernels carry an `Ncells` axis.

---

## 1. Two geometries, and why

`cell_geometry` turns a tachys lattice into displacement tables. The run builds
**two** of them:

* `sites` — the physical `L x L` torus: `nb = 1` band, `Ncells = L*L`. The
  **pairing head** uses this one.
* `spin_sites` = `cell_geometry(spin_lattice(lattice))` — the same torus with two
  coincident basis sites per cell, one per spin: `nb = 2`, `Ncells = L*L`, so
  `2 Ns` sites. The **trunk** uses this one.

So the trunk is literally a two-band model in which the "bands" are up and down,
sitting on top of each other. Up and down are distinguishable to the network
(their own embedding rows, their own kernel blocks) but related by the lattice
geometry, since their distance tables coincide.

Everything that mixes sites is indexed by the **cell displacement** `r = c_t - c_s`
on the torus, never by the absolute pair `(s, t)`. That is where translation
invariance comes from, and it is why the parameter count is flat in `M` and
linear (not quadratic) in `Ns`. The `translation` observable
(`calculate_translation`, in the run's default set) measures `<T_d>` and is the
check that the built-in invariance really survives to the sampled state.

## 2. Tokens and the embedding

`spin_tokens` reorders `(M, 2 Ns)` from `[spin, site]` to `[site, spin]`:

```
token index = site * 2 + spin,     value = n in {0, 1}
```

one token per *spin-orbital*, `2 Ns = 128` tokens at L = 8. (The alternative in
tachys, `orbital_tokens`, puts one token per site with four local states
`n_up + 2 n_dn`; `spin_token_sbp` — and therefore this code — does not use it,
because the pairing head wants to read the up and down channels separately.)

`OrbitalEmbedding` is a lookup table with one row per `(band, local state)`, here
`2 bands x 2 states = 4` rows of `d_model`:

```
(M, 2 Ns) int  ->  (M, 2 Ns, 64) float      params: 4 x 64 = 256
```

There is no position embedding. Position never enters as a feature — it enters
only through the displacement-indexed kernels below.

## 3. FiLM: the only place the couplings enter

```
x_s  <-  x_s * (1 + gamma(c)) + beta(c)
[gamma, beta] = Dense_{2 d_model}( GELU( Dense_{film_hidden}( (c - mean) / scale ) ) )
```

per channel, **shared across tokens** — the modulation says *which Hamiltonian*,
not *which site*, so making it token-dependent would only break the translation
invariance of section 1 for nothing.

Three things to know:

* **The last Dense is zero-initialised** (kernel *and* bias), so `gamma = beta = 0`
  at step 0 and the model is *exactly* the unconditioned `spin_token_sbp`. Checked
  numerically: at init, `log psi` is bit-identical across every row of the
  coupling table. The conditioning grows from zero, so the first optimization
  steps behave like a single-system run's.
* **`c` is standardised** against the run's own system table (`standardiser`):
  mean 0, spread 1 per component. A component the mode holds fixed has zero
  spread, is given scale 1, and so maps to the constant 0 — it drops out, and the
  FiLM bias absorbs it. This is why all five components can always be passed
  (`System.couplings` is `(U, t', t_n, V, V^d)/t`, always length 5) without a
  `U/t = 8` swamping a `V/t = -0.25`: one architecture, one checkpoint signature,
  whatever the mode.
* **The mean/scale are baked into the model at construction.** They come from
  `coupling_table`, i.e. from the list of systems. Resuming a checkpoint with a
  different system list silently changes the meaning of every conditioning
  vector — which is why `README.md` says the list must match.

Cost: `5 -> 64 -> 128` is 8,704 parameters, 3% of the network. With
`--film_every_layer 1` there is one such MLP before each encoder block as well
(7 in total), so the *depth* of the network can respond to `c` and not only its
input; all of them are zero-initialised.

## 4. The encoder: "attention" that is a convolution

Six `EncoderBlock`s, pre-LayerNorm residual, textbook shape:

```
x <- x + attn(LayerNorm(x))
x <- x + FFN(LayerNorm(x)),        FFN = Dense(4 d_model) -> GELU -> Dense(d_model)
```

The attention is **not** softmax `Q K^T` attention. `FullRangeAttention` is a
learned, translation-invariant kernel over cell displacements:

```
out = W ( K * V x ),
K[h, b_i, b_j, r] = alpha[b_i, b_j, h, r] * softmax_{b_j, r}( -lambda[h, b_i, b_j] * dist(b_i, 0; b_j, r) )
```

i.e. the mixing weight of two tokens depends only on their displacement `r` and
their bands (= spins), never on their *contents*. `alpha` is the free kernel;
the softmax factor is a learned distance decay, `lambda` one rate per
(head, band pair), initialised at 1 — so the kernel starts out local and can
spread. Per head, per band pair, there is one weight for every one of the 64
displacements, which is what "full range" means: no locality cut-off, in contrast
to `WindowAttention` (`--attention window`, a `kernel_size x kernel_size` window,
not used by these runs).

Because the weight depends only on `r`, the mix is a **circular correlation on
the torus**, and `mixing='fft'` evaluates it with 2-D FFTs: `O(Ns log Ns)` per
head instead of the `O(Ns^2)` of the equivalent `mixing='dense'` matrix product.
Real-kernel trick, in `attention/mixing.py`: channel pairs are packed as the real
and imaginary parts of one complex plane, so one FFT does two channels.

Per block: `v` and `W` are `d_model x d_model` dense maps (4,160 each with bias),
`alpha` is `(2, 2, 16, 64) = 4,096`, `lambda` is 64, the FFN is 33,088, the two
LayerNorms 256 — **45,824 parameters a block**, 274,944 for the six. The trunk is
95% of the network.

A final `LayerNorm` closes the trunk. Output: `y`, `(M, 2 Ns, d_model)`.

## 5. The pairing head: where it becomes a fermionic wavefunction

This is the "SBP" — a **Slater-Backflow-Pairing** state, a singlet geminal whose
pair orbital is dressed by the trunk. Requires `N_up = N_dn` (hence `Ne` even and
`S^z = 0`; see the benchmark caveat in `README.md`).

Given a configuration, take the occupied up sites `R_up` and down sites `R_dn`
(`Ne/2 = 28` each), read off their token features

```
u_i = y[2 * R_up[i]]        (up token of that site)
v_j = y[2 * R_dn[j] + 1]    (down token of that site)
```

and build the `(Ne/2, Ne/2)` pair matrix

```
A[i, j] = sum_k u_i[k] v_j[k] * W[k, r_ij] * decay(r_ij)   ( + Delta_d * sym(pair_form)[i, j] )
log psi = log det A
```

with `r_ij` the displacement between the two sites and
`decay = softmax_r(-alpha * dist)`, `alpha` initialised at 2. Note the split:

* `W` (`(d_model, 1, 1, Ncells) = 4,096` parameters) and `alpha` (1) are the
  **bare pair orbital** — a translation-invariant geminal `F(r)`, exactly the
  object a BCS/RVB variational state would have, and the *only* parameters that
  see the couplings not at all.
* `u_i`, `v_j` are the **backflow**: the configuration-dependent dressing that the
  trunk produces, and the part FiLM modulates.

That split is deliberate and is copied from `tachys.lattice.ansatz.rbm_foundation`,
where the Slater orbitals stay system-independent and only the backflow is
conditioned. The physics argument: the pair orbital is what the state *is*; the
backflow is how the correlations of a particular `(U, V, t')` reshape it. A
conditioned geminal would let the network satisfy a new system by rewriting its
own reference state, and the shared part — the thing the foundation run is
supposed to transfer — would be empty.

Two details that matter in practice:

* **`--add_pairing_bias 1`** adds `Delta_d * sym(dwave_form_factor)`, a fixed
  `d_{x2-y2}` prior on the nearest-neighbour bonds (`-1` along `±x`, `+1` along
  `±y`), with one trainable amplitude `Delta_d` (init 0.5). It is a bias on `A`,
  added *outside* the `u v W` product, so it survives even where the features
  vanish. Off by default; it shows up in the file stem as `sbp+pb`.
* **`log det` is complex** (`output/log_det.py`): `slogdet` gives `(sign, log|det|)`
  and the head returns `log|det| + i arg(sign)`, so the fermionic sign lives in
  the imaginary part and a singular `A` gives `-inf` rather than a NaN. The
  parameters are real (`--complex` / `W_imag` is available in tachys but these
  runs do not use it), so the only phases are `0` and `pi`.
* `pairing_matrix` exposes the full `(M, Ns, Ns)` `F` for every pair of sites, not
  just the occupied block — that is what `plot_pairing_map.py` reads.

## 6. Precision

Deliberately mixed, following `Emery_Project/phase_diagram/main.py`:

| | dtype |
|---|---|
| parameters (`param_dtype`) | float64 |
| geometric constants, pairing prior (`dtype`) | float32 |
| `WaveFunction.dtype` — sampling and the local estimators | float32 |
| optimizer Jacobians and NTK | float64 |

So the forward pass that the Monte Carlo hammers runs in float32, while the
parameters and the linear algebra of the update stay in double. Checkpoints are
therefore interchangeable with the earlier float64 single-system runs.

## 7. What trains it

* **Sampler**: `BondExchange(max_dist=1, Nbands=2)` — nearest-neighbour exchange
  moves, one sweep = `Ns` proposals, `--nsweeps 1` per optimization step. Particle
  number and `S^z` are conserved by construction, which is consistent with the
  head's `N_up = N_dn`.
* **Optimizer**: `MARCH(diag_shift=1e-4, mode='real')` — SPRING with an adaptive
  second-moment preconditioner, i.e. stochastic reconfiguration done through the
  NTK rather than the `n_params x n_params` metric. `mode='real'` because the
  parameters are real; the wavefunction's `pi` phases are not differentiated.
* **Per-system centring is free.** tachys' optimizers centre `E_loc` per system
  for a `FoundationState` (`_center_eloc`), so the gradient is not polluted by the
  spread of energies *between* systems. The **sampling** is not reweighted,
  though, so a system with a much larger energy scale still dominates the loss —
  the reason a sweep is kept inside one phase.
* **The batch-wide `Var(E)/N` never goes to zero**, however converged the run is,
  because it also carries that between-system spread. The convergence diagnostic
  is the per-system `V{i}` (`PerSystemEnergy`), which is what the
  `energy_<parameters>.npy` curves hold.

## 8. Where each piece lives

| piece | file |
|---|---|
| `FiLM`, `ConditionedTrunk`, `FoundationSBP`, `standardiser` | `foundation_sbp.py` (here) |
| tokens, embedding | `tachys_architectures/embedding/` |
| encoder block, FFN | `tachys_architectures/encoder/`, `ffn/` |
| kernel attention, FFT mixing | `tachys_architectures/attention/` |
| `PairingHead`, `log_det`, `dwave_form_factor` | `tachys_architectures/output/` |
| displacement tables, `spin_lattice` | `tachys_architectures/geometry.py` |
| the unconditioned original | `tachys_architectures/models/sbp.py::spin_token_sbp` |
| batch layout, per-system slicing | `per_system.py` (here) |

## 9. Reproducing the numbers in this file

```python
# in fNQS/, with the tachys venv
import numpy as np, jax, jax.numpy as jnp
from tachys.lattice.lattice_database import square
from hamiltonian import build_systems
from foundation_sbp import foundation_spin_token_sbp
from tachys.lattice.fermions.fermion_state import init_config_spinful
from tachys.lattice.foundation.foundation_state import FermionFoundationState

L, Ne = 8, 56
table = np.stack([s.couplings for s in build_systems("Vd", ([-1.0, -0.5],))])
lattice = square(shape=(L, L))
occ, *_ = init_config_spinful(key=jax.random.key(0), Ne=Ne, Ns=L * L, N_mc=4)
state = FermionFoundationState(occupations=occ, lattice=lattice, Ne=Ne,
                               system_couplings=jnp.broadcast_to(jnp.asarray(table[0]), (4, 5)),
                               system_ids=jnp.zeros(4, int), n_systems=1)
model = foundation_spin_token_sbp(lattice, Ne, num_layers=6, d_model=64, num_heads=16,
                                  coupling_table=table, dtype=jnp.float32, param_dtype=jnp.float64)
params = model.init(jax.random.key(1), jax.tree.map(lambda x: x[:1], state))
print(sum(x.size for x in jax.tree.leaves(params)))          # 288129
# and: model.apply(params, state) is identical for every row of `table` at init
```
