# Spin APBC: does the pairing kernel need a modification?

17 December 2026. Everything here was checked against the **committed** code (HEAD `d6f004d`),
not the uncommitted working tree. Script: `check_spin_apbc_kernel.py` in this folder.

Setup: θ↑ = (π, π), θ↓ = (−π, −π), uniform Peierls gauge. In this gauge the up Fermi sea is
centred at +φ and the down sea at −φ, with φ = π/L per axis. The pairs are (k↑, −k↓).

## Conclusion

1. **The kernel must be complex.** A real pairing kernel cannot represent the spin-APBC ground
   state at weak and intermediate coupling, whatever the trunk learns. The real sweep model
   cannot either.
2. **No new kernel modification is needed.** The committed `PairingHead(complex=True)`
   (kernel W + i W_imag) represents the free closed shell exactly. It keeps K = 0, and both
   committed builders already expose it (`complex=`, `complex_pairing=`).
3. **The fixed phase e^{+iφ·c} on the kernel is optional.** Its only advantage is that it saves
   W_imag, a few thousand parameters (about 2% of the network). Its cost is a new module. With a
   complex ψ the optimizer has to run in complex mode in either case. It is worth adding only if
   training with `complex_pairing` turns out to struggle.
4. **What remains is plumbing in `run_fnqs.py` and `warmstart.py`.** It is listed at the end.
   `foundation_sbp.py` and `tachys_architectures` stay as committed.

## 1. Why a real kernel cannot work

The formal version (lemmas, proposition, corollary) is §8 of `fnqs_architecture.pdf`,
"Why the pairing kernel must be complex".

**Pair-function argument.** A translation-invariant pair function for the closed shell has the
form F(c) = Σ_{k∈S} λ_k e^{−ik·c}, with λ_k ≠ 0 and S the occupied up set. F(c) is real for
every c only if λ_{−k} = λ_k*, which requires S = −S. The up sea is centred at +φ, so S ≠ −S;
for example, n = 2 is occupied and n = −2 is not. No real table works. This holds for any
antiperiodic direction in the uniform gauge.

**Ansatz-independent bound.** The sweep model (`FoundationSBP`, no phase head) gives a real ψ.
For a real ψ, ⟨ψ|H|ψ⟩ = ⟨ψ|Re H|ψ⟩, because Im H is antisymmetric. So **no real wavefunction
gets below the lowest eigenvalue of Re H**. Re H is the same Hubbard model with periodic
boundaries and every hopping reduced to t cos(φ·δ). The best overlap of any real ψ with the
ground state is (1 + |Σ_x ψ(x)²|)/2. At U = 0 the sum Σψ² vanishes exactly, because S ≠ −S.

Free fermions at n = 0.8, U = 0 (energy per site):

| lattice | t′ | E₀/N | best real E/N | error per site |
|---|---|---|---|---|
| 8×10 | −0.2 / 0 / +0.2 | −1.4921 / −1.5804 / −1.6687 | −1.4095 / −1.4770 / −1.5754 | 0.083 / 0.103 / 0.093 |
| 12×15 | −0.2 / 0 / +0.2 | −1.5046 / −1.5818 / −1.6810 | −1.4640 / −1.5405 / −1.6347 | 0.041 / 0.041 / 0.046 |
| 16×20 | −0.2 / 0 / +0.2 | −1.5063 / −1.5851 / −1.6800 | −1.4829 / −1.5591 / −1.6519 | 0.023 / 0.026 / 0.028 |

The stiffness is read from energy differences of order ½ρ_s δ²/L_x², about 10⁻⁴ per site or less
for |δ| ≤ 0.05π. The real-ansatz error is two to three orders of magnitude larger.

Exact diagonalisation, Ne = 8, t′ = 0:

| U | 3×4: E₀ | 3×4: best real E | 3×4: best real overlap² | 4×4: E₀ | 4×4: best real E | 4×4: best real overlap² |
|---|---|---|---|---|---|---|
| 0 | −19.314 | −10.657 | 0.500 | −22.627 | −14.142 | 0.500 |
| −1 | −20.750 | −12.377 | 0.500 | −23.722 | −15.507 | 0.500 |
| −2 | −22.405 | −14.571 | 0.501 | −25.023 | −17.259 | 0.501 |
| −4 | −26.451 | −20.213 | 0.517 | −28.368 | −22.065 | 0.511 |
| −6 | −31.600 | −26.998 | 0.583 | −32.911 | −28.320 | 0.568 |
| −8 | −37.793 | −34.307 | 0.688 | −38.707 | −35.320 | 0.680 |
| −12 | −51.926 | −49.567 | 0.833 | −52.477 | −50.249 | 0.835 |

The best real overlap is stuck at 1/2 up to U ≈ −4 and approaches 1 only at strong coupling.
There the pairs are tight, and an on-site pair does not see a spin twist, because θ↑ + θ↓ = 0.
The range of interest, U = −0.1 … −6, is where a real ansatz fails most.

**The phase head does not rescue a real kernel.** In the flux runs the missing phase is, at
U = 0, φ·(Σ_↑ r_j − Σ_↓ r_j) mod π. This is a global dipole modulo L. The zero-initialised
phase head would have to learn it from translation-invariant token features: possible in
principle, not to be expected in practice. The sweep has no phase head at all.

## 2. The committed complex kernel is enough

- **`PairingHead(complex=True)`, table set to the free pair function** (the actual pair class
  table, constant features):
  - 4×4, Ne = 8: max |log ψ_head − log ψ_exact − const| = 3.7 × 10⁻¹⁵;
  - 8×8, Ne = 24: 4.0 × 10⁻¹².
- **The same head with `complex=False`** and the real part of the table: errors of 38 and 6.2.
- **`foundation_spin_token_sbp(complex=True)`, random weights, 4×4:** log ψ is complex128.
  ψ(T_d x)·sgn/ψ(x) = 1 to 3.6 × 10⁻¹⁵ over 4 translations × 64 configurations, so K = 0 holds
  exactly. This is expected, because the kernel is still indexed by the displacement class
  only.

## 3. What has to change relative to HEAD

Already committed and usable as is:
- `Twist.theta_sx/theta_sy`;
- per-species bond phases in `hubbard_square_twisted` and `current_operator`;
- the spin slots of the conditioning vector, which `standardiser` maps to 0 when they are constant;
- the complex kernel in both builders;
- the complex flux model.

| file | change | size |
|---|---|---|
| `run_fnqs.py` | Allow `--complex_pairing` in a sweep (the guard at line 665), and pass `complex=bool(args.complex_pairing)` to `foundation_spin_token_sbp` (line 889). | ~3 lines |
| `run_fnqs.py` | `MARCH(mode="complex")` when the sweep is complex (line 910). | 1 line |
| `run_fnqs.py` | `--spin_apbc`: the sweep builds `hubbard_square_twisted(L, Twist(system=s, theta_sx=1, theta_sy=1))` instead of `hubbard_square_pbc` (line 838); every flux twist gets `theta_sx = theta_sy = 1`; a name tag. | ~10 lines |
| `warmstart.py` | `source_model(..., complex=...)`, so that a complex sweep checkpoint (with `W_imag`) restores. `transfer` copies `W_imag` by path, provided the flux run also uses `--complex_pairing 1`. | ~3 lines |
| `observables.py` | Observables that move one spin pick up e^{±iφ·R}: `bonds`, `paircond`, `pair`, S⁺S⁻ in `spin`, `mixed`. Either divide the phase out or skip these groups. Energy, the currents, density, S^z, on-site pairs and translation are unaffected. | per group |

This list does not cover the rectangles (8×10, 12×15, 16×20). They need (Lx, Ly) in the
Hamiltonian, the twist, the observables, the warm start and the stiffness, whatever kernel is
used. That is the uncommitted work in the tree.

## Reproduce

```bash
source ~/Emery_Project/tachys_arch_env/bin/activate
python fNQS_twist_tests/notes/check_spin_apbc_kernel.py          # uses this checkout
python fNQS_twist_tests/notes/check_spin_apbc_kernel.py SRC_DIR  # e.g. a `git archive HEAD` copy
```

The run takes about 25 minutes, almost all of it the 4×4 ED: 3.3M states, seven values of U, two
eigensolves each.
