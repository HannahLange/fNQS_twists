# fNQS_twist_tests — the twist / flux work, split out of `fNQS/`

This directory is a **full copy of `fNQS/` as it stood on 2026-12-13**, kept whole
so that the twisted-boundary-condition work still runs, plus the `states/` and
`results/` of every run that belongs to it.

## Why the split

`fNQS/` was carrying two separate projects. One sweeps a *coupling* — `V`, `V^d`,
`U`, and now the `UV` / `UVd` planes — and asks how the ground state moves. The
other, `--mode flux`, holds the Hamiltonian still and sweeps a **boundary twist**
to get the superfluid stiffness. The second needs a complex wavefunction, a phase
head, a twisted Hamiltonian and a warm start from a trained sweep, and all of that
threaded through `run_fnqs.py`, `hamiltonian.py` and `foundation_sbp.py` as `if
flux:` branches in code the coupling sweeps also run.

`fNQS/` has been narrowed to the coupling sweeps alone. Everything twist-related
lives here.

## What moved here

Code (deleted from `fNQS/`, kept here):

| file | what it is |
|---|---|
| `twist.py` | the `Twist`: its Peierls flux, conditioning vector, file tag, and the twist grids |
| `observables_twist.py` | the twisted energy and `dE/dtheta` |
| `stiffness.py` | fits `E(theta)` and `J(theta)` of every flux run and compares them |
| `warmstart.py` | starts a twisted run from a trained foundation state at one phase-diagram point |
| `benchmark_flux.py` | the ED benchmark of a twisted run |
| `job_stiffness.sh`, `job_measure_flux.sh` | their submissions |

Plus, inside the copies of the shared files: `--mode flux` in `run_fnqs.py`,
`hubbard_square_twisted` / `current_operator` in `hamiltonian.py`, `PhaseHead` /
`TwistedFoundationSBP` / `twisted_foundation_sbp` in `foundation_sbp.py`, and the
`flux` page of `plotting_scripts/summary_pdf.py`.

Runs: all ten `fNQS_flux_*` directories under `states/`, their nine counterparts
under `results/`, and `stiffness.png`, `stiffness_energy.png`,
`benchmark_flux.png` from `figures/`.

The **`fNQS_hopping_*` runs came too.** They are not twisted themselves, but they
are the trained sweeps the flux runs were warm started from, so they are what makes
these results reproducible; `fNQS/` keeps `--mode hopping` as a mode but has no
hopping runs left in it.

## `fNQS_k` now depends on this directory, not on `fNQS/`

`fNQS_k/fnqs_link.py` used to put `../fNQS` on `sys.path`; it now puts
`../fNQS_twist_tests` there instead, because that is where the modules it imports
(`twist`, `observables_twist`, the twisted Hamiltonian, the phase head) still
exist. **The consequence: `fNQS_k` is frozen against this copy and no longer
follows `fNQS/`.** A fix to `observables.py` or the trunk made in `fNQS/` after the
split will not reach `fNQS_k` unless it is copied here as well.
