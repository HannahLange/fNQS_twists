#!/usr/bin/env python
"""Start a twisted run from a trained foundation state at one phase-diagram point.

A foundation run trains **one** network across a sweep -- the t'/t_n plane, say --
and conditions it on each system's couplings.  A ``--mode flux`` run (and every
run in ``fNQS_k/``) trains one network across a batch of *twists* at a **single**
point of that plane.  The two share everything but the conditioning: same trunk, same
tokens, same pairing head, and only the FiLM input layer and the phase head
differ.  So a twisted run need not start from noise.  It can start from the state
the sweep already learned at the point it is about to twist, and spend its steps
on the flux response alone -- which is the whole quantity when the flux is small.

What is transferred, and why it is exact
----------------------------------------
Every parameter whose shape matches is copied.  At ``L = 8``, ``sbp16_4_6`` that
is 92 of the source's 93 leaves: the attention blocks, the tokens, the pairing
head, and both FiLM Dense layers bar one kernel.

The exception is the FiLM input layer ``trunk/films_*/Dense_0``, whose kernel is
``(n_couplings, hidden)``: the source reads 5 couplings, this reads 8 flux
numbers, so the kernel cannot be copied.  It is not *dropped* either.  FiLM is

    h = Dense_0(c) -> gelu -> Dense_1 -> (gamma, beta),   x -> x(1 + gamma) + beta

so the only thing the trained network ever did with ``c`` at the chosen point was
produce the constant pre-activation ``W^T c* + b``.  Setting the new kernel to
**zero** and the new bias to exactly that constant reproduces that pre-activation
for every twist, which makes the warm-started model *identical* to the trained one
at the point it came from -- and the zero kernel means the flux starts out doing
nothing, so training learns the flux response from the trained state rather than
around it.  The phase head is zero-initialised by construction
(``foundation_sbp.PhaseHead``), so log psi starts real as well.

The consequence worth stating: at step 0 every twist of the batch is the same
trained state, so E(theta) starts flat.  A stiffness measured off a run that has
not trained long enough is therefore biased *towards zero*, never away from it.

    python warmstart.py --run states/fNQS_hopping_L8_Ne50_... --at tprime=0,tn=0.5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp

from tachys.lattice.lattice_database import square
from tachys.lattice.foundation.foundation_state import FermionFoundationState
from foundation_sbp import foundation_spin_token_sbp, standardiser
from hamiltonian import lattice_dims


def load_manifest(run_dir):
    """the foundation.json of a trained fNQS run"""
    path = Path(run_dir) / "foundation.json"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist: the warm-start flag wants the run "
                         "directory of a trained foundation run, the one holding "
                         "foundation.json")
    return json.loads(path.read_text())


def parse_at(text):
    """'tprime=0.0,tn=0.5' -> {'tprime': 0.0, 'tn': 0.5}"""
    wanted = {}
    for piece in str(text).split(","):
        piece = piece.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise SystemExit(f"--at wants name=value pairs, got {piece!r}")
        name, value = piece.split("=", 1)
        wanted[name.strip()] = float(value)
    if not wanted:
        raise SystemExit("--at named no coupling")
    return wanted


def pick_system(manifest, wanted, atol=1e-9):
    """the one system of the run whose couplings are ``wanted``, or a useful error.

    Only the couplings named are matched, so ``tprime=0,tn=0.5`` is enough on a
    hopping sweep where U, V and V^d are the same everywhere.  An ambiguous match
    is an error rather than a silent first-hit: two systems that agree on the named
    couplings differ on one that was not named, and picking either would be a guess.
    """
    systems = manifest["systems"]
    unknown = [k for k in wanted if k not in systems[0]]
    if unknown:
        raise SystemExit(f"{sorted(unknown)} is not a coupling of this run; it has "
                         + ", ".join(k for k in systems[0] if isinstance(systems[0][k], float)))
    hits = [s for s in systems
            if all(abs(s[k] - v) <= atol + 1e-6 * abs(v) for k, v in wanted.items())]
    if not hits:
        near = sorted(systems, key=lambda s: sum((s[k] - v) ** 2 for k, v in wanted.items()))[:4]
        raise SystemExit(
            "no system of the run sits at " + ", ".join(f"{k}={v:g}" for k, v in wanted.items())
            + ".  The closest are:\n"
            + "\n".join("    " + ", ".join(f"{k}={s[k]:g}" for k in wanted) for s in near))
    if len(hits) > 1:
        raise SystemExit(f"{len(hits)} systems match "
                         + ", ".join(f"{k}={v:g}" for k, v in wanted.items())
                         + "; name more couplings so the point is unique")
    return hits[0]


def lattice_of(manifest):
    """((Lx, Ly), Ne) of a trained run, from the manifest or from its first file stem.

    The manifest carries ``Lx``/``Ly`` (every run since rectangles), or only ``L``
    (square runs before them).  Runs written before the manifest carried a size at
    all still name it in every stem -- ``L8_Ne50_...`` or ``L8x10_Ne64_...`` -- so the
    stem is the fallback rather than a reason to skip the check.  Returns None in
    place of whichever of the two nothing says.
    """
    dims, Ne = None, manifest.get("Ne")
    if manifest.get("Lx") is not None and manifest.get("Ly") is not None:
        dims = (int(manifest["Lx"]), int(manifest["Ly"]))
    elif manifest.get("L") is not None:
        dims = lattice_dims(manifest["L"])
    if dims is not None and Ne is not None:
        return dims, int(Ne)
    systems = manifest.get("systems") or [{}]
    for part in str(systems[0].get("stem", "")).split("_"):
        if part.startswith("Ne") and part[2:].isdigit():
            Ne = int(part[2:]) if Ne is None else Ne
        elif dims is None and part.startswith("L"):
            sides = part[1:].split("x")
            if all(side.isdigit() for side in sides) and len(sides) in (1, 2):
                dims = lattice_dims(int(sides[0]) if len(sides) == 1
                                    else tuple(map(int, sides)))
    return dims, (None if Ne is None else int(Ne))


#: the parameters that have to agree for a warm start to mean anything, and what
#: each one being wrong would silently produce
MUST_MATCH = {
    "U":      "a different interaction strength",
    "t":      "a different hopping, hence a different energy scale",
    "tprime": "a different next-nearest-neighbour hopping",
    "tn":     "a different density-assisted hopping",
    "V":      "a different nearest-neighbour interaction",
    "Vd":     "a different d-wave interaction",
}


def check_matches(manifest, source_system, system, L, Ne):
    """Raise unless this run is at *exactly* the point ``source_system`` was trained at.

    ``system`` is the run's own ``System``, i.e. the parameters **as simulated** --
    ``System.create`` has already applied ``t_n``'s renormalisation of U and t, and
    the manifest stores the renormalised values too.  So the comparison is
    effective against effective, which is the only pair that is apples to apples:
    comparing the *bare* command line against the manifest would demand ``--U 12``
    at a ``t_n = 0.5`` point whose bare U is 8, and ``System.create`` would then
    renormalise that again to U = 18 -- a different Hamiltonian, with the check
    passing.  (That is not hypothetical; it is the bug this function was written
    for.)

    The lattice (``L``, an int or ``(Lx, Ly)``) and Ne are checked as well.  A wrong
    size is caught downstream as a shape mismatch -- but not a transposed
    rectangle, 10 x 8 against 8 x 10, which has every shape right -- and a wrong Ne
    need not be either: it changes the number of occupied
    orbitals without necessarily changing any parameter's shape, so a warm start
    across fillings could otherwise load cleanly and mean nothing.

    Every mismatch is reported, not just the first, so that a wrong command line is
    fixed in one go rather than one error per run.
    """
    problems = []

    src_dims, src_Ne = lattice_of(manifest)
    here_dims = lattice_dims(L)
    if src_dims is not None and tuple(here_dims) != tuple(src_dims):
        problems.append(f"lattice: this run is {here_dims[0]} x {here_dims[1]}, the trained "
                        f"state is {src_dims[0]} x {src_dims[1]}")
    if src_Ne is not None and int(Ne) != int(src_Ne):
        problems.append(f"Ne: this run is {Ne}, the trained state is {src_Ne}")

    renormalised = []
    for name, consequence in MUST_MATCH.items():
        there = source_system.get(name)
        if there is None:
            continue
        here = float(getattr(system, name))
        if abs(here - float(there)) > 1e-9:
            problems.append(f"{name}: this run simulates {here:g}, the trained state has "
                            f"{float(there):g}  -- {consequence}")
            if name in ("U", "t") and system.renormalised:
                renormalised.append(name)

    if not problems:
        return

    lines = ["the warm start does not match this run, so it would not be a warm start "
             "but a different calculation:"]
    lines += ["  " + line for line in problems]
    if renormalised:
        bare_U, bare_t = source_system.get("U_bare"), source_system.get("t_bare")
        lines += [
            "",
            f"  --U and --t are the BARE values: t_n = {system.tn:g} renormalises them to "
            f"U = {system.U:g}, t = {system.t:g}",
            "  (hamiltonian.effective_parameters), and the manifest records the "
            "renormalised ones.",
            f"  Pass the sweep's own bare values: --U {bare_U:g} --t {bare_t:g}"
            if bare_U is not None and bare_t is not None else
            "  Pass the sweep's own bare --U and --t, not the renormalised ones."]
    raise SystemExit("\n".join(lines))


def source_model(manifest, L, Ne, *, num_layers, d_model, num_heads, film_hidden,
                 film_every_layer, pair_form=None, complex=False):
    """the fNQS model the checkpoint was written by, rebuilt to restore onto.

    The architecture is not in the manifest -- it is in the run's directory name --
    so it is passed in and checked by the restore: a mismatch shows up as an orbax
    structure error rather than as silently wrong weights.  ``complex``: the source
    trained the complex pairing kernel (a ``--spin_apbc`` sweep), whose ``W_imag``
    the restore must have a slot for.
    """
    table = np.asarray([s["couplings"] for s in manifest["systems"]], dtype=np.float64)
    model = foundation_spin_token_sbp(
        square(shape=lattice_dims(L)), Ne, num_layers=num_layers, d_model=d_model,
        num_heads=num_heads, coupling_table=table, film_hidden=film_hidden,
        film_every_layer=film_every_layer, pair_form=pair_form, complex=complex,
        dtype=jnp.float32, param_dtype=jnp.float64)
    return model, table


def load_params(run_dir, model, table, L, Ne, step=None):
    """the trained parameters, restored onto ``model``'s own tree."""
    root = (Path(run_dir) / "checkpoints").resolve()  # orbax demands an absolute path
    steps = sorted(int(p.name) for p in root.iterdir() if p.name.isdigit())
    if not steps:
        raise SystemExit(f"no checkpoint under {root}")
    step = steps[-1] if step is None else int(step)
    if step not in steps:
        raise SystemExit(f"step {step} is not in {root} (have {steps})")
    Lx, Ly = lattice_dims(L)
    state = FermionFoundationState(
        occupations=jnp.zeros((1, 2 * Lx * Ly), dtype=jnp.int32), lattice=square(shape=(Lx, Ly)),
        Ne=Ne, system_couplings=jnp.asarray(table[:1]),
        system_ids=jnp.zeros((1,), dtype=jnp.int32), n_systems=len(table))
    template = model.init(jax.random.key(0), state)
    params = ocp.StandardCheckpointer().restore(str(root / str(step) / "params"), template)
    return params, step


def conditioning_at(table, system):
    """the standardised coupling vector the trained network saw at this system.

    ``standardiser`` is the source run's own, built from its whole coupling table,
    because that is the mapping the trained weights were fitted against.
    """
    mean, scale = standardiser(table)
    return (np.asarray(system["couplings"], dtype=np.float64) - mean) / scale


def _paths(tree):
    """{'a/b/c': leaf} for a parameter pytree"""
    return {"/".join(str(getattr(x, "key", x)) for x in path): leaf
            for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]}


def transfer(target, source, c_star):
    """``target``'s parameters with every transferable leaf taken from ``source``.

    Returns (params, report).  ``report`` counts what happened, and is printed by
    the caller rather than swallowed: a warm start that transferred three leaves
    because the architecture did not match must not look like one that worked.
    """
    src, dst = _paths(source), _paths(target)
    c_star = np.asarray(c_star, dtype=np.float64)
    folded, copied, kept, mismatched = {}, [], [], []

    for key, old in src.items():
        if key not in dst:
            continue
        if np.shape(old) == np.shape(dst[key]):
            copied.append(key)
            continue
        # the only leaf whose shape may differ is a FiLM input kernel, whose rows
        # are the conditioning components.  Anything else is an architecture
        # mismatch the caller must hear about, not a leaf to quietly skip.
        parent, _, name = key.rpartition("/")
        bias_key = f"{parent}/bias"
        ok = (name == "kernel" and np.ndim(old) == 2
              and np.shape(old)[0] == c_star.size
              and np.shape(old)[1:] == np.shape(dst[key])[1:]
              and bias_key in src and bias_key in dst)
        if not ok:
            mismatched.append((key, np.shape(old), np.shape(dst[key])))
            continue
        # zero kernel + the trained pre-activation as the bias: the twist starts
        # out doing nothing and the module reproduces the trained point exactly
        folded[key] = np.zeros(np.shape(dst[key]), dtype=np.asarray(dst[key]).dtype)
        folded[bias_key] = np.asarray(src[bias_key]) + c_star @ np.asarray(old)

    def like(value, leaf):
        """``value`` as an array placed the way ``leaf`` is placed.

        orbax restores onto a template this module builds on its own, so every
        source leaf comes back *committed* to the local default device, and
        ``jnp.asarray`` of a committed array stays committed.  A single
        committed leaf in the params tree pins the whole jitted call to that one
        device, which then collides with the shard_map's mesh:

            ValueError: Received incompatible devices for jitted computation.
            Got argument state.system_couplings ... with device ids [0] ...
            and shard_map inside jit with device ids [0, 1, 2, 3]

        (JAX names whichever argument it walks into first -- here the state --
        so the message does not point at the params that actually caused it.)
        Going through numpy drops the commitment, which is what the freshly
        initialised leaves of the target tree look like.  If the target leaf is
        itself committed -- a real sharding built by the run -- the copy adopts
        that sharding instead.
        """
        arr = jnp.asarray(np.asarray(value), dtype=leaf.dtype)
        if not getattr(leaf, "committed", False):
            return arr                       # uncommitted, like model.init's own
        try:
            return jax.device_put(arr, leaf.sharding)
        except (ValueError, TypeError):      # e.g. a non-addressable sharding
            return arr

    def take(path, leaf):
        key = "/".join(str(getattr(x, "key", x)) for x in path)
        if key in folded:
            return like(folded[key], leaf)
        if key in src and np.shape(src[key]) == np.shape(leaf):
            return like(src[key], leaf)
        kept.append(key)
        return leaf

    params = jax.tree_util.tree_map_with_path(take, target)
    report = {"copied": len(copied), "folded": sorted(set(
        k.rpartition("/")[0] for k in folded)), "kept": sorted(kept),
        "mismatched": mismatched, "source_leaves": len(src), "target_leaves": len(dst)}
    return params, report


def describe(report, manifest, system, run_dir, step):
    """the lines the run prints about its warm start, as a list"""
    lines = [f"warm start from {Path(run_dir).name}, step {step}",
             "  at " + ", ".join(f"{k}={system[k]:g}" for k in
                                 ("U", "t", "tprime", "tn", "V", "Vd") if k in system),
             f"  {report['copied']} of {report['source_leaves']} source leaves copied unchanged",
             f"  {len(report['folded'])} FiLM input layer(s) folded to the trained "
             "pre-activation (zero kernel: the flux starts inert)"]
    if report["kept"]:
        lines.append(f"  {len(report['kept'])} target leaf/leaves left at their "
                     "initialisation: " + ", ".join(report["kept"][:4])
                     + (" ..." if len(report["kept"]) > 4 else ""))
    for key, a, b in report["mismatched"]:
        lines.append(f"  NOT transferred -- shape {a} vs {b}: {key}")
    return lines


def build_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="the fNQS foundation run directory")
    p.add_argument("--at", required=True, help="the point, e.g. 'tprime=0.0,tn=0.5'")
    p.add_argument("--L", type=int, default=8)
    p.add_argument("--Ne", type=int, default=50)
    return p


def main(args):
    manifest = load_manifest(args.run)
    system = pick_system(manifest, parse_at(args.at))
    print(f"{Path(args.run).name}")
    print(f"  {len(manifest['systems'])} systems, mode {manifest.get('mode')}")
    print("  picked: " + system["label"] + "   stem " + system["stem"])
    print("  couplings " + ", ".join(f"{n}={v:g}" for n, v in
                                     zip(manifest["coupling_names"], system["couplings"])))
    table = np.asarray([s["couplings"] for s in manifest["systems"]], dtype=np.float64)
    print("  standardised conditioning: "
          + np.array2string(conditioning_at(table, system), precision=4))


if __name__ == "__main__":
    main(build_args().parse_args())
