"""The extended t-t'-t_n-U-V Hubbard model as a *fixed-template* operator, and the
system grids the foundation modes train over.

``tachys.lattice.foundation.operators.combine_systems`` stitches one operator per
system into a single operator whose ``coupling`` carries one column per Monte Carlo
walker.  It can only do that when every system's operator has *identical tree
structure*, so unlike ``NQS/run_nqs.py`` -- which drops a term whose amplitude is
zero -- ``hubbard_square_pbc`` here always emits every term, zero coupling and all.
A system with V = 0 therefore still carries its (inert) V terms, because its
neighbour in the batch needs them.

The price is that the zero-coupling *off-diagonal* terms (t', t_n) are still
evaluated by the local estimator: a batch that varies t' pays for the t' hops in
every system, including the ones at t' = 0.  Diagonal terms (U, V, V^d) are cheap.

Conventions follow HF.py / AFQMC.py / NQS/run_nqs.py exactly:

    H = -t   sum_<ij>s   (c^dag_is c_js + h.c.)
        -t'  sum_<<ij>>s (c^dag_is c_js + h.c.)
        -t_n sum_<ij>s   density-assisted hopping
        +U   sum_i n_iu n_id
        +V   sum_<ij>    n_i n_j
        +V^d (sum_<ij>_x n_i n_j - sum_<ij>_y n_i n_j)

each nearest-neighbour bond counted once, n_i the full density.  Site s = row * Lx
+ col in tachys' order for ``square(shape=(Lx, Ly))``: col runs along a1 (x, Lx
sites), row along a2 (y, Ly sites).  Every builder takes the lattice as ``L``: an int
for the L x L torus, or a pair ``(Lx, Ly)`` for a rectangle (``lattice_dims``).
"""
import dataclasses
import itertools

import numpy as np

from tachys.lattice.fermions.fermion_operators import Cdn, Cdn_dag, Cup, Cup_dag, Ndn, Nup


# --------------------------------------------------------------------------- #
#  The lattice                                                                #
# --------------------------------------------------------------------------- #
def lattice_dims(L):
    """``(Lx, Ly)`` of a lattice given as an int (L x L) or as a pair (Lx, Ly).

    One spelling for both shapes, so that every square-lattice call site written
    before rectangles existed -- ``hubbard_square_pbc(8, s)`` -- still means what it
    meant, and a rectangle is simply ``hubbard_square_pbc((8, 10), s)``.
    """
    if isinstance(L, (tuple, list, np.ndarray)):
        if len(L) != 2:
            raise ValueError(f"a lattice is L or (Lx, Ly), got {L!r}")
        Lx, Ly = (int(v) for v in L)
    else:
        Lx = Ly = int(L)
    if Lx < 1 or Ly < 1:
        raise ValueError(f"lattice sides must be positive, got {Lx} x {Ly}")
    return Lx, Ly


def lattice_name(L):
    """The size part of every file and directory name: ``L8`` for 8 x 8, ``L8x10`` for 8 x 10.

    A square lattice keeps the name it always had, so no existing run is renamed."""
    Lx, Ly = lattice_dims(L)
    return f"L{Lx}" if Lx == Ly else f"L{Lx}x{Ly}"


# --------------------------------------------------------------------------- #
#  One system                                                                 #
# --------------------------------------------------------------------------- #
#: decimals kept of a renormalised U or t -- enough to erase float representation
#: error (8 * 1.1 = 8.799999999999999) and nothing a run could tell apart.
ROUND = 10


def effective_parameters(U, t, tn):
    """The (U, t) that a density-assisted hopping ``tn`` actually implies.

    ``tn`` is not a free parameter to be bolted onto a fixed (U, t): switching it
    on renormalises both.  The rule, in this order -- the hopping first, and the
    interaction from the *renormalised* hopping -- is

        t_eff = t - 2 tn        when tn < 0, else t
        U_eff = U * (t_eff + tn)

    so an attractive ``tn`` enhances the hopping (``t_eff = t + 2|tn| > t``) while
    a repulsive one leaves it alone, and either sign raises U by the same factor:
    ``U_eff = U (t + |tn|)`` for ``tn < 0`` and ``U (t + tn)`` for ``tn > 0``.

    ``tn = 0`` is left exactly alone, so the modes that do not sweep ``tn`` are
    untouched whatever ``t`` is.

    At the bare ``U = 8, t = 1`` this reproduces the two single-system runs the
    NQS states directory already holds, which is the check that fixes the
    convention:

        tn = -0.5  ->  t_eff = 2, U_eff = 12    U12.0_t2.0_tp0.0_tn-0.5
        tn = +0.5  ->  t_eff = 1, U_eff = 12    U12.0_t1.0_tp0.0_tn0.5

    NOTE: ``U * (t_eff + tn)`` is a literal product, so it reduces to
    ``U * (1 + tn)`` at ``t = 1`` but is not the dimensionless ``U * (1 + tn/t)``
    at other ``t``.  This one function is the only place the convention lives.
    """
    if not tn:
        return U, t
    t_eff = t - 2 * tn if tn < 0 else t
    U_eff = U * (t_eff + tn)
    if t_eff <= 0:
        raise ValueError(f"t_n = {tn:g} with t = {t:g} gives a non-positive effective hopping "
                         f"t_eff = {t_eff:g}; t must be positive.")
    # Round off the binary representation error of the product.  System.tag writes U
    # and t with repr(), so 8 * (1.2 - 0.1) reached the file names as
    # U8.799999999999999 rather than U8.8, splitting one row of a sweep off from the
    # rest by name alone.  ROUND decimals is far finer than any parameter these runs
    # resolve, so this changes a file name and nothing about the physics.
    return round(U_eff, ROUND), round(t_eff, ROUND)


@dataclasses.dataclass(frozen=True)
class System:
    """One Hamiltonian of the batch: the parameters that define it, *as simulated*.

    ``U`` and ``t`` are the effective ones -- ``effective_parameters`` has already
    been applied -- so this is literally what goes into ``hubbard_square_pbc``,
    into the file stem and into the conditioning vector.  The values they were
    renormalised from are kept in ``U_bare`` / ``t_bare`` for provenance only;
    they do not enter the physics.

    ``t`` sets the energy scale, and with a nonzero ``tn`` it differs from system
    to system, so ``couplings`` -- the dimensionless rest of the Hamiltonian --
    is taken against each system's own ``t``.
    """
    U: float = 8.0
    t: float = 1.0
    tprime: float = 0.0
    tn: float = 0.0
    V: float = 0.0
    Vd: float = 0.0
    U_bare: float = None
    t_bare: float = None

    #: the conditioning vector's components, in order
    COUPLING_NAMES = ("U/t", "tp/t", "tn/t", "V/t", "Vd/t")

    @classmethod
    def create(cls, U=8.0, t=1.0, tn=0.0, **rest):
        """A system from its *bare* U and t, with ``tn``'s renormalisation applied."""
        U_eff, t_eff = effective_parameters(U, t, tn)
        return cls(U=U_eff, t=t_eff, tn=tn, U_bare=U, t_bare=t, **rest)

    @property
    def renormalised(self):
        """True when ``tn`` moved U or t off their bare values."""
        return (self.U_bare is not None
                and (self.U != self.U_bare or self.t != self.t_bare))

    @property
    def couplings(self):
        """The dimensionless Hamiltonian, (5,): what the network is conditioned on.

        The full parameter set every time, not only the ones a given mode varies, so
        that the two modes share one architecture and one checkpoint signature: a
        component a mode holds fixed is simply a constant input, which the
        standardisation in ``foundation_sbp`` maps to zero.
        """
        t = self.t
        return np.array([self.U / t, self.tprime / t, self.tn / t, self.V / t, self.Vd / t])

    @property
    def tag(self):
        """The run_nqs.py file stem for this system, minus the run-wide suffix.

        Built exactly as ``NQS/run_nqs.py`` builds its ``filename``, so the
        per-system observables of a foundation run are named like -- and are
        directly comparable with -- the single-system runs, and ``plot_nqs.py``
        parses them unchanged.
        """
        Vext = (f"_V{self.V}" if self.V else "") + (f"_Vd{self.Vd}" if self.Vd else "")
        return (f"U{self.U}_t{self.t}_tp{self.tprime}_tn{self.tn}{Vext}")

    def label(self, varied=()):
        """A short human label naming only the parameters that are usually varied.

        ``varied`` are the mode's own parameters (``MODES[mode][0]``).  It exists for
        ``U``: the other couplings are zero unless a sweep moves them, so naming the
        nonzero ones names the sweep, while U is nonzero in every run and would
        clutter every label -- so it is named only when it is what the sweep varies.

        A system whose ``tn`` renormalised U or t says so, since the (U, t) it
        actually runs at is then not the one asked for on the command line.
        """
        parts = []
        if "U" in varied:
            parts.append(f"U={self.U:g}")
        if self.tprime:
            parts.append(f"t'={self.tprime:g}")
        if self.tn:
            parts.append(f"t_n={self.tn:g}")
        if self.V:
            parts.append(f"V={self.V:g}")
        if self.Vd:
            parts.append(f"V^d={self.Vd:g}")
        label = ", ".join(parts) if parts else "baseline: t'=t_n=V=V^d=0"
        if "U" in varied and len(parts) == 1:
            label += "  (baseline: t'=t_n=V=V^d=0)"
        if self.renormalised:
            label += f" [U={self.U:g}, t={self.t:g}]"
        return label


# --------------------------------------------------------------------------- #
#  Terms                                                                      #
# --------------------------------------------------------------------------- #
def bond_hop(t, i, j):
    """Spin-independent hopping on bond (i, j)."""
    return (-t * Cup_dag(i) * Cup(j) + -t * Cup_dag(j) * Cup(i)
            + -t * Cdn_dag(i) * Cdn(j) + -t * Cdn_dag(j) * Cdn(i))


def bond_density_hop(tn, i, j):
    """Density-assisted hopping on bond (i, j)."""
    up = -tn * (Ndn(i) * Cup_dag(i) * Cup(j)
                + Ndn(i) * Cup_dag(j) * Cup(i)
                + Ndn(j) * Cup_dag(i) * Cup(j)
                + Ndn(j) * Cup_dag(j) * Cup(i))
    dn = -tn * (Nup(i) * Cdn_dag(i) * Cdn(j)
                + Nup(i) * Cdn_dag(j) * Cdn(i)
                + Nup(j) * Cdn_dag(i) * Cdn(j)
                + Nup(j) * Cdn_dag(j) * Cdn(i))
    return up + dn


def bond_density_density(V, i, j):
    """V n_i n_j on bond (i, j), with the full density n = n_up + n_dn.

    Written out term by term because tachys cannot multiply a sum of operators.
    """
    return V * (Nup(i) * Nup(j) + Nup(i) * Ndn(j) + Ndn(i) * Nup(j) + Ndn(i) * Ndn(j))


def onsite_U(U, i):
    """On-site Hubbard interaction."""
    return U * Nup(i) * Ndn(i)


#: term group -> the ``System`` parameters that switch it on.  A group every system of
#: a batch holds at zero is not emitted at all, which is the only way to stop paying
#: for it: an off-diagonal term costs a wavefunction evaluation on every sample
#: whether or not its coupling vanishes.
TERM_GROUPS = {
    "t":      ("t",),            # nearest-neighbour hopping          4 off-diag/bond
    "tn":     ("tn",),           # density-assisted hopping           8 off-diag/bond
    "tprime": ("tprime",),       # next-nearest-neighbour hopping     4 off-diag/bond
    "U":      ("U",),            # on-site interaction                diagonal
    "V":      ("V", "Vd"),       # nearest-neighbour density-density  diagonal
}


def required_terms(systems):
    """The term groups a batch cannot drop: those with a nonzero parameter anywhere.

    ``combine_systems`` stitches one operator per system into one whose coupling
    carries a column per walker, and it can only do that when every system's
    operator has *identical tree structure*.  So the question is never "is this
    term zero in this system" but "is it zero in every system of the batch" -- a
    ``V`` sweep holds ``t_n`` and ``t'`` at zero throughout and can drop both, while
    a ``hopping`` sweep cannot drop either even for the systems sitting at zero.

    This is what makes the saving real rather than cosmetic.  The template emits 32
    off-diagonal terms per site -- 2 nearest-neighbour bonds x (4 bare hops + 8
    density-assisted) + 2 next-nearest x 4 -- and a ``V`` sweep uses only 8 of them.
    The other 24 were evaluated by the local estimator on every sample, which is
    most of ``t_exp``: at L = 8 the ``V`` sweep and the ``hopping`` sweep cost the
    same per step, though one of them uses none of those terms.

    ``U`` is always kept, even at ``U = 0``.  It is one diagonal term per site, so it
    costs nothing worth saving -- the whole saving is in the off-diagonal groups --
    and a template with no diagonal part at all is not something the rest of the
    stack expects: ``tachys.lattice.exact_diag.build_sparse_hamiltonian`` reads
    ``result.diagonal`` unconditionally and raises without it.
    """
    keep = {"U"}
    for name, params in TERM_GROUPS.items():
        if any(getattr(s, p) for s in systems for p in params):
            keep.add(name)
    return keep


def _checked_terms(terms, system):
    """``terms`` as a set, refusing to drop a group this system actually needs.

    Emitting too *many* groups is only waste; emitting too few silently changes the
    Hamiltonian, so that one is an error and not a warning.
    """
    terms = set(terms)
    unknown = terms - set(TERM_GROUPS)
    if unknown:
        raise ValueError(f"unknown term group(s) {sorted(unknown)}; "
                         f"known: {sorted(TERM_GROUPS)}")
    missing = required_terms([system]) - terms
    if missing:
        raise ValueError(
            f"term group(s) {sorted(missing)} were left out of the template, but this "
            f"system has them nonzero ("
            + ", ".join(f"{p}={getattr(system, p):g}" for g in sorted(missing)
                        for p in TERM_GROUPS[g] if getattr(system, p))
            + ").  Dropping them would silently change the Hamiltonian.")
    return terms


def hubbard_square_pbc(L, system, terms=None):
    """``system``'s Hamiltonian on an L x L (or, with ``L = (Lx, Ly)``, Lx x Ly) torus.

    Every term of the *template* is emitted whatever its amplitude, so that the
    operators of two different systems have identical tree structure and
    ``combine_systems`` can stitch them together.  See the module docstring.

    ``terms`` chooses what the template is: a group named in ``TERM_GROUPS`` but not
    in ``terms`` is not emitted at all.  The default is ``required_terms([system])``
    -- this system's own nonzero groups -- which is right for a single-system
    operator, as every observable builds.  **A batch must pass one set computed from
    the whole batch** (``required_terms(systems)``), or its members will not have the
    identical structure ``combine_systems`` needs.  Leaving out a group this system
    needs raises rather than quietly changing the physics.
    """
    s = system
    terms = _checked_terms(required_terms([s]) if terms is None else terms, s)
    Lx, Ly = lattice_dims(L)
    H = None

    def add(term):
        nonlocal H
        H = term if H is None else H + term

    for row in range(Ly):
        for col in range(Lx):
            i = row * Lx + col

            if "U" in terms:
                add(onsite_U(s.U, i))

            # Nearest neighbours, and the density-density amplitude on each: the x
            # bond (along a1) carries V + V^d, the y bond (along a2) V - V^d.
            nn = [
                (row * Lx + (col + 1) % Lx, s.V + s.Vd),        # +x
                (((row + 1) % Ly) * Lx + col, s.V - s.Vd),      # +y
            ]
            for j, V_bond in nn:
                if "t" in terms:
                    add(bond_hop(s.t, i, j))
                if "tn" in terms:
                    add(bond_density_hop(s.tn, i, j))
                if "V" in terms:
                    add(bond_density_density(V_bond, i, j))

            # Next-nearest neighbours
            nnn = [
                ((row + 1) % Ly) * Lx + (col + 1) % Lx,         # +x, +y
                ((row + 1) % Ly) * Lx + (col - 1) % Lx,         # -x, +y
            ]
            if "tprime" in terms:
                for j in nnn:
                    add(bond_hop(s.tprime, i, j))

    if H is None:
        raise ValueError(f"the template for {system.tag} has no terms at all; "
                         f"terms={sorted(terms)}")
    return H


# --------------------------------------------------------------------------- #
#  The system grids of the modes                                              #
# --------------------------------------------------------------------------- #
#: which parameters of ``System`` each mode varies, and the values it sweeps by default
MODES = {
    # t_n = +-0.5 at the bare U = 8, t = 1 are the two t_n points the NQS states
    # directory already holds, renormalised (see effective_parameters).
    "hopping": (("tprime", "tn"), ([-0.2, 0.2], [-0.5, 0.5])),
    "V":       (("V",),           ([-1.0, -0.75, -0.5, -0.25],)),
    "Vd":      (("Vd",),          ([-1.0, -0.75, -0.5, -0.25],)),
    # The on-site interaction as a sweep parameter of its own, alone or crossed with
    # one of the two neighbour interactions.  U is the one coupling that is never
    # zero and never small, so these modes do NOT use the 'axes' grid (see
    # DEFAULT_GRID and build_systems): 'U' takes its value list literally and the
    # two-parameter ones take the full U x V plane.
    "U":       (("U",),           ([2.0, 4.0, 6.0, 8.0, 10.0, 12.0],)),
    "UV":      (("U", "V"),       ([4.0, 6.0, 8.0, 10.0],
                                   [0.0, -0.25, -0.5, -0.75, -1.0])),
    "UVd":     (("U", "Vd"),      ([4.0, 6.0, 8.0, 10.0],
                                   [0.0, -0.25, -0.5, -0.75, -1.0])),
}

#: the grid each mode is swept on unless the command line says otherwise.
#:
#: The interaction and hopping sweeps measure what switching a coupling *on* does,
#: so their grid is 'axes': the origin plus one parameter off it at a time.  A U
#: sweep has no origin to sit at -- U = 0 is the free model, not a baseline the rest
#: is read against, and 'axes' would silently insert it -- so 'U' is swept 'zip',
#: which with one parameter is the value list exactly as given.  'UV' and 'UVd' are
#: read as a plane (how far the neighbour interaction moves things at each U), so
#: they are swept 'product': every (U, V) pair, V = 0 included as the per-U
#: baseline.  Note that this makes their system count the product of the two list
#: lengths, not their sum, so the default 4 x 5 is already 20 systems.
DEFAULT_GRID = {"hopping": "axes", "V": "axes", "Vd": "axes",
                "U": "zip", "UV": "product", "UVd": "product"}

#: the two interactions get a foundation model each rather than sharing one batch.
#: V is isotropic and V^d is the d-wave anisotropy, and at the attractive sign they
#: are not the same physics -- on the torus V < 0 phase-separates where V^d < 0 does
#: not -- so one network covering both would have to carry two unrelated phases, and
#: the conditioning would be asked to interpolate across the boundary between them.
#: Sweeping one at a time keeps every batch inside one phase, which is the regime a
#: shared network actually helps in.


def _axes(values_per_parameter):
    """The origin, then one parameter off it at a time.

    One varied parameter: the sweep itself, with 0 included once, ascending --
    ``[-1, -0.5]`` becomes ``[(-1,), (-0.5,), (0,)]``.

    Two: ``(a, 0)`` for every a, then ``(0, b)``, with the baseline ``(0, 0)``
    first -- the reference every other system is read against -- and only once
    however the value lists are written.  That is the grid ``NQS/runs.py`` already
    sweeps, and it keeps the number of systems linear in the number of values
    rather than quadratic.
    """
    if len(values_per_parameter) == 1:
        return [(v,) for v in sorted({0.0, *map(float, values_per_parameter[0])})]
    values_a, values_b = values_per_parameter
    points = [(0.0, 0.0)] + [(a, 0.0) for a in values_a] + [(0.0, b) for b in values_b]
    out = []
    for point in points:
        if point not in out:
            out.append(point)
    return out


def build_systems(mode, values_per_parameter, grid="axes", **fixed):
    """The list of ``System`` a run trains over.

    mode                  'hopping' (varies t' and t_n together), 'V' or 'Vd'
                          (each varies its one interaction, the other held at 0),
                          'U' (the on-site interaction alone), or 'UV' / 'UVd'
                          (U crossed with one of the neighbour interactions)
    values_per_parameter  one list of values per parameter the mode varies, in
                          ``MODES[mode]``'s order
    grid                  'axes'    one parameter off zero at a time, plus the
                                    origin.  Meaningless for a mode that varies U,
                                    which is rejected rather than handed a U = 0
                                    system it never asked for
                          'product' the full Cartesian product of the value lists
                          'zip'     the lists paired elementwise, same length; with
                                    one parameter, the value list exactly as given
    fixed                 the parameters held fixed across the batch, e.g. U=8.0.
                          A parameter the mode varies must NOT be in here -- the
                          caller drops it (run_fnqs.py does)
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")
    names = MODES[mode][0]
    if len(values_per_parameter) != len(names):
        raise ValueError(f"mode {mode!r} varies {len(names)} parameter(s), {names}, but "
                         f"{len(values_per_parameter)} list(s) of values were given")

    if grid == "axes":
        # 'axes' puts the origin in the batch and sweeps off it.  With U varied that
        # would add a U = 0 system -- the free model, which is not the baseline the
        # rest of a U sweep is read against -- so say so instead of building it.
        if "U" in names:
            raise ValueError(
                f"grid='axes' sweeps each parameter off zero and keeps the origin, which "
                f"would put U = 0 in the batch; mode {mode!r} varies U, so use "
                f"grid={DEFAULT_GRID[mode]!r} (its default) or name a grid explicitly")
        points = _axes(values_per_parameter)
    elif grid == "product":
        points = list(itertools.product(*values_per_parameter))
    elif grid == "zip":
        lengths = {len(v) for v in values_per_parameter}
        if len(lengths) > 1:
            raise ValueError("grid='zip' pairs the value lists elementwise, but they have "
                             f"lengths {sorted(len(v) for v in values_per_parameter)}")
        points = list(zip(*values_per_parameter))
    else:
        raise ValueError(f"grid must be 'axes', 'product' or 'zip', got {grid!r}")

    # System.create, not System: a nonzero t_n renormalises U and t (see
    # effective_parameters), and `fixed` carries the *bare* U and t.
    systems = [System.create(**dict(zip(names, map(float, point))), **fixed) for point in points]
    tags = [s.tag for s in systems]
    if len(set(tags)) != len(tags):
        raise ValueError("two systems of the batch have the same parameters: "
                         f"{sorted(t for t in tags if tags.count(t) > 1)}")
    return systems


# --------------------------------------------------------------------------- #
#  The same Hamiltonian at a boundary twist                                   #
# --------------------------------------------------------------------------- #
# Everything below is ``hubbard_square_pbc`` with one change: every hopping
# amplitude carries a Peierls phase,
#
#     t  ->  t e^{i phi . delta},        phi = (theta_x / Lx, theta_y / Ly),
#
# with ``delta`` the displacement of the bond and ``theta = (theta_x, theta_y)``
# the twist (``twist.Twist``).  The interactions (U, V, V^d) are untouched -- they
# are diagonal, and a gauge phase cannot reach them.
#
# The gauge, and why it is this one
# ---------------------------------
# Twisted boundary conditions ``psi(r + L e_x) = e^{i theta_x} psi(r)`` and a
# uniform vector potential spread over every bond are the same physics in two
# gauges, related by ``U = exp(i (theta/L) . sum_j r_j n_j)``.  This is the
# **uniform (Peierls) gauge**: periodic boundary conditions, with the phase shared
# equally by all L bonds of a row rather than concentrated on the one bond that
# crosses the seam.  Two reasons, both load-bearing:
#
# * ``[H, T_d] = 0`` exactly.  Translation invariance is the architecture's
#   backbone -- the kernels are indexed by displacement, the ansatz is an exact
#   K = 0 eigenstate -- and the seam gauge breaks it.  Here nothing about the
#   network has to change, and ``calculate_translation`` still measures <T_d> = 1.
# * The free-fermion state is *gauge-invariant in form*: the single-particle
#   orbitals stay the plain plane waves ``e^{i 2 pi n r / L}`` and only their
#   energies move, ``-2t cos((2 pi n - theta)/L)``.  So the twist deforms the
#   wavefunction only through the interactions, and the untwisted solution is the
#   right starting point -- which is what the zero-initialised phase head of
#   ``foundation_sbp.PhaseHead`` and the warm start of ``warmstart.py`` assume.
#
# Sign convention: with ``H = -t sum_i (e^{i phi} c^dag_{i+1} c_i + h.c.)`` the
# dispersion is ``-2t cos(k - phi)``, so a positive twist shifts the occupied
# momenta to ``k = +phi``.  ``theta -> -theta`` is complex conjugation, and
# E(theta) is even whenever the untwisted lattice has inversion symmetry.
#
# The fixed-template rule holds here too, and now includes the twist itself: the
# hopping couplings are complex for *every* twist, the PBC point included, so that
# the batch's coupling arrays have one dtype.


def _hop(w_up, w_dn, i, j):
    """``-w_s c^dag_{j,s} c_{i,s} - conj(w_s) c^dag_{i,s} c_{j,s}``: a Hermitian bond.

    ``j = i + delta``, so ``w_s`` is the amplitude of a species-``s`` hop *along*
    ``delta`` and its conjugate partner that of the hop back.  With
    ``w_s = t e^{i phi_s . delta}`` this is the twisted nearest- (or next-nearest-)
    neighbour hopping; with ``w_s = i t e^{i phi_s . delta}`` it is the derivative of
    that term with respect to the bond phase, which is what ``current_operator`` is
    built from.

    The two species carry their *own* amplitude because the twist is spin-resolved
    (see ``twist.Twist``): equal amplitudes are a charge twist, opposite phases a
    spin twist.  They are kept as two arguments rather than one, so that a caller
    cannot silently apply a charge twist where it meant a spin one.
    """
    wu, wuc = complex(w_up), complex(np.conj(w_up))
    wd, wdc = complex(w_dn), complex(np.conj(w_dn))
    return (-wu * Cup_dag(j) * Cup(i) + -wuc * Cup_dag(i) * Cup(j)
            + -wd * Cdn_dag(j) * Cdn(i) + -wdc * Cdn_dag(i) * Cdn(j))


def _density_hop(w_up, w_dn, i, j):
    """The density-assisted counterpart of ``_hop``: the same phases, with the
    spectator density of the other spin on either end of the bond.

    The phase belongs to the species that *moves*, so the up terms carry ``w_up``
    even though it is a down density that conditions them."""
    wu, wuc = complex(w_up), complex(np.conj(w_up))
    wd, wdc = complex(w_dn), complex(np.conj(w_dn))
    up = (-wu * Ndn(i) * Cup_dag(j) * Cup(i) + -wuc * Ndn(i) * Cup_dag(i) * Cup(j)
          + -wu * Ndn(j) * Cup_dag(j) * Cup(i) + -wuc * Ndn(j) * Cup_dag(i) * Cup(j))
    dn = (-wd * Nup(i) * Cdn_dag(j) * Cdn(i) + -wdc * Nup(i) * Cdn_dag(i) * Cdn(j)
          + -wd * Nup(j) * Cdn_dag(j) * Cdn(i) + -wdc * Nup(j) * Cdn_dag(i) * Cdn(j))
    return up + dn


def _bonds(L, row, col):
    """The four directed bonds emitted at site (row, col), as (j, delta).

    ``delta`` is the displacement in (x, y) cells, which is what the Peierls phase
    contracts with.  The nearest-neighbour bonds are ``+x`` and ``+y``, the
    next-nearest ones ``+x+y`` and ``-x+y``; counting each undirected bond once,
    as ``hubbard_square_pbc`` does.  ``L`` is an int or ``(Lx, Ly)``.
    """
    Lx, Ly = lattice_dims(L)
    up = (row + 1) % Ly
    nn = [(row * Lx + (col + 1) % Lx, (1, 0)),                    # +x
          (up * Lx + col, (0, 1))]                                # +y
    nnn = [(up * Lx + (col + 1) % Lx, (1, 1)),                    # +x +y
           (up * Lx + (col - 1) % Lx, (-1, 1))]                   # -x +y
    return nn, nnn


# --------------------------------------------------------------------------- #
#  The Hamiltonian, and its twist derivative                                  #
# --------------------------------------------------------------------------- #
def hubbard_square_twisted(L, twist, terms=None):
    """``twist``'s Hamiltonian on an L x L (or Lx x Ly) torus, in the uniform Peierls gauge.

    ``L`` is an int or ``(Lx, Ly)``; the x bonds carry ``theta_x / Lx`` and the y
    bonds ``theta_y / Ly``, so a twist is spread over the bonds that actually wind
    around its own direction.

    The fixed-template rule of ``hubbard_square_pbc`` holds: every term is
    emitted whatever its amplitude, so that the operators of two twists have
    identical tree structure and ``combine_systems`` can stitch them together.

    ``twist`` is a ``twist.Twist``; it carries the ``System`` whose couplings the
    non-hopping terms come from, so this function takes no separate system.

    ``terms`` trims the template exactly as in ``hubbard_square_pbc``.  Every twist
    of a run shares one System, so ``required_terms([system])`` is both this
    system's own set and the batch's -- there is no batch-wide subtlety here.
    """
    s = twist.system
    terms = _checked_terms(required_terms([s]) if terms is None else terms, s)
    # one bond phase per species: a charge twist makes them equal, a spin twist
    # opposite.  The interaction terms are diagonal and see neither.
    Lx, Ly = lattice_dims(L)
    phi_up, phi_dn = twist.flux_of((Lx, Ly), +1), twist.flux_of((Lx, Ly), -1)
    H = None

    def add(term):
        nonlocal H
        H = term if H is None else H + term

    def phases(delta):
        return tuple(np.exp(1j * (p[0] * delta[0] + p[1] * delta[1]))
                     for p in (phi_up, phi_dn))

    for row in range(Ly):
        for col in range(Lx):
            i = row * Lx + col
            if "U" in terms:
                add(onsite_U(s.U, i))

            nn, nnn = _bonds((Lx, Ly), row, col)
            # the x bond (along a1) carries V + V^d, the y bond (along a2) V - V^d
            for (j, delta), V_bond in zip(nn, (s.V + s.Vd, s.V - s.Vd)):
                pu, pd = phases(delta)
                if "t" in terms:
                    add(_hop(s.t * pu, s.t * pd, i, j))
                if "tn" in terms:
                    add(_density_hop(s.tn * pu, s.tn * pd, i, j))
                if "V" in terms:
                    add(bond_density_density(V_bond, i, j))

            if "tprime" in terms:
                for j, delta in nnn:
                    pu, pd = phases(delta)
                    add(_hop(s.tprime * pu, s.tprime * pd, i, j))

    if H is None:
        raise ValueError(f"the twisted template for {s.tag} has no terms at all; "
                         f"terms={sorted(terms)}")
    return H


def current_operator(L, twist, axis, channel="charge", terms=None):
    """``dH/dtheta_axis``: the particle current along ``axis`` (0 = x, 1 = y).

    ``channel`` picks which twist is differentiated, with
    ``theta_up = theta_c + theta_s`` and ``theta_dn = theta_c - theta_s``:

        'charge'  dH/dtheta_c -- both species differentiated with the same sign,
                  the particle current, which is what a charge twist's dispersion
                  slope is.
        'spin'    dH/dtheta_s -- the down species enters with the opposite sign,
                  so this is the *spin* current, the slope of a spin twist.

    The two are the same operator up to that sign, and at a pure charge twist the
    spin current vanishes by symmetry (and vice versa), which is a check worth
    making rather than assuming.

    By Hellmann-Feynman ``<dH/dtheta> = dE/dtheta`` in the ground state, so this
    is the slope of the dispersion the twist resolves, measured directly on the
    sampled state rather than by differencing two runs.  It is Hermitian, and it
    is the *whole* current: the bare hopping, the next-nearest hopping and the
    density-assisted piece all carry the phase and all contribute.

    A bond's phase is ``p = theta_x delta_x / Lx + theta_y delta_y / Ly``, so
    ``dp/dtheta_axis = delta[axis] / L_axis``: bonds perpendicular to ``axis`` drop
    out, and the two diagonals contribute with opposite sign for ``axis = 0``.  On a
    rectangle the factor is the side *along* the current, ``Lx`` for x and ``Ly``
    for y.

    Units: ``theta`` in radians, so this is ``dE/dtheta``; the current per site is
    ``dE/dtheta / N`` and the superfluid/charge stiffness is its second derivative.

    ``terms`` trims the template as elsewhere.  Only the hopping groups appear here
    at all -- the interactions are diagonal and carry no phase, so they have no twist
    derivative -- and a hopping held at zero contributes nothing to dH/dtheta either.
    """
    if axis not in (0, 1):
        raise ValueError(f"axis must be 0 (x) or 1 (y), got {axis!r}")
    if channel not in ("charge", "spin"):
        raise ValueError(f"channel must be 'charge' or 'spin', got {channel!r}")
    s = twist.system
    terms = _checked_terms(required_terms([s]) if terms is None else terms, s)
    Lx, Ly = lattice_dims(L)
    L_axis = (Lx, Ly)[axis]
    phi = {+1: twist.flux_of((Lx, Ly), +1), -1: twist.flux_of((Lx, Ly), -1)}
    #: d(theta_s)/d(theta_channel): +1 for both species in the charge channel, and
    #: -1 for the down species in the spin channel.  This is the whole difference
    #: between the particle current and the spin current.
    sign = {+1: 1.0, -1: 1.0 if channel == "charge" else -1.0}
    J = None

    def add(term):
        nonlocal J
        J = term if J is None else J + term

    def dw(amplitude, delta, spin):
        """d/dtheta of ``amplitude e^{i p_s}`` = ``i sign_s (delta[axis]/L_axis) amplitude e^{i p_s}``."""
        p = phi[spin][0] * delta[0] + phi[spin][1] * delta[1]
        return 1j * sign[spin] * (delta[axis] / L_axis) * amplitude * np.exp(1j * p)

    for row in range(Ly):
        for col in range(Lx):
            i = row * Lx + col
            nn, nnn = _bonds((Lx, Ly), row, col)
            for j, delta in nn:
                if "t" in terms:
                    add(_hop(dw(s.t, delta, +1), dw(s.t, delta, -1), i, j))
                if "tn" in terms:
                    add(_density_hop(dw(s.tn, delta, +1), dw(s.tn, delta, -1), i, j))
            if "tprime" in terms:
                for j, delta in nnn:
                    add(_hop(dw(s.tprime, delta, +1), dw(s.tprime, delta, -1), i, j))

    if J is None:
        raise ValueError(f"the current template for {s.tag} has no hopping terms; "
                         f"terms={sorted(terms)}")
    return J
