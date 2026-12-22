"""The boundary twists a run trains over: one Hamiltonian, many k-points.

This module lives in ``fNQS`` and ``fNQS_k/twists.py`` re-exports it: a twist is
the same object whether a run sweeps the Brillouin zone (``fNQS_k``) or inserts a
small flux to measure the stiffness (``run_fnqs.py --mode flux``).

``fNQS`` conditions one network on a *list of Hamiltonians* and trains it across a
sweep of couplings.  ``fNQS_k`` holds the Hamiltonian fixed -- one point of the
phase diagram -- and conditions the network on the **boundary twist**
``theta = (theta_x, theta_y)`` instead.  Everything else about the batch is the
same: contiguous per-twist blocks of walkers, one shared set of parameters, a
conditioning vector per walker.

Why a twist and not a momentum
------------------------------
The SBP ansatz is an *exact* K = 0 translation eigenstate for any parameters, so
projecting a trained state onto K != 0 gives the zero vector, not a small one.
The way to reach the rest of the Brillouin zone is therefore to move the momentum
into the Hamiltonian: with the twist theta the allowed single-particle momenta of
the L x L torus become

    k = (2 pi n + theta) / L,      n = 0 .. L-1

so a run over N twists per direction samples the dispersion on an N times finer
grid than PBC alone.  ``hamiltonian_k`` puts the twist in as a uniform vector
potential (the Peierls gauge), which keeps ``[H, T_d] = 0`` and so leaves the
architecture -- and the exact K = 0 property -- untouched.  See ``README.md``.
(In that gauge the momenta above read ``k = 2 pi n / L`` with the *energies*
shifted instead; the two statements are the same physics in two gauges.)

What the ansatz gives at twist theta is therefore the lowest state *in the K = 0
sector* of H(theta) -- the global ground state up to the first level crossing, and
the K = 0 branch past it.  ``exact_k.ground_state`` reports both energies, and
``benchmark_ed_k.py`` compares against the K = 0 one, which is the only one the
ansatz can reach.

``zone_period`` is the other half of that statement: a 2 pi step in theta is a
gauge transformation ``exp(i (2 pi / L) sum_j r_j n_j)``, which leaves the
spectrum alone and shifts the state's momentum by ``2 pi Ne / L``.  So for
``Ne / L`` an integer -- L = 8 at Ne = 56, say -- the extended zone is redundant
and K = 0 is all there is; otherwise it steps through ``L / gcd(Ne, L)`` distinct
sectors before repeating, and ``zones`` is how a run covers them.

Units
-----
``theta_x`` and ``theta_y`` are stored **in units of pi**, because that is how the
interesting values read: 0 is periodic, 1 is antiperiodic, and a run of N twists
is ``2 j / N``.  ``radians`` converts, and nothing downstream
uses the stored number except the file stem and the labels.
"""
import dataclasses
import itertools
import math

import numpy as np

from hamiltonian import System, lattice_dims


# --------------------------------------------------------------------------- #
#  One twist                                                                  #
# --------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True)
class Twist:
    """One member of the batch: the shared ``System`` at the twist (theta_x, theta_y).

    The ``System`` is the *same object* for every twist of a run -- that is the
    whole premise, one point of the phase diagram -- and is carried along only so
    that each twist can name itself and build its own Hamiltonian.

    ``theta_x`` / ``theta_y`` are in units of pi (see the module docstring).
    """
    system: System
    theta_x: float = 0.0
    theta_y: float = 0.0
    #: the *spin* twist, in units of pi.  The two species are twisted by
    #: ``theta_up = theta + theta_s`` and ``theta_dn = theta - theta_s``, so
    #: ``theta_s = 0`` is the charge twist this class started as, and
    #: ``theta = 0, theta_s != 0`` is a pure spin twist.
    #:
    #: It is the extra freedom that reaches the momentum sectors a charge twist
    #: cannot: a 2 pi step on species sigma shifts K by ``2 pi N_sigma / L``, so
    #: twisting the species independently reaches ``L / gcd(N_sigma, L)`` momenta
    #: per axis against ``L / gcd(Ne, L)`` for a charge twist (notes/twist_momentum).
    theta_sx: float = 0.0
    theta_sy: float = 0.0
    #: a joint U x twist batch (``run_fnqs.py --flux_U``): the members do NOT share one
    #: System, so the conditioning vector leads with ``System.couplings`` (5 numbers)
    #: and the twist's own 8 follow.  Off by default, so every single-Hamiltonian run
    #: conditions exactly as it always did.
    with_system: bool = False

    #: the conditioning vector's components, in order, for ``conditioning='flux'``.
    #: The spin components come last, so a charge-only run's vector is what it
    #: always was followed by two constants, which the standardiser drops.
    FLUX_NAMES = ("cos px", "sin px", "cos py", "sin py",
                  "cos psx", "sin psx", "cos psy", "sin psy")
    #: ... and for ``conditioning='angle'``
    ANGLE_NAMES = ("tx/pi", "ty/pi", "tsx/pi", "tsy/pi")

    @property
    def radians(self):
        """The charge twist (theta_x, theta_y) in radians."""
        return (math.pi * self.theta_x, math.pi * self.theta_y)

    @property
    def spin_radians(self):
        """The spin twist (theta_sx, theta_sy) in radians."""
        return (math.pi * self.theta_sx, math.pi * self.theta_sy)

    def radians_of(self, spin):
        """Species ``spin`` (+1 up, -1 down) sees ``theta + spin * theta_s``, in radians."""
        if spin not in (+1, -1):
            raise ValueError(f"spin must be +1 (up) or -1 (down), got {spin!r}")
        (tx, ty), (sx, sy) = self.radians, self.spin_radians
        return (tx + spin * sx, ty + spin * sy)

    def flux(self, L):
        """The *charge* Peierls phase per bond, ``(theta_x / Lx, theta_y / Ly)``, in radians.

        The twist is spread evenly over the bonds of a row (x) or a column (y), which
        is the uniform vector potential gauge.  ``L`` is the lattice: an int for the
        L x L torus, or ``(Lx, Ly)`` for a rectangle, where the two axes have
        different numbers of bonds to share their twist over.  This is what the
        conditioning vector is built from; the Hamiltonian uses ``flux_of``, which
        resolves the two species.
        """
        Lx, Ly = lattice_dims(L)
        tx, ty = self.radians
        return (tx / Lx, ty / Ly)

    def spin_flux(self, L):
        """The spin twist as a bond phase, ``theta_s / L_axis``: the spin counterpart of ``flux``."""
        Lx, Ly = lattice_dims(L)
        sx, sy = self.spin_radians
        return (sx / Lx, sy / Ly)

    def flux_of(self, L, spin):
        """Species ``spin``'s own bond phase, ``(theta + spin theta_s) / L_axis``.

        This is the phase ``hubbard_square_twisted`` puts on that species' bonds, and
        the only place the spin twist enters the Hamiltonian.
        """
        Lx, Ly = lattice_dims(L)
        tx, ty = self.radians_of(spin)
        return (tx / Lx, ty / Ly)

    def couplings(self, L, conditioning="flux"):
        """The conditioning vector the network is handed for this twist.

        'flux' -- (cos phi_x, sin phi_x, cos phi_y, sin phi_y) with ``phi =
            (theta_x/Lx, theta_y/Ly)`` the **bond** flux, not the twist.  Smooth, so a twist
            between the trained ones is meaningful, and periodic with exactly
            the period the Hamiltonian has: H depends on phi mod 2 pi, i.e. on
            theta mod 2 pi L.  Conditioning on ``cos theta`` instead would hand
            theta and theta + 2 pi the *same* vector, and those are two different
            runs here -- same spectrum, different momentum sector (see
            ``README.md``, "the extended zone").
        'angle' -- (theta_x / pi, theta_y / pi), the bare numbers; no periodicity
            at all, which is the honest choice for a run that stays inside one
            zone and the only one that keeps a monotone input.

        Either way a component that does not vary across the batch is mapped to
        the constant 0 by ``foundation_sbp.standardiser`` and drops out, exactly
        as a coupling a mode holds fixed does in ``fNQS``.
        """
        if conditioning == "flux":
            px, py = self.flux(L)
            sx, sy = self.spin_flux(L)
            own = np.array([math.cos(px), math.sin(px), math.cos(py), math.sin(py),
                            math.cos(sx), math.sin(sx), math.cos(sy), math.sin(sy)])
        elif conditioning == "angle":
            own = np.array([self.theta_x, self.theta_y, self.theta_sx, self.theta_sy])
        else:
            raise ValueError(f"conditioning must be 'flux' or 'angle', got {conditioning!r}")
        if self.with_system:
            return np.concatenate([np.asarray(self.system.couplings, dtype=np.float64), own])
        return own

    @property
    def twist_offset(self):
        """where the twist's own components start in ``couplings``: 0, or the number of
        System couplings in front of them in a joint U x twist batch"""
        return len(self.system.couplings) if self.with_system else 0

    @classmethod
    def coupling_names(cls, conditioning="flux", with_system=False):
        own = cls.FLUX_NAMES if conditioning == "flux" else cls.ANGLE_NAMES
        return (tuple(System.COUPLING_NAMES) + tuple(own)) if with_system else own

    @property
    def tag(self):
        """This twist's part of the file stem: ``thx<theta_x>_thy<theta_y>``, in units of pi.

        The full stem is ``L{L}_Ne{Ne}_{system.tag}_{twist.tag}_Nmc...``, i.e. the
        ``fNQS``/``NQS`` stem with the twist inserted after the Hamiltonian and
        before the run-wide suffix.  Everything before ``_Nmc`` therefore still
        names the physics, and a twist of (0, 0) is still written out -- a stem
        without ``thx`` is a PBC run from another directory, and the two should
        never collide silently.
        """
        tag = f"thx{self.theta_x:g}_thy{self.theta_y:g}"
        # the spin part is appended only when there is one, so every stem written
        # before spin twists existed still names the same calculation
        if self.has_spin:
            tag += f"_tsx{self.theta_sx:g}_tsy{self.theta_sy:g}"
        return tag

    @property
    def has_spin(self):
        return self.theta_sx != 0.0 or self.theta_sy != 0.0

    @property
    def is_pbc(self):
        return (self.theta_x == 0.0 and self.theta_y == 0.0 and not self.has_spin)

    @property
    def theta_up(self):
        """(theta_x, theta_y) of the up species, in units of pi."""
        return (self.theta_x + self.theta_sx, self.theta_y + self.theta_sy)

    @property
    def theta_dn(self):
        """(theta_x, theta_y) of the down species, in units of pi."""
        return (self.theta_x - self.theta_sx, self.theta_y - self.theta_sy)

    def momentum_index(self, L, Nup, Ndn):
        """The momentum sector this twist's K = 0 state is a state of, or None.

        A twist is a gauge transform of PBC only when *each species'* angle is an
        integer multiple of 2 pi (notes/twist_momentum, Lemma "single-valuedness"),
        and then the gauge operator shifts the momentum by ``2 pi N_sigma / L`` per
        2 pi on species sigma.  Returns ``(nx, ny)`` with ``K = 2 pi n / L``, so the
        K = 0 energy at this twist is an energy of the *untwisted* Hamiltonian in
        sector K; or None where no such statement exists, which is every twist that
        is not a 2 pi multiple and is the ordinary case on a dispersion cut.

        theta is in units of pi, so "an integer multiple of 2 pi" is an even integer.
        """
        angles = (*self.theta_up, *self.theta_dn)
        if any(abs(a - round(a)) > 1e-9 or round(a) % 2 for a in angles):
            return None
        Lx, Ly = lattice_dims(L)
        (ux, uy), (dx, dy) = self.theta_up, self.theta_dn
        return (int(round(ux) // 2 * Nup + round(dx) // 2 * Ndn) % Lx,
                int(round(uy) // 2 * Nup + round(dy) // 2 * Ndn) % Ly)

    def label(self):
        """A short human label: the twist, and what it does to the momentum grid."""
        base = f"theta = ({self.theta_x:g}, {self.theta_y:g}) pi"
        if self.with_system:
            base = f"U={self.system.U:g}, " + base
        if self.has_spin:
            base += f", theta_s = ({self.theta_sx:g}, {self.theta_sy:g}) pi"
        return base + "  [PBC]" if self.is_pbc else base


# --------------------------------------------------------------------------- #
#  The twist grids of the modes                                               #
# --------------------------------------------------------------------------- #
#: which components of the twist each mode varies.  Unlike ``fNQS``'s modes, these
#: do not change the physics -- every mode is the same Hamiltonian -- they only
#: choose which cut through the (theta_x, theta_y) torus the run resolves.
MODES = {
    # a line along k_x: the usual pair/particle dispersion cut
    "x":    ("theta_x",),
    # the zone diagonal, theta_x = theta_y
    "diag": ("theta_x = theta_y",),
    # the full torus of twists, values_a x values_b
    "grid": ("theta_x", "theta_y"),
    # a pure *spin* twist along x: theta_up = -theta_dn.  The charge sector is
    # untouched, so this is a cut through a different axis of the same torus
    "spin": ("theta_sx",),
    # small symmetric twists about theta = 0, for the curvature d2E/dtheta2 that is
    # the superfluid stiffness.  A charge twist, because that is what a phase
    # gradient of the condensate is; `spin` is the spin-stiffness counterpart.
    # Along x by default; `flux_axes` puts the same window along y, or along both
    # (two cuts through the origin sharing the theta = 0 member), which a rectangle
    # needs: there the x and y stiffnesses are different finite-size numbers, and
    # one network learns both responses at once
    "flux": ("theta_x and/or theta_y, small and symmetric about 0",),
    # the twists that are gauge transforms of PBC, one per momentum the ansatz can
    # reach: the up species alone is stepped by 2 pi, which moves K by 2 pi N_up / L
    # and leaves the Hamiltonian unitarily equal to the untwisted one.  This is the
    # mode whose K = 0 energies are the *untwisted* spectrum at K != 0.
    "momentum": ("2 pi steps on the up species",),
}


def zone_period(L, Ne):
    """How many 2 pi zones of twist are distinct for a K = 0 ansatz: ``L / gcd(Ne, L)``.

    Stepping theta by 2 pi is the gauge transformation
    ``exp(i (2 pi / L) sum_j r_j n_j)``: the spectrum of H is unchanged, and the
    momentum of the state is shifted by ``2 pi Ne / L``.  A K = 0 ansatz therefore
    describes a *different* sector after the step unless that shift is a multiple
    of 2 pi, and it returns to K = 0 after ``L / gcd(Ne, L)`` of them.

    Checked by exact diagonalization at 4x4, U = 8 (``exact_k.ground_state``):

        Ne = 4 (Ne/L = 1, period 1)   E_K0(0) = E_K0(2 pi) = -11.3215
        Ne = 2 (Ne/L = 1/2, period 2) E_K0(0) = -7.7641, E_K0(2 pi) = -4.0000,
                                      E_K0(4 pi) = -7.7641

    so a run at Ne = 56 on L = 8 gains nothing from ``zones > 1``, and one at
    Ne = 52 (period 2) gains a whole second sector.
    """
    return L // math.gcd(Ne, L)


def uniform_twists(n, zones=1):
    """Evenly spaced twists, ``n`` of them per ``2 pi``, in units of pi: ``2 j / n``.

    ``zones = 1`` covers [0, 2 pi): n = 1 is PBC alone, n = 2 adds antiperiodic,
    n = 4 adds the two quarter twists.  These are the values that refine the
    momentum grid uniformly -- with ``n`` twists the L x L torus resolves ``n L``
    momenta per direction.

    ``zones > 1`` continues past 2 pi, into the **extended zone**.  The spectrum
    of H is 2 pi periodic in theta, so for a method that finds the global ground
    state this would be pure repetition; for a K = 0 ansatz it is not, because the
    gauge transformation that relates the two Hamiltonians moves the momentum.
    ``zone_period(L, Ne)`` says how many zones are distinct -- often one.
    """
    if n < 1:
        raise ValueError(f"n_twist must be at least 1, got {n}")
    if zones < 1:
        raise ValueError(f"zones must be at least 1, got {zones}")
    return [2.0 * j / n for j in range(n * zones)]


def spin_zone_period(L, N_sigma):
    """How many 2 pi steps on *one* species are distinct for a K = 0 ansatz.

    ``zone_period``'s statement, per species: a 2 pi step on species sigma shifts
    the momentum by ``2 pi N_sigma / L``, so the K = 0 branch returns to itself
    after ``L / gcd(N_sigma, L)`` of them.  Stepping one species rather than both
    is what makes this larger than ``zone_period`` -- at Ne = L the charge period
    is 1 and this is 2 -- and that difference is the whole reason to run a spin
    flux (notes/twist_momentum, "what a spin twist reaches").
    """
    return L // math.gcd(N_sigma, L)


def momentum_twists(L, Nup):
    """(theta, theta_s) pairs, in units of pi, that step the up species by 2 pi.

    ``theta_up = 2 m``, ``theta_dn = 0`` in units of pi, i.e. theta = theta_s = m.
    One per distinct momentum the K = 0 ansatz can be pushed into along x, and the
    first is PBC.
    """
    return [(float(m), float(m)) for m in range(spin_zone_period(L, Nup))]


def flux_twists(n_side, flux_max):
    """``2 n_side + 1`` twists, ``-flux_max ... 0 ... +flux_max``, in units of pi.

    Symmetric on purpose.  E(theta) is even in theta for a time-reversal symmetric
    Hamiltonian, so the two halves are a free check of the sampling and of the
    phase head -- a fitted linear term that is not zero within its error bar says
    the curvature is not to be trusted either -- and the fit for the quadratic
    term is better conditioned with both signs than with one.

    They are kept small because the stiffness is the curvature *at* theta = 0: a
    twist large enough to reach the band curvature's own scale measures something
    else.  ``flux_max`` is in units of pi, so 0.05 is a 9 degree twist across the
    whole lattice, i.e. 9/L degrees per bond.
    """
    if n_side < 1:
        raise ValueError(f"n_twist must be at least 1 per side, got {n_side}")
    if not flux_max > 0:
        raise ValueError(f"flux_max must be positive, got {flux_max}")
    step = float(flux_max) / n_side
    return [round(j * step, 12) for j in range(-n_side, n_side + 1)]


#: which twist components a 'flux' batch moves: 'x' (the square-lattice default, and
#: every run made before rectangles), 'y', or 'xy' -- both cuts in one batch
FLUX_AXES = ("x", "y", "xy")


def build_twists(system, mode, values_a=None, values_b=None, n_twist=4, zones=1,
                 L=None, Nup=None, flux_max=0.05, flux_axes="x"):
    """The list of ``Twist`` a run trains over, PBC first.

    system    the one Hamiltonian of the run (``fNQS.hamiltonian.System``)
    mode      'x', 'diag' or 'grid' (see ``MODES``)
    values_a  theta_x values in units of pi; ``None`` uses ``uniform_twists``
    values_b  theta_y values, for 'grid' only
    n_twist   how many uniform twists per 2 pi, when the values are not given
    zones     how many 2 pi zones of twist to cover (see ``uniform_twists``)
    flux_axes mode 'flux' only: 'x', 'y' or 'xy' (see ``FLUX_AXES``).  'xy' is the
              x window ``(delta, 0)`` followed by the y window ``(0, delta)``, the
              shared ``(0, 0)`` once: ``2 (2 n_twist + 1) - 1`` twists

    (0, 0) is always in the batch and always first: it is the PBC point every
    other twist is read against, and the one that can be compared with the
    ``fNQS``/``NQS`` runs directly.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")

    #: every mode produces (theta_x, theta_y, theta_sx, theta_sy), in units of pi
    if mode == "momentum":
        if L is None or Nup is None:
            raise ValueError("mode 'momentum' needs L and Nup: which momenta a 2 pi step "
                             "reaches depends on the lattice and the up-spin count")
        if values_a is not None or values_b is not None:
            raise ValueError("mode 'momentum' chooses its own twists -- the 2 pi multiples; "
                             "it has no free values")
        points = [(t, 0.0, ts, 0.0) for t, ts in momentum_twists(L, Nup)]
    else:
        a = (uniform_twists(n_twist, zones) if values_a is None
             else [float(v) for v in values_a])
        if mode == "flux":
            if values_b is not None:
                raise ValueError("mode 'flux' takes one window, --values_a, and puts it "
                                 "along the axes `flux_axes` names")
            if flux_axes not in FLUX_AXES:
                raise ValueError(f"flux_axes must be one of {FLUX_AXES}, got {flux_axes!r}")
            a = (flux_twists(n_twist, flux_max) if values_a is None
                 else [float(v) for v in values_a])
            points = []
            if "x" in flux_axes:
                points += [(v, 0.0, 0.0, 0.0) for v in a]
            if "y" in flux_axes:
                points += [(0.0, v, 0.0, 0.0) for v in a]
        elif mode == "x":
            if values_b is not None:
                raise ValueError("mode 'x' twists only theta_x; use mode 'grid' for theta_y")
            points = [(v, 0.0, 0.0, 0.0) for v in a]
        elif mode == "spin":
            if values_b is not None:
                raise ValueError("mode 'spin' twists only theta_sx; use mode 'grid' for a plane")
            points = [(0.0, 0.0, v, 0.0) for v in a]
        elif mode == "diag":
            if values_b is not None:
                raise ValueError("mode 'diag' sets theta_y = theta_x; use mode 'grid' for both")
            points = [(v, v, 0.0, 0.0) for v in a]
        else:
            b = (uniform_twists(n_twist, zones) if values_b is None
                 else [float(v) for v in values_b])
            points = [(x, y, 0.0, 0.0) for x, y in itertools.product(a, b)]

    zero = (0.0, 0.0, 0.0, 0.0)
    ordered = [zero] + [p for p in points if p != zero]
    seen, unique = set(), []
    for p in ordered:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    twists = [Twist(system=system, theta_x=tx, theta_y=ty, theta_sx=tsx, theta_sy=tsy)
              for tx, ty, tsx, tsy in unique]
    tags = [t.tag for t in twists]
    if len(set(tags)) != len(tags):
        raise ValueError("two twists of the batch have the same tag: "
                         f"{sorted(t for t in tags if tags.count(t) > 1)}")
    return twists
