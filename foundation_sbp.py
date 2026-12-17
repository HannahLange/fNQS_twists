"""The SBP wavefunction of ``NQS/run_nqs.py``, conditioned on a system's couplings.

``tachys_architectures.spin_token_sbp`` builds

    log psi(x) = PairingHead(LayerNorm(Encoder(Embedding(tokens(x)))), x),

one token per (site, spin).  The foundation version evaluates

    log psi(x; c) = PairingHead(LayerNorm(Encoder(FiLM_c(Embedding(tokens(x))))), x)

for the per-sample coupling vector c = state.system_couplings: a shared network
that tells the systems of its batch apart by the couplings it is handed, rather
than one network per Hamiltonian.

Where the conditioning enters follows ``tachys.lattice.ansatz.rbm_foundation``:
there the Slater orbitals stay system-independent and only the backflow is
conditioned.  Here the PairingHead's bare pairing kernel (W, alpha, and the
optional d-wave prior) is the system-independent part, and the transformer trunk
-- the backflow -- is what c modulates.  The feature-wise linear modulation is

    x_s <- x_s * (1 + gamma(c)) + beta(c),

per channel and shared by every token, with ``gamma`` and ``beta`` the two halves
of an MLP of c whose last layer is zero-initialised.  At initialisation the model
is therefore *exactly* the unconditioned ``spin_token_sbp``, and the conditioning
grows from zero -- which keeps the first optimization steps as well behaved as a
single-system run's.

c is standardised before the MLP sees it, using the mean and spread of the run's
own system table: components a mode holds fixed (``System.couplings`` always
reports all five) map to zero and drop out, and the varying ones arrive at order
one however large U/t is.
"""
import functools
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from tachys_architectures.attention import FullRangeAttention, WindowAttention
from tachys_architectures.embedding import OrbitalEmbedding, spin_tokens
from tachys_architectures.encoder import EncoderBlock
from tachys_architectures.geometry import CellGeometry, cell_geometry, spin_lattice
from tachys_architectures.output import PairingHead


def standardiser(coupling_table):
    """(mean, scale) that map a run's coupling vectors to mean 0, spread 1.

    ``coupling_table`` is (n_systems, n_couplings), one row per system.  A
    component that does not vary across the systems has zero spread; it is given
    scale 1 and so is mapped to the constant 0, which the FiLM MLP's bias absorbs.
    """
    table = np.asarray(coupling_table, dtype=np.float64)
    mean = table.mean(axis=0)
    scale = table.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return mean, scale


class FiLM(nn.Module):
    """x -> x * (1 + gamma(c)) + beta(c), per channel, shared across tokens.

    The MLP's output layer is zero-initialised, so the module starts as the
    identity and the network starts out unconditioned.
    """
    d_model: int
    hidden: int = 64
    param_dtype: Any = jnp.float64

    @nn.compact
    def __call__(self, x, c):
        """x (M, n_tokens, d_model), c (M, n_couplings) -> (M, n_tokens, d_model)."""
        h = nn.Dense(self.hidden, param_dtype=self.param_dtype)(c)
        h = nn.gelu(h)
        h = nn.Dense(2 * self.d_model, param_dtype=self.param_dtype,
                     kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)(h)
        gamma, beta = jnp.split(h, 2, axis=-1)
        return x * (1.0 + gamma[:, None, :]) + beta[:, None, :]


class ConditionedTrunk(nn.Module):
    """``MultiBandTransformer`` with a FiLM layer in front of the encoder.

    ``film_every_layer`` additionally modulates the stream before every encoder
    block, which lets the depth of the network respond to c rather than only its
    input.  Each block gets its own FiLM, all zero-initialised.
    """
    num_layers: int
    d_model: int
    geometry: CellGeometry
    local_dims: Any
    attention: Callable[[], nn.Module]
    film_hidden: int = 64
    film_every_layer: bool = False
    remat: bool = False
    param_dtype: Any = jnp.float64

    def setup(self):
        self.embed = OrbitalEmbedding(d_model=self.d_model, geometry=self.geometry,
                                      local_dims=self.local_dims, param_dtype=self.param_dtype)
        block = nn.remat(EncoderBlock) if self.remat else EncoderBlock
        self.layers = [block(attention=self.attention, d_model=self.d_model,
                             param_dtype=self.param_dtype) for _ in range(self.num_layers)]
        n_film = 1 + (self.num_layers if self.film_every_layer else 0)
        self.films = [FiLM(d_model=self.d_model, hidden=self.film_hidden,
                           param_dtype=self.param_dtype) for _ in range(n_film)]
        self.out_layer_norm = nn.LayerNorm(param_dtype=self.param_dtype)

    def __call__(self, local, c):
        x = self.films[0](self.embed(local), c)
        for i, layer in enumerate(self.layers):
            if self.film_every_layer:
                x = self.films[1 + i](x, c)
            x = layer(x)
        return self.out_layer_norm(x)


class FoundationSBP(nn.Module):
    """log psi(x; c): an SBP wavefunction shared across the systems of one batch.

    ``state`` is a ``FermionFoundationState``; its ``system_couplings`` (M,
    n_couplings) are standardised with ``cond_mean`` / ``cond_scale`` and fed to
    the trunk's FiLM layers.  ``occupations`` is read exactly as
    ``tachys_architectures.SBP`` reads it.
    """
    trunk: nn.Module
    output_layer: nn.Module
    tokens: Callable
    cond_mean: jnp.ndarray
    cond_scale: jnp.ndarray

    def _check(self, state):
        head = self.output_layer
        if state.Ne != head.Ne or state.occupations.shape[-1] != 2 * head.geometry.Ns:
            raise ValueError(f"the model was built for Ne = {head.Ne} on Ns = {head.geometry.Ns} sites, "
                             f"got Ne = {state.Ne} and occupations of shape {state.occupations.shape}")
        c = state.system_couplings
        if c.shape[-1] != self.cond_mean.shape[-1]:
            raise ValueError(f"the model was built for {self.cond_mean.shape[-1]} couplings per system, "
                             f"got system_couplings of shape {c.shape}")

    def _conditioning(self, state):
        """The standardised coupling vector of every sample, (M, n_couplings)."""
        c = jnp.asarray(state.system_couplings, dtype=self.cond_mean.dtype)
        return (c - self.cond_mean) / self.cond_scale

    def _features(self, state):
        return self.trunk(self.tokens(state.occupations), self._conditioning(state))

    def __call__(self, state):
        """log psi of a batch of configurations (a FermionFoundationState)."""
        self._check(state)
        return self.output_layer(self._features(state), state.occupations)

    def pairing_matrix(self, state):
        """The full pairing matrix, per sample: ``model.apply(p, state, method='pairing_matrix')``."""
        self._check(state)
        return self.output_layer.pairing_matrix(self._features(state))


def foundation_spin_token_sbp(lattice, Ne, num_layers, d_model, num_heads, coupling_table, *,
                              attention='full', kernel_size=5, mixing='fft', pair_form=None,
                              film_hidden=64, film_every_layer=False, complex=False, remat=False,
                              dtype=jnp.float64, param_dtype=jnp.float64):
    """``tachys_architectures.spin_token_sbp``, conditioned on a system's couplings.

    coupling_table    (n_systems, n_couplings) -- the run's systems, used only to
                      standardise the conditioning input (see ``standardiser``)
    film_hidden       width of the MLP that reads the couplings
    film_every_layer  modulate before every encoder block, not only the input
    The remaining arguments are ``spin_token_sbp``'s.
    """
    sites = cell_geometry(lattice, dtype)
    spin_sites = cell_geometry(spin_lattice(lattice), dtype)

    kw = dict(d_model=d_model, num_heads=num_heads, geometry=spin_sites, mixing=mixing,
              param_dtype=param_dtype)
    if attention == 'full':
        attn = functools.partial(FullRangeAttention, **kw)
    elif attention == 'window':
        attn = functools.partial(WindowAttention, kernel_size=kernel_size, **kw)
    else:
        raise ValueError(f"attention must be 'full' or 'window', got {attention!r}")

    trunk = ConditionedTrunk(num_layers=num_layers, d_model=d_model, geometry=spin_sites,
                             local_dims=2, attention=attn, film_hidden=film_hidden,
                             film_every_layer=film_every_layer, remat=remat,
                             param_dtype=param_dtype)
    head = PairingHead(d_model=d_model, Ne=Ne, geometry=sites, complex=complex,
                       param_dtype=param_dtype,
                       pair_form=None if pair_form is None else jnp.asarray(pair_form, dtype))
    mean, scale = standardiser(coupling_table)
    return FoundationSBP(trunk=trunk, output_layer=head, tokens=spin_tokens,
                         cond_mean=jnp.asarray(mean, dtype), cond_scale=jnp.asarray(scale, dtype))


# --------------------------------------------------------------------------- #
#  The same wavefunction with a phase, for a twisted Hamiltonian              #
# --------------------------------------------------------------------------- #
# A twisted Hamiltonian (``hamiltonian.hubbard_square_twisted``) is complex, its
# ground state carries a current, and the state above is real: ``log det A`` with
# a real pairing matrix has only the determinant's sign, ``0`` or ``i pi``, for a
# phase.  So a twisted run adds a **phase head**:
#
#     log psi(x; c) = log det A(y, x)  +  i sum_s g(y_s),
#     g = Dense_1 . gelu . Dense_h,    Dense_1 zero-initialised
#
# a real scalar read off the same trunk features ``y`` the determinant is built
# from, summed over tokens.  Three properties, all of them deliberate:
#
# * **It starts at zero.**  ``Dense_1`` is zero-initialised in kernel and bias, so
#   at step 0 the phase is identically 0 and the model is *bit-identical* to the
#   unconditioned ``spin_token_sbp`` -- the same statement this module already
#   makes about its FiLM, extended to the new piece.  The run begins at the real,
#   untwisted ansatz and grows the current from there, which in the Peierls gauge
#   is the right starting point: there the free-fermion state is twist-independent
#   and the phase is generated only by the interactions.
# * **It is translation invariant**, being a sum over tokens of a per-token
#   readout.  The ansatz therefore remains an exact K = 0 eigenstate, which is
#   correct here: in the Peierls gauge the momentum is carried by the Hamiltonian,
#   not by the state.  (``calculate_translation`` still measures <T_d> = 1; a
#   failure of that check means the gauge has leaked into the ansatz.)
# * **It is conditioned without any parameters of its own being conditioned.**
#   ``y`` already depends on the twist through the trunk's FiLM layers, so the
#   phase does too, while the head's parameters stay shared across the batch --
#   the split inherited from ``rbm_foundation`` (shared head, conditioned
#   backflow) is preserved exactly.
#
# ``complex_pairing`` additionally turns on ``PairingHead(complex=True)``, a
# second, independent imaginary part living in the pairing kernel itself
# (``W + i W_imag``).  It is off by default: ``W_imag`` is xavier- and not
# zero-initialised, so the state is complex and twist-dependent from step 0 and
# the run no longer starts from the real fNQS state.  The phase head alone is the
# honest minimal extension; the flag is there for when it is not expressive enough.


class PhaseHead(nn.Module):
    """y (M, n_tokens, d_model) -> a real scalar per sample, ``sum_s g(y_s)``.

    One hidden layer per token, zero-initialised output, summed over tokens: the
    sum is what makes it translation invariant, and the zero initialisation what
    makes the whole model start out real.  ``hidden`` defaults to ``d_model``;
    the cost is ``d_model * (hidden + 1)`` parameters, under 2% of the trunk.
    """
    hidden: int
    param_dtype: Any = jnp.float64

    @nn.compact
    def __call__(self, y):
        h = nn.Dense(self.hidden, param_dtype=self.param_dtype)(y)
        h = nn.gelu(h)
        h = nn.Dense(1, param_dtype=self.param_dtype,
                     kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)(h)
        return jnp.sum(h[..., 0], axis=-1)


class TwistedFoundationSBP(FoundationSBP):
    """``FoundationSBP`` plus ``+ i * PhaseHead(y)``: a complex log psi.

    Everything else -- the check, the standardisation of the conditioning vector,
    the trunk, the pairing matrix -- is the parent's, unchanged.
    """
    phase_head: nn.Module = None

    def __call__(self, state):
        """log psi of a batch of configurations (a FermionFoundationState)."""
        self._check(state)
        y = self._features(state)
        log_psi = self.output_layer(y, state.occupations)
        phase = self.phase_head(y)
        # log_psi is already complex (log_det returns log|det| + i arg det); promote
        # rather than assume a width, so float32 sampling stays complex64.
        cdtype = jnp.promote_types(jnp.result_type(log_psi, phase), jnp.complex64)
        return log_psi.astype(cdtype) + 1j * phase.astype(cdtype)


def twisted_foundation_sbp(lattice, Ne, num_layers, d_model, num_heads, coupling_table, *,
                           attention='full', kernel_size=5, mixing='fft', pair_form=None,
                           film_hidden=64, film_every_layer=False, phase_hidden=None,
                           complex_pairing=False, remat=False,
                           dtype=jnp.float64, param_dtype=jnp.float64):
    """``foundation_spin_token_sbp`` with a phase head, for a twisted run.

    coupling_table   (n_twists, n_couplings) -- the run's twists, used only to
                     standardise the conditioning input (see ``standardiser``)
    phase_hidden     width of the per-token phase MLP (default: ``d_model``)
    complex_pairing  also give the pairing kernel an imaginary part; see the
                     module docstring for why this is not the default
    The remaining arguments are ``foundation_spin_token_sbp``'s.
    """
    sites = cell_geometry(lattice, dtype)
    spin_sites = cell_geometry(spin_lattice(lattice), dtype)

    kw = dict(d_model=d_model, num_heads=num_heads, geometry=spin_sites, mixing=mixing,
              param_dtype=param_dtype)
    if attention == 'full':
        attn = functools.partial(FullRangeAttention, **kw)
    elif attention == 'window':
        attn = functools.partial(WindowAttention, kernel_size=kernel_size, **kw)
    else:
        raise ValueError(f"attention must be 'full' or 'window', got {attention!r}")

    trunk = ConditionedTrunk(num_layers=num_layers, d_model=d_model, geometry=spin_sites,
                             local_dims=2, attention=attn, film_hidden=film_hidden,
                             film_every_layer=film_every_layer, remat=remat,
                             param_dtype=param_dtype)
    head = PairingHead(d_model=d_model, Ne=Ne, geometry=sites, complex=complex_pairing,
                       param_dtype=param_dtype,
                       pair_form=None if pair_form is None else jnp.asarray(pair_form, dtype))
    phase = PhaseHead(hidden=d_model if phase_hidden is None else phase_hidden,
                      param_dtype=param_dtype)
    mean, scale = standardiser(coupling_table)
    return TwistedFoundationSBP(trunk=trunk, output_layer=head, tokens=spin_tokens,
                                cond_mean=jnp.asarray(mean, dtype),
                                cond_scale=jnp.asarray(scale, dtype),
                                phase_head=phase)
