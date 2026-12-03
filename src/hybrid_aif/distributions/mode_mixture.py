"""A Gaussian mixture whose components each carry a table over a set of categorical parents.

A mixture-carried continuous factor ``x`` whose transition switches on categorical factors (its
own mode parents) is believed jointly with their configuration ``c``. The component index ``z``
is a discrete latent; each component holds a Gaussian over ``x`` and a table ``q(c | z)``, its
*mode table*, a joint over the parents' configurations. The belief is the
:class:`ModeMixtureGaussian`; a component whose table is one-hot belongs to one configuration (the
mode-owned banks of ``docs/design/mixture-filtering.md`` D2 are the case where every table is),
and a prior independent of the modes gives every component the same table.

Its reduction after a grow (:func:`reduce_mode_mixture`) runs in two stages: Runnalls within each
configuration's group of candidates, then Runnalls across configurations under a joint cost,
Runnalls' cost on ``x`` plus the mass-weighted divergence of the two tables from their merge,
``w_i KL(t_i ‖ t*) + w_j KL(t_j ‖ t*)``. The operations that condition and grow the belief are in
:mod:`hybrid_aif.inference.mode_mixture`.
"""

import math
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from hybrid_aif.distributions.gaussian import Gaussian
from hybrid_aif.distributions.mixture import (
    MixtureGaussian,
    _mode_aligned_reduce,
    _runnalls_merge,
)


class ModeMixtureGaussian(MixtureGaussian):
    """A Gaussian mixture over ``x`` held jointly with a component index ``z`` and the
    configuration ``c`` of categorical mode parents.

    The belief is ``q(z, c, x) = q(z) · q(c | z) · q(x | z)``: it holds ``z``, ``c`` and ``x``
    jointly, and ``x`` and ``c`` are independent given the component. ``q(z)`` is the inherited
    ``log_weights``, ``q(x | z)`` the inherited ``means`` and ``chols``, and ``q(c | z)`` the
    mode table ``mode_log_probs``, a joint over the ``M`` configurations of parents of sizes
    ``parent_sizes`` (row-major, the first parent slowest). Marginalised over ``c`` it is the
    inherited :class:`MixtureGaussian`, so that class's read-outs (density, moments, entropies)
    are of the belief over ``x`` alone. Its constructors and reductions would return a belief
    without a mode table and are refused: build one with :meth:`from_banks` or
    :meth:`independent`, reduce one with :func:`reduce_mode_mixture`, and take the belief over
    ``x`` alone explicitly with :attr:`mixture`.

    A configuration's joint belief is ``q(c) = Σ_z q(z) q(c | z)`` and its density
    ``p(c, x) = Σ_z q(z) q(c | z) q(x | z)``
    (:func:`~hybrid_aif.inference.mode_mixture.mode_joint_log_probs`,
    :func:`~hybrid_aif.inference.mode_mixture.configuration_moments`).
    """

    #: Each component's mode table ``log q(c | z)``, ``(..., K, M)``, normalised over the last
    #: axis; a zero entry is ``-inf``.
    mode_log_probs: Array
    #: The parents' sizes, in the order the configurations are laid out; ``M`` is their product.
    parent_sizes: tuple[int, ...] = eqx.field(static=True)

    def __check_init__(self):
        m = math.prod(self.parent_sizes)
        if self.mode_log_probs.shape[-1] != m:
            raise ValueError(
                f"ModeMixtureGaussian: a mode table over parents of sizes {self.parent_sizes} has "
                f"{m} entries, got {self.mode_log_probs.shape[-1]}"
            )
        if self.mode_log_probs.shape[-2] != self.log_weights.shape[-1]:
            raise ValueError(
                f"ModeMixtureGaussian: {self.log_weights.shape[-1]} components but "
                f"{self.mode_log_probs.shape[-2]} mode tables"
            )

    @property
    def num_configurations(self) -> int:
        """``M``, the number of the parents' joint configurations."""
        return math.prod(self.parent_sizes)

    @property
    def mixture(self) -> MixtureGaussian:
        """The belief over ``x`` alone, ``Σ_z q(z) q(x | z)``, as a plain mixture."""
        return MixtureGaussian(log_weights=self.log_weights, means=self.means, chols=self.chols)

    @classmethod
    def from_gaussian(cls, g: Gaussian) -> "ModeMixtureGaussian":
        """Refused: a Gaussian carries no mode table (:meth:`independent` gives it one)."""
        raise TypeError(
            "ModeMixtureGaussian.from_gaussian: a Gaussian carries no mode table; use "
            "ModeMixtureGaussian.independent with the parents' joint mode belief"
        )

    def reduce(self, k: int, aux=None):
        """Refused: the inherited reduction would drop the mode table
        (:func:`reduce_mode_mixture` keeps it)."""
        raise TypeError(
            "ModeMixtureGaussian.reduce would drop the mode table; use reduce_mode_mixture, or "
            "reduce the belief over x alone as .mixture.reduce(k)"
        )

    def reduce_mode_aligned(self, k: int, num_modes: int, aux=None):
        """Refused: the inherited reduction would drop the mode table
        (:func:`reduce_mode_mixture` keeps it)."""
        raise TypeError(
            "ModeMixtureGaussian.reduce_mode_aligned would drop the mode table; use "
            "reduce_mode_mixture, or reduce the belief over x alone through .mixture"
        )

    @classmethod
    def from_banks(cls, m: MixtureGaussian, parent_sizes: tuple[int, ...]) -> "ModeMixtureGaussian":
        """A mixture in mode-owned banks (slot ``k`` belonging to configuration ``k // (K / M)``)
        as the belief whose component ``k`` has the one-hot table at that configuration.
        ``K`` must be a multiple of ``M``. Batch axes broadcast through."""
        sizes = tuple(int(s) for s in parent_sizes)
        n_conf = math.prod(sizes)
        k = m.num_components
        if k % n_conf:
            raise ValueError(
                f"ModeMixtureGaussian.from_banks: {k} components cannot hold {n_conf} mode-owned "
                "banks; the component count must be a multiple of the configuration count"
            )
        bank = np.arange(k) // (k // n_conf)
        one_hot = bank[:, None] == np.arange(n_conf)[None, :]
        table = jnp.where(one_hot, 0.0, -jnp.inf).astype(m.means.dtype)
        return cls(
            log_weights=m.log_weights,
            means=m.means,
            chols=m.chols,
            mode_log_probs=jnp.broadcast_to(table, m.batch_shape + (k, n_conf)),
            parent_sizes=sizes,
        )

    @classmethod
    def independent(
        cls,
        q: Gaussian | MixtureGaussian,
        mode_log_probs: Array,
        parent_sizes: tuple[int, ...],
    ) -> "ModeMixtureGaussian":
        """A belief over ``x`` independent of the modes, with the joint mode belief
        ``mode_log_probs`` ``(..., M)``: the same components, each with the table ``q(c)``. A
        :class:`Gaussian` is the one-component mixture. ``mode_log_probs`` is normalised here."""
        m = MixtureGaussian.from_gaussian(q) if isinstance(q, Gaussian) else q
        sizes = tuple(int(s) for s in parent_sizes)
        n_conf = math.prod(sizes)
        log_q = jnp.asarray(mode_log_probs, m.means.dtype)
        if log_q.shape[-1] != n_conf:
            raise ValueError(
                f"ModeMixtureGaussian.independent: a mode belief over parents of sizes {sizes} has "
                f"{n_conf} entries, got {log_q.shape[-1]}"
            )
        log_q = jax.nn.log_softmax(log_q, axis=-1)
        batch = jnp.broadcast_shapes(m.batch_shape, log_q.shape[:-1])
        k = m.num_components
        return cls(
            log_weights=jnp.broadcast_to(m.log_weights, batch + (k,)),
            means=jnp.broadcast_to(m.means, batch + (k, m.dim)),
            chols=jnp.broadcast_to(m.chols, batch + (k, m.dim, m.dim)),
            mode_log_probs=jnp.broadcast_to(log_q[..., None, :], batch + (k, n_conf)),
            parent_sizes=sizes,
        )

    def to_banks(self) -> MixtureGaussian:
        """The belief as a mixture in mode-owned banks, where that is lossless: every live
        component's table one-hot, ``K`` a multiple of ``M``, and at most ``K / M`` live
        components at each configuration. Bank ``c`` (slots ``c · K/M`` onwards) holds the live
        components of configuration ``c`` in slot order, then dead slots (``-inf`` log-weight,
        the heaviest component's moments). A ``K`` that is not a multiple of ``M`` raises a
        ``ValueError``; a table that is not one-hot, or a configuration with more live components
        than its slots, raises at run time (:func:`equinox.error_if`, under ``jit`` too). Batch
        axes broadcast through."""
        k, n_conf = self.num_components, self.num_configurations
        if k % n_conf:
            raise ValueError(
                f"ModeMixtureGaussian.to_banks: {k} components cannot hold {n_conf} mode-owned "
                "banks; the component count must be a multiple of the configuration count"
            )
        core = partial(_to_banks, per_bank=k // n_conf)
        for _ in self.batch_shape:
            core = jax.vmap(core)
        lw, means, chols = core(self.log_weights, self.means, self.chols, self.mode_log_probs)
        return MixtureGaussian(log_weights=lw, means=means, chols=chols)


def _to_banks(log_w: Array, means: Array, chols: Array, log_table: Array, per_bank: int):
    """:meth:`ModeMixtureGaussian.to_banks` for one belief."""
    k, n_conf = log_table.shape
    live = ~jnp.isneginf(log_w)
    one_hot = jnp.sum(jnp.isfinite(log_table), axis=-1) == 1
    config = jnp.argmax(log_table, axis=-1)
    at = (config[:, None] == jnp.arange(n_conf)[None, :]) & live[:, None]  # (K, M)
    rank = jnp.take_along_axis(jnp.cumsum(at, axis=0), config[:, None], axis=1)[:, 0] - 1
    lossy = jnp.any(live & ~one_hot) | jnp.any(live & (rank >= per_bank))
    log_w = eqx.error_if(
        log_w,
        lossy,
        "ModeMixtureGaussian.to_banks: the belief has a live component whose mode table is not "
        "one-hot, or a configuration with more live components than its K/M slots",
    )
    target = jnp.where(live, config * per_bank + rank, k)  # k: out of range, dropped
    base = jnp.argmax(log_w)
    out_lw = jnp.full((k,), -jnp.inf, log_w.dtype).at[target].set(log_w, mode="drop")
    out_means = jnp.broadcast_to(means[base], means.shape).at[target].set(means, mode="drop")
    out_chols = jnp.broadcast_to(chols[base], chols.shape).at[target].set(chols, mode="drop")
    return out_lw, out_means, out_chols


# ------------------------------------------------------------------------------- reduction


def _xlogx(a: Array) -> Array:
    """``a log a``, zero at zero with a zero (not NaN) gradient there."""
    pos = a > 0
    return jnp.where(pos, a * jnp.log(jnp.where(pos, a, 1.0)), 0.0)


def _log_of(p: Array) -> Array:
    """``log p``, ``-inf`` at zero with a zero (not NaN) gradient there."""
    pos = p > 0
    return jnp.where(pos, jnp.log(jnp.where(pos, p, 1.0)), -jnp.inf)


def _table_merge_cost(lw_i: Array, lw_j: Array, t_i: Array, t_j: Array) -> Array:
    """``w_i KL(t_i ‖ t*) + w_j KL(t_j ‖ t*)``, ``t* = (w_i t_i + w_j t_j) / (w_i + w_j)``: the
    mass-weighted divergence of two mode tables (probabilities, last axis) from the table their
    merge holds. In mass form, with ``a = w_i t_i`` and ``b = w_j t_j``,
    ``Σ_c [a log a + b log b − (a + b) log(a + b)] − [w_i log w_i + w_j log w_j − (w_i + w_j)
    log(w_i + w_j)]``, clamped at zero against rounding. Homogeneous of degree one in the
    weights; zero for equal tables and for a dead side."""
    w_i, w_j = jnp.exp(lw_i), jnp.exp(lw_j)
    a = w_i[..., None] * t_i
    b = w_j[..., None] * t_j
    spread = jnp.sum(_xlogx(a) + _xlogx(b) - _xlogx(a + b), axis=-1)
    mass = _xlogx(w_i) + _xlogx(w_j) - _xlogx(w_i + w_j)
    return jnp.maximum(spread - mass, 0.0)


#: floats per pair :func:`_table_merge_cost` holds at once, per table entry
_TABLE_COST_WIDTH = 4


def _log_normalise(log_w: Array) -> Array:
    """``log_softmax``, ``-inf`` throughout when every entry is (a dead belief)."""
    dead = jnp.all(jnp.isneginf(log_w))
    return jnp.where(dead, -jnp.inf, jax.nn.log_softmax(jnp.where(dead, 0.0, log_w)))


def _by_configuration(a: Array, n_conf: int) -> Array:
    """A grown array, slot ``s`` of configuration ``s % M`` (component-major), as ``(M, n / M,
    ...)``."""
    per = a.shape[0] // n_conf
    return jnp.swapaxes(a.reshape((per, n_conf) + a.shape[1:]), 0, 1)


def _component_major(a: Array) -> Array:
    """The inverse of :func:`_by_configuration`."""
    return jnp.swapaxes(a, 0, 1).reshape((a.shape[0] * a.shape[1],) + a.shape[2:])


def _compact(log_w, means, chols, table, n_conf: int, keep: int):
    """:func:`compact_mode_mixture` for one belief, ``table`` in probabilities."""
    lw = _by_configuration(_log_normalise(log_w), n_conf)  # (M, n_g)
    n_g = lw.shape[1]
    ranked_lw, ranked = lax.top_k(lw, n_g)  # stable: ties by slot order
    dropped = jnp.sum(jnp.exp(ranked_lw[:, keep:]))
    top = ranked[:, :keep]

    def take(a):
        g = _by_configuration(a, n_conf)
        idx = top.reshape(top.shape + (1,) * (g.ndim - 2))
        return _component_major(jnp.take_along_axis(g, idx, axis=1))

    return (
        _component_major(ranked_lw[:, :keep]),
        take(means),
        take(chols),
        take(table),
        dropped,
    )


def _pad_dead(log_w, means, chols, table, k: int):
    """Pad to ``k`` slots with dead ones (``-inf`` log-weight, slot 0's moments and table)."""
    extra = k - log_w.shape[0]

    def rep(a):
        return jnp.concatenate([a, jnp.repeat(a[:1], extra, axis=0)], axis=0)

    lw = jnp.concatenate([log_w, jnp.full((extra,), -jnp.inf, log_w.dtype)])
    return lw, rep(means), rep(chols), rep(table)


def _reduce(log_w, means, chols, table, n_conf: int, k: int, per_conf: int, keep):
    """:func:`reduce_mode_mixture` for one belief, ``table`` in probabilities."""
    dropped = jnp.zeros((), log_w.dtype)
    n_g = log_w.shape[0] // n_conf
    if keep is not None and keep < n_g:
        log_w, means, chols, table, dropped = _compact(log_w, means, chols, table, n_conf, keep)
        n_g = keep
    s = min(per_conf, n_g)
    # stage one: Runnalls within each configuration's group, the tables riding along
    log_w, means, chols, table = _mode_aligned_reduce(
        log_w, means, chols, k=n_conf * s, num_modes=n_conf, aux=table
    )
    n = n_conf * s
    if n > k:  # stage two: Runnalls across configurations under the joint cost
        lw, means, covs, table = _runnalls_merge(
            log_w,
            means,
            chols,
            k,
            aux=table,
            extra_cost=_table_merge_cost,
            extra_width=_TABLE_COST_WIDTH * n_conf,
        )
        log_w, chols = _log_normalise(lw), jnp.linalg.cholesky(covs)
    elif n < k:
        log_w, means, chols, table = _pad_dead(log_w, means, chols, table, k)
    return log_w, means, chols, table, dropped


def _apply(core, q: ModeMixtureGaussian):
    """``core`` on the belief's arrays, the table in probabilities: directly when unbatched,
    else vmapped over the flattened batch axes."""
    k, d, m = q.num_components, q.dim, q.num_configurations
    arrays = (q.log_weights, q.means, q.chols, jnp.exp(q.mode_log_probs))
    if not q.batch_shape:
        return core(*arrays)
    b = math.prod(q.batch_shape)
    shapes = ((k,), (k, d), (k, d, d), (k, m))
    return jax.vmap(core)(*(a.reshape((b,) + s) for a, s in zip(arrays, shapes, strict=True)))


def _rebuild(q: ModeMixtureGaussian, out, batch: tuple[int, ...]) -> ModeMixtureGaussian:
    log_w, means, chols, table = out
    k = log_w.shape[-1]
    return ModeMixtureGaussian(
        log_weights=log_w.reshape(batch + (k,)),
        means=means.reshape(batch + (k, q.dim)),
        chols=chols.reshape(batch + (k, q.dim, q.dim)),
        mode_log_probs=_log_of(table).reshape(batch + (k, q.num_configurations)),
        parent_sizes=q.parent_sizes,
    )


def _check_grown(q: ModeMixtureGaussian, name: str) -> int:
    n, n_conf = q.num_components, q.num_configurations
    if n % n_conf:
        raise ValueError(
            f"{name}: a grown belief holds a whole number of candidates per configuration; "
            f"{n} components over {n_conf} configurations"
        )
    return n // n_conf


def compact_mode_mixture(
    grown: ModeMixtureGaussian, keep: int
) -> tuple[ModeMixtureGaussian, Array]:
    """Keep the ``keep`` heaviest of each configuration's candidates in a grown belief.

    ``grown`` is laid out as the grows of :mod:`hybrid_aif.inference.mode_mixture` leave it,
    component-major: slot ``s`` is a candidate of configuration ``s % M``, ``n / M`` candidates
    per configuration. The ``keep`` heaviest of each configuration (ties by slot order) are kept
    in the same layout, ``M · keep`` slots, at their weights normalised over the whole belief;
    the rest are dropped. Returns ``(compacted, dropped)``, ``dropped`` ``(...)`` the normalised
    mass of the dropped candidates: zero exactly when only dead ones are dropped, the compacted
    belief then the grown one. A ``keep`` of ``n / M`` or more keeps everything. Batch axes
    broadcast through.
    """
    n_g = _check_grown(grown, "compact_mode_mixture")
    if not keep >= 1:
        raise ValueError(f"compact_mode_mixture: keep must be >= 1, got {keep}")
    if keep >= n_g:
        return grown, jnp.zeros(grown.batch_shape, grown.log_weights.dtype)
    core = partial(_compact, n_conf=grown.num_configurations, keep=keep)
    *out, dropped = _apply(core, grown)
    return _rebuild(grown, out, grown.batch_shape), dropped.reshape(grown.batch_shape)


def reduce_mode_mixture(
    grown: ModeMixtureGaussian,
    k: int,
    per_configuration: int | None = None,
    keep: int | None = None,
) -> tuple[ModeMixtureGaussian, Array]:
    """Reduce a grown belief to ``k`` components in two stages.

    ``grown`` is laid out as :func:`compact_mode_mixture` takes it (slot ``s`` a candidate of
    configuration ``s % M``), each candidate's mode table one-hot at its configuration, as the
    grows of :mod:`hybrid_aif.inference.mode_mixture` leave it.

    - With ``keep``, each configuration first keeps its ``keep`` heaviest candidates
      (:func:`compact_mode_mixture`).
    - Stage one reduces each configuration's candidates to ``s = per_configuration`` by Runnalls
      within the configuration, keeping each configuration's mass, mean and covariance
      (:meth:`MixtureGaussian.reduce_mode_aligned`); the tables ride along.
    - Stage two, when the ``M · s`` survivors exceed ``k``, merges across configurations down to
      ``k`` by Runnalls under the joint cost: Runnalls' cost on ``x`` plus the mass-weighted
      divergence of the two mode tables from the table of their merge,
      ``w_i KL(t_i ‖ t*) + w_j KL(t_j ‖ t*)``, a merged component holding the weight-average
      table ``t*``. Fewer survivors than ``k`` are padded with dead slots.

    ``per_configuration`` defaults to ``max(1, ceil(k / M))``, no surplus: with ``k`` a multiple
    of ``M`` stage two has nothing to do and the result is the mode-aligned reduction of D2
    (``docs/design/mixture-filtering.md``), slot for slot, configuration ``c`` holding slots
    ``c · k/M`` onwards. The whole belief's mass, mean and covariance are kept by every stage
    but the compaction. Returns ``(reduced, dropped)``, ``dropped`` the compaction's dropped
    mass (zero without ``keep``). Log-weights normalised. Batch axes broadcast through; the
    initial merge costs are built a block of source components at a time
    (:func:`~hybrid_aif.distributions.mixture._initial_pair_costs`).
    """
    _check_grown(grown, "reduce_mode_mixture")
    n_conf = grown.num_configurations
    if not 1 <= k:
        raise ValueError(f"reduce_mode_mixture: need k >= 1, got {k}")
    s = max(1, -(-k // n_conf)) if per_configuration is None else per_configuration
    if s < 1:
        raise ValueError(f"reduce_mode_mixture: per_configuration must be >= 1, got {s}")
    if keep is not None and keep < 1:
        raise ValueError(f"reduce_mode_mixture: keep must be >= 1, got {keep}")
    core = partial(_reduce, n_conf=n_conf, k=k, per_conf=s, keep=keep)
    *out, dropped = _apply(core, grown)
    return _rebuild(grown, out, grown.batch_shape), dropped.reshape(grown.batch_shape)
