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
    _merge_moments,
    _merge_ratio,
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

    ``banked_parents`` records what is known statically about the tables: on the first
    ``banked_parents`` parents (``G`` configurations) the belief lies in banks, every component's
    table one-hot on them and no configuration of theirs holding mass in more than ``K / G``
    components. The library's grows and its reductions without surplus leave it set; a belief
    whose layout is not known (:meth:`independent`, one built by hand) has ``0``. The updates read
    it to size their reductions (``docs/design/mixture-filtering.md`` D2), and a reduction that
    finds it untrue folds the excess instead of dropping it and reports the mass it folded.
    """

    #: Each component's mode table ``log q(c | z)``, ``(..., K, M)``, normalised over the last
    #: axis; a zero entry is ``-inf``.
    mode_log_probs: Array
    #: The parents' sizes, in the order the configurations are laid out; ``M`` is their product.
    parent_sizes: tuple[int, ...] = eqx.field(static=True)
    #: How many leading parents the belief is known to lie in banks over (see above); ``0`` when
    #: nothing is known.
    banked_parents: int = eqx.field(static=True, default=0)

    def __check_init__(self):
        if not 0 <= self.banked_parents <= len(self.parent_sizes):
            raise ValueError(
                f"ModeMixtureGaussian: banked_parents must be between 0 and "
                f"{len(self.parent_sizes)}, got {self.banked_parents}"
            )
        groups = math.prod(self.parent_sizes[: self.banked_parents])
        if self.banked_parents and self.log_weights.shape[-1] % groups:
            raise ValueError(
                f"ModeMixtureGaussian: banks over the first {self.banked_parents} parent(s) hold "
                f"{groups} configurations, which {self.log_weights.shape[-1]} components cannot "
                "share equally; banked_parents must be 0 here"
            )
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
        as the belief whose component ``k`` has the one-hot table at that configuration, banked
        over every parent.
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
            banked_parents=len(sizes),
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


def _compact(log_w, means, chols, table, n_conf: int, keep: int, aux=None):
    """:func:`compact_mode_mixture` for one belief, ``table`` in probabilities; ``n_conf`` is
    the number of groups the candidates are laid out over, and ``aux`` rides along."""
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
        jax.tree.map(take, aux),
    )


def _pad_dead(log_w, means, chols, table, k: int, n_groups: int, aux=None):
    """Pad to ``k`` slots with dead ones (``-inf`` log-weight). With the ``n`` slots in
    ``n_groups`` contiguous blocks and ``k`` a multiple of ``n_groups``, each block is padded to
    ``k / n_groups`` slots with its first slot's moments and table, so block ``g`` stays at slots
    ``g · k / n_groups`` onwards; otherwise the dead slots follow, with slot 0's."""
    n = log_w.shape[0]
    if k % n_groups == 0 and n % n_groups == 0:
        per_in, per_out = n // n_groups, k // n_groups
        slots = np.arange(n).reshape(n_groups, per_in)
        order = np.concatenate(
            [slots, np.repeat(slots[:, :1], per_out - per_in, axis=1)], axis=1
        ).reshape(-1)
        dead = np.zeros((n_groups, per_out), bool)
        dead[:, per_in:] = True
        dead = dead.reshape(-1)
    else:
        order = np.concatenate([np.arange(n), np.zeros(k - n, int)])
        dead = np.arange(k) >= n

    def take(a):
        return a[order]

    lw = jnp.where(dead, -jnp.inf, log_w[order])
    return lw, take(means), take(chols), take(table), jax.tree.map(take, aux)


def _collapse_tail(log_w, means, chols, table, aux):
    """The candidates of one group past its live capacity as one candidate of their total mass,
    mean and covariance (not factorised), holding their weight-average table and ``aux`` (all
    dead: a dead candidate at the first one's moments)."""
    peak = jnp.max(log_w)
    dead = jnp.isneginf(peak)
    shift = jnp.where(dead, 0.0, peak)
    total = jnp.sum(jnp.exp(log_w - shift))
    mass = jnp.where(dead, -jnp.inf, shift + jnp.log(jnp.where(dead, 1.0, total)))
    r = jnp.where(dead, 0.0, jnp.exp(log_w - jnp.where(dead, 0.0, mass)))  # (n,)
    mean = jnp.einsum("n,nd->d", r, means)
    dev = means - mean
    cov = jnp.einsum("n,nik,njk->ij", r, chols, chols) + jnp.einsum("n,ni,nj->ij", r, dev, dev)
    cov = jnp.where(dead, chols[0] @ chols[0].T, cov)
    mean = jnp.where(dead, means[0], mean)

    def avg(a):
        return jnp.where(dead, a[0], jnp.tensordot(r, a, axes=1))

    return mass, mean, cov, avg(table), jax.tree.map(avg, aux)


def _fold_extra(head, extra):
    """Merge the one ``extra`` candidate (its covariance not factorised) into the live ``head``
    candidate whose own metric puts its mean nearest the extra's (the Mahalanobis distance under
    the head candidate's covariance), the merged slot holding the pair's moments and
    weight-average table and ``aux``; a dead ``extra`` leaves ``head`` as it is. Arrays as
    :func:`_group_in_order` holds them."""
    lw, means, chols, table, aux = head
    lw_e, mu_e, cov_e, t_e, aux_e = extra
    z = jax.scipy.linalg.solve_triangular(chols, (mu_e - means)[..., None], lower=True)
    j = jnp.argmin(jnp.where(jnp.isneginf(lw), jnp.inf, jnp.sum(z[..., 0] ** 2, axis=-1)))
    lw_m, mu_m, cov_m = _merge_moments(lw[j], lw_e, means[j], mu_e, chols[j] @ chols[j].T, cov_e)
    r = _merge_ratio(lw[j], lw_e)
    at = (jnp.arange(lw.shape[0]) == j) & ~jnp.isneginf(lw_e)

    def put(a, merged):
        return jnp.where(at.reshape((-1,) + (1,) * (a.ndim - 1)), merged[None], a)

    def blend(a, b):
        return put(a, r * a[j] + (1.0 - r) * b)

    return (
        put(lw, lw_m),
        put(means, mu_m),
        put(chols, jnp.linalg.cholesky(cov_m)),
        blend(table, t_e),
        jax.tree.map(blend, aux, aux_e),
    )


def _group_in_order(log_w, means, chols, table, aux, s: int, cap: int, parallel: int):
    """Stage one of the in-order reduction for one group of candidates (slot order): its live
    candidates first in slot order, then its dead ones; the first ``cap`` kept, the rest
    collapsed into one candidate (:func:`_collapse_tail`) and folded into one of them
    (:func:`_fold_extra`); then, when ``cap`` exceeds ``s``, Runnalls down to ``s``, the
    survivors in slot order. Log-weights in the input gauge; the sixth value is the mass folded
    (zero when every candidate past ``cap`` is dead)."""
    order = jnp.argsort(jnp.isneginf(log_w), stable=True)
    arrays = jax.tree.map(lambda a: a[order], (log_w, means, chols, table, aux))
    folded = jnp.zeros((), log_w.dtype)
    if log_w.shape[0] > cap:
        head = jax.tree.map(lambda a: a[:cap], arrays)
        tail = _collapse_tail(*jax.tree.map(lambda a: a[cap:], arrays))
        folded = jnp.exp(tail[0])
        arrays = _fold_extra(head, tail)
    log_w, means, chols, table, aux = arrays
    if log_w.shape[0] == s:
        return log_w, means, chols, table, aux, folded
    lw, means, covs, (table, aux) = _runnalls_merge(
        log_w, means, chols, s, aux=(table, aux), parallel=parallel, slot_order=True
    )
    return lw, means, jnp.linalg.cholesky(covs), table, aux, folded


def _in_order(log_w, means, chols, table, aux, n_groups: int, s: int, cap: int):
    """Stage one by :func:`_group_in_order` in every group, vmapped over the groups; the groups
    in contiguous blocks, log-weights normalised over the whole belief. The sixth value is the
    total mass folded (the input's log-weights normalised)."""
    g = lambda a: _by_configuration(a, n_groups)  # noqa: E731
    lw, means, chols, table, aux, folded = jax.vmap(
        partial(_group_in_order, s=s, cap=cap, parallel=n_groups)
    )(g(log_w), g(means), g(chols), g(table), jax.tree.map(g, aux))
    flat = lambda a: a.reshape((n_groups * s,) + a.shape[2:])  # noqa: E731
    return (
        _log_normalise(flat(lw)),
        flat(means),
        flat(chols),
        flat(table),
        jax.tree.map(flat, aux),
        jnp.sum(folded),
    )


def _reduce(
    log_w,
    means,
    chols,
    table,
    aux,
    n_groups: int,
    k: int,
    per_group: int,
    keep,
    in_order=False,
    live_cap=None,
):
    """:func:`reduce_mode_mixture` for one belief, ``table`` in probabilities, the candidates in
    ``n_groups`` groups (slot ``s`` of group ``s % n_groups``); ``aux`` rides along."""
    n_conf = table.shape[-1]
    dropped = jnp.zeros((), log_w.dtype)
    n_g = log_w.shape[0] // n_groups
    if keep is not None and keep < n_g:
        log_w, means, chols, table, dropped, aux = _compact(
            log_w, means, chols, table, n_groups, keep, aux
        )
        n_g = keep
    s = min(per_group, n_g)
    # stage one: within each group, the tables riding along
    args = (log_w, means, chols, table, aux)
    if not in_order:
        if aux is None:
            log_w, means, chols, table = _mode_aligned_reduce(
                log_w, means, chols, k=n_groups * s, num_modes=n_groups, aux=table
            )
        else:
            log_w, means, chols, (table, aux) = _mode_aligned_reduce(
                log_w, means, chols, k=n_groups * s, num_modes=n_groups, aux=(table, aux)
            )
    else:
        cap = n_g if live_cap is None else max(s, min(live_cap, n_g))
        log_w, means, chols, table, aux, folded = _in_order(*args, n_groups, s, cap)
        dropped = dropped + folded
    n = n_groups * s
    if n > k:  # stage two: Runnalls across groups under the joint cost
        if aux is None:
            lw, means, covs, table = _runnalls_merge(
                log_w,
                means,
                chols,
                k,
                aux=table,
                extra_cost=_table_merge_cost,
                extra_width=_TABLE_COST_WIDTH * n_conf,
            )
        else:
            lw, means, covs, (table, aux) = _runnalls_merge(
                log_w,
                means,
                chols,
                k,
                aux=(table, aux),
                extra_cost=lambda lw_i, lw_j, a_i, a_j: _table_merge_cost(
                    lw_i, lw_j, a_i[0], a_j[0]
                ),
                extra_width=_TABLE_COST_WIDTH * n_conf,
            )
        log_w, chols = _log_normalise(lw), jnp.linalg.cholesky(covs)
    elif n < k:
        log_w, means, chols, table, aux = _pad_dead(log_w, means, chols, table, k, n_groups, aux)
    return log_w, means, chols, table, dropped, aux


def _apply(core, q: ModeMixtureGaussian, aux=None):
    """``core`` on the belief's arrays, the table in probabilities, and ``aux`` (each leaf with
    the component axis after the batch axes): directly when unbatched, else vmapped over the
    flattened batch axes."""
    k, d, m = q.num_components, q.dim, q.num_configurations
    arrays = (q.log_weights, q.means, q.chols, jnp.exp(q.mode_log_probs))
    if not q.batch_shape:
        return core(*arrays, aux)
    nb = len(q.batch_shape)
    b = math.prod(q.batch_shape)
    shapes = ((k,), (k, d), (k, d, d), (k, m))
    flat = jax.tree.map(lambda a: a.reshape((b,) + a.shape[nb:]), aux)
    return jax.vmap(core)(*(a.reshape((b,) + s) for a, s in zip(arrays, shapes, strict=True)), flat)


def _rebuild(
    q: ModeMixtureGaussian, out, batch: tuple[int, ...], banked: int | None = None
) -> ModeMixtureGaussian:
    log_w, means, chols, table = out
    k = log_w.shape[-1]
    return ModeMixtureGaussian(
        log_weights=log_w.reshape(batch + (k,)),
        means=means.reshape(batch + (k, q.dim)),
        chols=chols.reshape(batch + (k, q.dim, q.dim)),
        mode_log_probs=_log_of(table).reshape(batch + (k, q.num_configurations)),
        parent_sizes=q.parent_sizes,
        banked_parents=q.banked_parents if banked is None else banked,
    )


def _unbatch_aux(aux, batch: tuple[int, ...]):
    """``aux`` from the flattened batch axis back to ``batch``."""
    if not batch:
        return aux
    return jax.tree.map(lambda a: a.reshape(batch + a.shape[1:]), aux)


def _num_groups(q: ModeMixtureGaussian, group_parents: int | None, name: str) -> int:
    """The number of candidate groups: the configurations of the first ``group_parents`` parents
    (all of them by default)."""
    if group_parents is None:
        return q.num_configurations
    if not 0 <= group_parents <= len(q.parent_sizes):
        raise ValueError(
            f"{name}: group_parents must be between 0 and {len(q.parent_sizes)}, got "
            f"{group_parents}"
        )
    return math.prod(q.parent_sizes[:group_parents])


def _check_grown(q: ModeMixtureGaussian, name: str, n_groups: int | None = None) -> int:
    n = q.num_components
    n_conf = q.num_configurations if n_groups is None else n_groups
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

    def core(log_w, means, chols, table, aux):
        return _compact(log_w, means, chols, table, grown.num_configurations, keep)[:5]

    *out, dropped = _apply(core, grown)
    return _rebuild(grown, out, grown.batch_shape), dropped.reshape(grown.batch_shape)


def reduce_mode_mixture(
    grown: ModeMixtureGaussian,
    k: int,
    per_configuration: int | None = None,
    keep: int | None = None,
    *,
    group_parents: int | None = None,
    aux=None,
    in_order: bool = False,
    live_cap: int | None = None,
    grow_layout: bool = False,
):
    """Reduce a grown belief to ``k`` components in two stages.

    ``grown`` is laid out as :func:`compact_mode_mixture` takes it (slot ``s`` a candidate of
    configuration ``s % M``), each candidate's mode table one-hot at its configuration, as the
    grows of :mod:`hybrid_aif.inference.mode_mixture` leave it. With ``group_parents`` the
    candidates are grouped by the configuration of the first ``group_parents`` parents alone
    (``G`` groups, slot ``s`` a candidate of group ``s % G``, its table one-hot on those parents
    and any table over the rest); by default every parent groups (``G = M``).

    - With ``keep``, each group first keeps its ``keep`` heaviest candidates
      (:func:`compact_mode_mixture`).
    - Stage one reduces each group's candidates to ``s = per_configuration`` by Runnalls within
      the group, keeping each group's mass, mean and covariance
      (:meth:`MixtureGaussian.reduce_mode_aligned`); the tables ride along, a merged component
      holding its members' weight-average table. Its slots are then in descending weight within
      each group. With ``in_order`` stage one takes one path in every case: each group's live
      candidates are put first in slot order, then its dead ones (whatever their weights); the
      first ``live_cap`` are kept (all by default); the rest are moment-matched into one candidate
      holding their mass, mean, covariance and weight-average table and merged into the live kept
      candidate whose own metric puts its mean nearest (nothing changes when they are all dead);
      when
      ``live_cap`` exceeds ``s``, Runnalls then merges within the group down to ``s``, the
      survivors in slot order. So when a group's live candidates fit its ``s`` slots nothing
      merges and they keep their slot order, dead slots after them, with no merge computed
      unless ``live_cap`` exceeds ``s``; when they fit ``live_cap`` the merges are Runnalls' on
      the live candidates (the dead ones merged first, each at no change to the moments).
    - Stage two, when the ``G · s`` survivors exceed ``k``, merges across groups down to ``k`` by
      Runnalls under the joint cost: Runnalls' cost on ``x`` plus the mass-weighted divergence of
      the two mode tables from the table of their merge, ``w_i KL(t_i ‖ t*) + w_j KL(t_j ‖
      t*)``, a merged component holding the weight-average table ``t*``. Fewer survivors than
      ``k`` are padded with dead slots, within each group when ``k`` is a multiple of ``G``.

    ``per_configuration`` defaults to ``max(1, ceil(k / G))``, no surplus: with ``k`` a multiple
    of ``G`` stage two has nothing to do and the result is the mode-aligned reduction of D2
    (``docs/design/mixture-filtering.md``), slot for slot, group ``g`` holding slots ``g · k/G``
    onwards. The whole belief's mass, mean and covariance are kept by every stage but the
    compaction. ``aux`` is a per-component side statistic (a pytree of arrays, each with the
    component axis after the batch axes) merged by the assignment that merges the moments, as
    :meth:`MixtureGaussian.reduce` takes it; it never steers a merge. Returns ``(reduced,
    set_aside)``, or ``(reduced, set_aside, aux)`` with ``aux``, ``set_aside`` the normalised
    mass the reduction handled outside its Runnalls merges: dropped by the compaction (``keep``)
    or folded past ``live_cap``; zero without either. The result records banks over the grouping
    parents (``banked_parents``) only when four things hold: the caller vouches with
    ``grow_layout`` that slot ``s`` is a candidate of group ``s % G`` (a layout the function cannot
    verify; the grows of :mod:`hybrid_aif.inference.mode_mixture` leave it), the input records
    banks over at least the grouping parents, stage two does not run, and ``k`` is a multiple of
    ``G`` (each group then owns ``k / G`` slots); otherwise ``0``.
    Log-weights normalised. Batch axes broadcast through; the
    initial merge costs are built a block of source components at a time
    (:func:`~hybrid_aif.distributions.mixture._initial_pair_costs`).
    """
    n_groups = _num_groups(grown, group_parents, "reduce_mode_mixture")
    _check_grown(grown, "reduce_mode_mixture", n_groups)
    if not 1 <= k:
        raise ValueError(f"reduce_mode_mixture: need k >= 1, got {k}")
    s = max(1, -(-k // n_groups)) if per_configuration is None else per_configuration
    if s < 1:
        raise ValueError(f"reduce_mode_mixture: per_configuration must be >= 1, got {s}")
    if keep is not None and keep < 1:
        raise ValueError(f"reduce_mode_mixture: keep must be >= 1, got {keep}")
    core = partial(
        _reduce,
        n_groups=n_groups,
        k=k,
        per_group=s,
        keep=keep,
        in_order=in_order,
        live_cap=live_cap,
    )
    *out, dropped, out_aux = _apply(core, grown, aux)
    n_g = grown.num_components // n_groups
    if keep is not None:
        n_g = min(n_g, keep)
    stage_two = n_groups * min(s, n_g) > k
    group_count = len(grown.parent_sizes) if group_parents is None else group_parents
    banked = (
        group_count
        if grow_layout
        and grown.banked_parents >= group_count
        and not stage_two
        and k % n_groups == 0
        else 0
    )
    reduced = _rebuild(grown, out, grown.batch_shape, banked)
    dropped = dropped.reshape(grown.batch_shape)
    if aux is None:
        return reduced, dropped
    return reduced, dropped, _unbatch_aux(out_aux, grown.batch_shape)
