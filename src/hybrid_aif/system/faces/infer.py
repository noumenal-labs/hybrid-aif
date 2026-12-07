"""The inference faces of :class:`~hybrid_aif.system.System`: ``infer_states``, ``predict_beliefs``
and ``update_empirical_prior``."""

import math
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from hybrid_aif.distributions import Categorical, MixtureGaussian, MLPConditional
from hybrid_aif.distributions.mode_mixture import (
    ModeMixtureGaussian,
    _log_of,
    reduce_mode_mixture,
)
from hybrid_aif.dtypes import tree_float_dtype
from hybrid_aif.factors import LGObservation, TabularObservation
from hybrid_aif.inference import amortized as _amortized
from hybrid_aif.inference import emission as _emission
from hybrid_aif.inference import sample as _sample
from hybrid_aif.inference.detail import InferenceDetail
from hybrid_aif.inference.discrete import (
    LOG_ZERO,
    SUPPORT_FLOOR,
    _as_log_likelihood,
    _observed_log_likelihood,
    fpi_support,
    mean_field_free_energy,
)
from hybrid_aif.inference.linear_gaussian import condition
from hybrid_aif.inference.linearise import linear_model
from hybrid_aif.inference.mixture_filter import (
    _log_matmul,
    _per_mode,
    condition_mixture_components,
    condition_mixture_switching_components,
    switching_mode_message,
)
from hybrid_aif.inference.mode_mixture import (
    absorb_parent_beliefs,
    condition_mode_mixture_discrete,
    configuration_map,
    extend_mode_mixture,
    fit_mode_mixture,
    group_leading,
    grow_mode_mixture_switching,
    mode_joint_log_probs,
    mode_marginals,
    pair_log_weights,
    sum_out_parent,
)
from hybrid_aif.objectives import continuous as _continuous
from hybrid_aif.objectives import hybrid as _hybrid
from hybrid_aif.objectives.discrete import expected_states
from hybrid_aif.system import keyed, validation
from hybrid_aif.system.core import Belief, SystemParams


def _same_banks(u, p):
    """Two branches of a selection, mode-joint beliefs recording the lesser of their two
    ``banked_parents`` (the claim both support), so the branches share one form."""
    if not (isinstance(u, ModeMixtureGaussian) and isinstance(p, ModeMixtureGaussian)):
        return u, p
    n = min(u.banked_parents, p.banked_parents)

    def at(q):
        if q.banked_parents == n:
            return q
        return ModeMixtureGaussian(
            log_weights=q.log_weights,
            means=q.means,
            chols=q.chols,
            mode_log_probs=q.mode_log_probs,
            parent_sizes=q.parent_sizes,
            banked_parents=n,
        )

    return at(u), at(p)


def _present_select(present, updated: list, previous: list | None, log_ev):
    """Keep ``updated`` where a modality is present, ``previous`` where it is masked out.

    ``present`` is ``True`` (static: nothing to select, ``previous`` is ``None``) or a
    traced 0-d bool; a static ``False`` never reaches here (the caller skips the
    modality). Only the entries the update touched are selected; the masked-out
    modality's ``log_evidence`` reads 0.0.
    """
    if present is True:
        return updated, log_ev
    kept = [
        u if u is p else _hybrid.where_tree(present, *_same_banks(u, p))
        for u, p in zip(updated, previous, strict=True)
    ]
    return kept, jnp.where(present, log_ev, jnp.zeros_like(log_ev))


def _measurements(
    system,
    params: SystemParams,
    priors: tuple[Belief, ...],
    observations: tuple[Array | None, ...],
    externals: Mapping[str, Array] | None,
    masks: tuple[bool | Array, ...] | None,
    categorical: tuple[bool, ...],
) -> tuple[_amortized.Measurement, ...]:
    """The tick's recognition messages, from one :func:`~hybrid_aif.inference.amortized.
    analytic_recognize` pass over the entries in derived order (before any update).

    ``categorical[f]`` says whether state factor ``f`` is categorical; ``priors`` give each
    factor's width.
    """
    if not system.recognition:
        return ()
    s = len(categorical)
    kinds = tuple(
        _amortized.CATEGORICAL_KIND if cat else _amortized.GAUSSIAN_KIND for cat in categorical
    )
    widths = tuple(
        q.probs.shape[-1] if isinstance(q, Categorical) else q.mean().shape[-1] for q in priors[:s]
    )
    return _amortized.analytic_recognize(
        _amortized.analytic_order(system.recognition),
        params.recognition,
        observations,
        externals,
        masks,
        system.modality_names,
        system._facs[:s],
        kinds,
        widths,
    )


def _append_rows(sub_lls, sub_deps, sub_obs, sub_masks, exempt, rows, pos):
    """The tabular sweep's inputs extended by each categorical measurement as a one-row tensor
    over its factor (``pos`` maps a factor to its place in the sweep), support-exempt like an
    emission's scores: the row is a likelihood over the levels, not a probability of an event."""
    if not rows:
        return sub_lls, sub_deps, sub_obs, sub_masks, exempt
    n = len(sub_lls)
    masks = (True,) * n if sub_masks is None else tuple(sub_masks)
    return (
        (*sub_lls, *(r.row[None] for r in rows)),
        (*sub_deps, *((pos[r.factor],) for r in rows)),
        (*sub_obs, *(jnp.zeros((), jnp.int32) for _ in rows)),
        (*masks, *(r.present for r in rows)),
        (*exempt, *range(n, n + len(rows))),
    )


def _categorical_terms(rows, pre, final, pos, terms: list, log_z_by_name: dict) -> None:
    """Record each categorical measurement's ``- log Z + E_q[log m]`` (``terms``) and ``log Z``.

    ``log Z = log sum_k q_pre_k r_k`` reads the belief the sweep gives without the rows (``pre``),
    ``E_q[log m] = sum_k q_k log r_k`` the final belief; a measurement absent at the tick adds
    nothing.
    """
    for r in rows:
        log_z = _amortized.categorical_message_log_evidence(pre[pos[r.factor]].log_probs, r.row)
        term = -log_z + _amortized.categorical_message_expectation(final[r.factor].probs, r.row)
        if r.present is not True:
            log_z, term = (jnp.where(r.present, x, jnp.zeros_like(x)) for x in (log_z, term))
        terms.append(term)
        log_z_by_name[f"recognition:{r.variable}"] = log_z


def _neural_continuous(system, m: int, families, s: int) -> list[int]:
    """The continuous factors a neural modality reads; more than one is refused by name."""
    continuous = [
        g for g in system._engine_A_deps[m] if g < s and families[g] != _hybrid.CATEGORICAL
    ]
    if len(continuous) > 1:
        raise NotImplementedError(
            f"modality {system.modality_names[m]!r} is a neural likelihood over the continuous "
            f"factors {[system._facs[g] for g in continuous]}; a neural modality reads exactly "
            "one continuous factor, the rest of its parents being categorical (design: "
            "recognition-beside-analytic.md L1)"
        )
    return continuous


def _config_grid(sizes: tuple[int, ...]) -> Array:
    """The ``(M, len(sizes))`` int grid of mode configurations, row-major, ``M = prod(sizes)``."""
    total = math.prod(sizes)
    if not sizes:
        return jnp.zeros((1, 0), jnp.int32)
    return jnp.stack(jnp.unravel_index(jnp.arange(total), sizes), axis=-1).astype(jnp.int32)


def _belief_components(q) -> tuple[Array, Array]:
    """``(locs, chols)`` of a Gaussian or mixture belief, with a leading component axis."""
    if isinstance(q, MixtureGaussian):
        return q.means, q.chols
    return q.loc[None], q.chol[None]


def _observation_model(system, a, m: int, q, out, priors, families, s: int, present=True):
    """Modality ``m``'s observation model at the belief ``q`` over its factor, as
    ``(H, c, noise, axes)`` with leading ``(K, M)`` axes: ``K`` the belief's components (one for a
    Gaussian), ``M`` the mode configurations over the parents ``axes`` (one where there are none),
    row-major in ``axes`` order.

    A linear-Gaussian modality reads its declared arrays (a noise map at each component's mean;
    action nodes alone select their level), its noise a Cholesky factor. A neural one is
    linearised at each component's mean and, per configuration of its categorical state parents,
    at their one-hots; its action-node parents are held at the one-hot of their point prior's
    level (``priors[g]``). Its noise is a :class:`~hybrid_aif.inference.linear_gaussian.
    DiagonalNoise`, which :func:`~hybrid_aif.inference.linear_gaussian.condition` takes in state
    space. ``present`` is the modality's flag: an action node's prior need not be a point where
    the modality is absent.
    """
    mods, facs = system.modality_names, system._facs
    deps = system._engine_A_deps[m]
    locs, chols = _belief_components(q)
    k = locs.shape[0]
    mixture = isinstance(q, MixtureGaussian)

    def level_of(g: int, f: int):
        return _hybrid.prior_point_level(
            priors[g], system._sensed[g - s], mods[m], facs[f], mixture, present
        )

    if isinstance(a, MLPConditional):
        f = next(g for g in deps if g < s and families[g] != _hybrid.CATEGORICAL)
        axes = tuple(g for g in deps if g < s and g != f)
        node_vec = {
            g: jax.nn.one_hot(level_of(g, f), a.parent_dims[deps.index(g)]) for g in deps if g >= s
        }
        sizes = tuple(out[g].probs.shape[-1] for g in axes)
        grid = _config_grid(sizes)

        def at(loc, chol, cfg):
            parents = tuple(
                loc
                if g == f
                else jax.nn.one_hot(cfg[axes.index(g)], sizes[axes.index(g)])
                if g in axes
                else node_vec[g]
                for g in deps
            )
            return linear_model(a, loc, chol, parents, deps.index(f), a.propagation)

        H, c, R = jax.vmap(lambda loc, chol: jax.vmap(lambda cfg: at(loc, chol, cfg))(grid))(
            locs, chols
        )
        return H, c, R, axes
    f, obs_parents = deps[0], deps[1:]
    if (
        obs_parents
        and _hybrid.selects_by_nodes(a, families[f])
        and all(g >= s for g in obs_parents)
    ):
        a = _hybrid.select_observation(
            _continuous.lg_point(a), tuple(level_of(g, f) for g in obs_parents)
        )
        obs_parents = ()
    if obs_parents:
        n_modes = math.prod(out[g].probs.shape[-1] for g in obs_parents)
        Hm, cm, Rm = (
            _per_mode(a.H, n_modes, 2),
            _per_mode(a.c, n_modes, 1),
            _per_mode(a.R_chol, n_modes, 2),
        )
        tile = lambda x: jnp.broadcast_to(x, (k, *x.shape))  # noqa: E731
        return tile(Hm), tile(cm), tile(Rm), tuple(obs_parents)
    R = a.R_chol_at(locs) if a.noise_map else jnp.broadcast_to(a.R_chol, (k, *a.R_chol.shape))
    H, c = jnp.broadcast_to(a.H, (k, *a.H.shape)), jnp.broadcast_to(a.c, (k, *a.c.shape))
    return H[:, None], c[:, None], R[:, None], ()


def _joint_weights(system, q, out, axes: tuple[int, ...], f: int, families) -> Array:
    """The ``(K, M)`` weight of each (component, mode configuration) pair under the belief.

    A Gaussian weighs one. A mixture's components weigh by their weights; on a factor held
    jointly with its own mode parents (a :class:`~hybrid_aif.distributions.ModeMixtureGaussian`
    over them, ``out``'s beliefs agreeing with it) a pair weighs the component's table mass on
    the configurations that agree with it on the parents both read, the configuration's parents
    outside the factor's own weighing by their beliefs (:func:`~hybrid_aif.inference.
    mode_mixture.pair_log_weights`); otherwise the configurations weigh by the mode beliefs.
    """
    if not isinstance(q, MixtureGaussian):
        return jnp.ones((1, 1), q.loc.dtype)
    w = jax.nn.softmax(q.log_weights, axis=-1)
    if not axes:
        return w[:, None]
    own = system._mode_clusters(families)[f]
    if own and isinstance(q, ModeMixtureGaussian):
        return jnp.exp(
            pair_log_weights(q, tuple(own.index(g) if g in own else out[g].log_probs for g in axes))
        )
    q_modes = jax.nn.softmax(_hybrid._mode_log_weights(tuple(out[g] for g in axes)), axis=-1)
    return w[:, None] * q_modes[None, :]


def _neural_table(a: MLPConditional, y: Array, deps: tuple[int, ...], sizes: tuple[int, ...]):
    """``log p(y | parents)`` at every configuration of a neural modality's categorical
    parents (one-hots), shaped ``sizes``."""
    grid = _config_grid(sizes)

    def one(cfg):
        return a.log_prob(y, tuple(jax.nn.one_hot(cfg[i], n) for i, n in enumerate(sizes)))

    return jax.vmap(one)(grid).reshape(sizes)


def _discrete_evidence(system, params, m: int, y, priors, s: int):
    """Modality ``m``'s observed log-likelihood over its categorical parents (one axis each, in
    ``A_deps`` order), tempered as the mean-field sweep tempers it (``LOG_ZERO``), and for a
    tabular modality, per parent, ``max_l min(log prior(l), max over the other parents of the
    log-likelihood at l)``, the value the sweep's support check compares with the floor (a
    density, an emission's or a neural table's, has every level in its support: ``None``)."""
    a = params.likelihood[m]
    deps = system._engine_A_deps[m]
    shape = tuple(priors[g].probs.shape[-1] for g in deps)
    if isinstance(a, TabularObservation):
        t = _observed_log_likelihood(_as_log_likelihood(a), jnp.asarray(y))
        n = len(deps)
        support = []
        for i, g in enumerate(deps):
            others = tuple(j for j in range(n) if j != i)
            best = jnp.max(t, axis=others) if others else t
            log_prior = jnp.maximum(priors[g].log_probs, LOG_ZERO)
            support.append(jnp.max(jnp.minimum(log_prior, best)))
        return t, tuple(support)
    if _emission.is_emission(a):
        t = _emission.emission_log_likelihood(a, y, shape)[0]
    else:
        t = _neural_table(a, jnp.asarray(y), deps, shape)
    return jnp.maximum(t, LOG_ZERO), None


def expected_nll(system, a, m: int, y: Array, out, priors, families, s: int, present=True) -> Array:
    """``- E_q[log p(y | s)]`` of modality ``m`` (declaration ``a``) under the beliefs ``out``.

    A linear-Gaussian or neural modality over a continuous factor takes the closed-form Gaussian
    expectation of the quadratic per component, weighted (:func:`~hybrid_aif.inference.amortized.
    expected_gaussian_nll`; for a neural one, with ``(H, c, R)`` linearised at each component's
    mean, ``-log p(y | mu) + 1/2 tr(J^T R^-1 J Sigma)`` to first order). An emission or neural
    modality over categorical parents alone takes the expectation of its log table
    under the mean-field parent beliefs.
    """
    deps = system._engine_A_deps[m]
    y = jnp.asarray(y)
    cont = [g for g in deps if g < s and families[g] != _hybrid.CATEGORICAL]
    if not cont:
        sizes = tuple(out[g].probs.shape[-1] for g in deps)
        if isinstance(a, MLPConditional):
            table = _neural_table(a, y, deps, sizes)
        elif _emission.is_emission(a):
            table = jnp.broadcast_to(_emission.emission_scores(a, y), sizes)
        else:
            raise TypeError(f"modality {system.modality_names[m]!r}: no expected log-likelihood")
        joint = out[deps[0]].probs
        for g in deps[1:]:
            joint = joint[..., None] * out[g].probs
        return -jnp.einsum("...,...->", joint, table)
    f = cont[0] if isinstance(a, MLPConditional) else deps[0]
    q = out[f]
    H, c, R, axes = _observation_model(system, a, m, q, out, priors, families, s, present)
    locs, chols = _belief_components(q)
    return _amortized.expected_gaussian_nll(
        locs, chols, H, c, R, y, _joint_weights(system, q, out, axes, f, families)
    )


class _Clusters:
    """The tick's cluster factors (:func:`~hybrid_aif.objectives.hybrid.mode_cluster_parents`)
    and the messages between each cluster and its parents' beliefs.

    A cluster factor ``f`` holds a :class:`~hybrid_aif.distributions.ModeMixtureGaussian` over
    its state and the joint configuration of the parents in its table: its own mode parents, then
    any parent outside them a switching modality appended during the tick. Each parent ``g`` keeps
    its categorical belief ``out[g]``, which other updates read and write. Before an update the
    cluster absorbs its parents' beliefs (:meth:`begin`: at its first update of the tick every own
    parent's, later the ones that moved since); after it, every parent in the table takes the
    cluster's marginal (:meth:`publish`). Movement is counted per categorical factor in Python, so
    the bookkeeping is static under ``jit``; a movement under a presence flag known only at run
    time is recorded with its flag, and a later absorption of it applies where the flag is set.
    At the end of the tick :meth:`close` brings every cluster up to date with the beliefs that
    moved after its last update and sums the appended parents out.

    A *leaf* is a mixture factor ``v`` with no own mode parents that a switching modality has
    read through parents ``u`` held in a cluster ``via``'s table (:meth:`open_leaf`). For the rest
    of the tick ``v`` holds a :class:`~hybrid_aif.distributions.ModeMixtureGaussian` over the
    configurations of ``u``, and the pair keeps a *separator*: the joint over ``u`` that ``v`` and
    ``via`` last agreed on. The two are the cliques of a junction tree joined by ``u``, and
    messages between them are ratios of a new joint over ``u`` to the separator (the Hugin form):
    before a later update of ``v`` the leaf takes ``via``'s joint (:meth:`update_leaf`), after it
    ``via`` takes the leaf's, and at :meth:`close` the leaf takes ``via``'s joint once more and
    its table is summed out. A later switching modality on ``v`` reading parents in ``via``'s
    table first appends to the leaf's table those it does not hold (:meth:`grow_leaf`).
    """

    def __init__(self, system, families, out: list):
        own = system._mode_clusters(families)
        self.own = {f: o for f, o in enumerate(own) if o}
        self.parents = {f: list(o) for f, o in self.own.items()}
        # per leaf, its cluster and the parents its table is over; per leaf, its separator
        self.leaves: dict[int, tuple[int, tuple[int, ...]]] = {}
        self.separators: dict[int, Array] = {}
        self.version: dict[int, int] = {}
        # per factor, the presence flag of each movement (None: unconditional), by version
        self.flags: dict[int, dict[int, object]] = {}
        self.synced = {f: {g: 0 for g in o} for f, o in self.own.items()}
        self.updated: set[int] = set()
        self.rounds = system.num_iters
        for f, o in self.own.items():
            # a mode-joint prior is used as it is; a plain one enters in the form the library
            # carries (canonical_cluster), as it does in planning and replay
            if isinstance(out[f], ModeMixtureGaussian):
                out[f] = _hybrid.as_mode_cluster(out[f], tuple(out[g] for g in o))
            else:
                out[f] = _hybrid.canonical_cluster(
                    out[f],
                    tuple(out[g] for g in o),
                    system._mixture_k_of(f),
                    system._mixture_surplus_of(f),
                )

    def __contains__(self, f: int) -> bool:
        return f in self.own

    def moved(self, *gs: int, flag=None) -> None:
        """Record that the beliefs of ``gs`` were written, where ``flag`` (a run-time presence
        flag, or ``None``: always) is set."""
        for g in gs:
            self.version[g] = self.version.get(g, 0) + 1
            self.flags.setdefault(g, {})[self.version[g]] = flag

    def _stale(self, f: int) -> tuple[int, ...]:
        synced = self.synced[f]
        return tuple(
            p for p, g in enumerate(self.parents[f]) if synced[g] != self.version.get(g, 0)
        )

    def _absorb(self, out: list, f: int, positions: tuple[int, ...], always=()):
        """Absorb the beliefs at ``positions``: unconditionally for those in ``always`` or
        moved unconditionally, else where a flag of their movements since the last sync is set.
        Returns the log normaliser and the condition (``None``: unconditional)."""
        dtype = out[f].mode_log_probs.dtype
        if not positions:
            return jnp.zeros((), dtype), None
        flags = []
        for p in positions:
            g = self.parents[f][p]
            since = [flag for v, flag in self.flags.get(g, {}).items() if v > self.synced[f][g]]
            flags.extend([None] if p in always or not since else since)
        updated, log_norm = absorb_parent_beliefs(
            out[f], positions, tuple(out[self.parents[f][p]].log_probs for p in positions)
        )
        if any(flag is None for flag in flags):
            out[f] = updated
            return log_norm, None
        moved = jnp.any(jnp.stack(flags))
        out[f] = _hybrid.where_tree(moved, updated, out[f])
        return jnp.where(moved, log_norm, jnp.zeros_like(log_norm)), moved

    def begin(self, out: list, f: int) -> tuple[Array, tuple[int, ...]]:
        """Bring cluster ``f`` up to date with its parents' beliefs before an update; returns
        the log normaliser of the message and the absorbed positions."""
        stale = self._stale(f)
        first = () if f in self.updated else tuple(range(len(self.own[f])))
        stale = tuple(sorted({*first, *stale}))
        return self._absorb(out, f, stale, always=first)[0], stale

    def extend(self, out: list, f: int, gs: tuple[int, ...]) -> None:
        """Append to ``f``'s table the parents of ``gs`` it does not hold, independent at their
        beliefs; they stay until :meth:`close`."""
        for g in gs:
            if g in self.parents[f]:
                continue
            out[f] = extend_mode_mixture(out[f], out[g].log_probs)
            self.parents[f].append(g)
            self.synced[f][g] = self.version.get(g, 0)

    def publish(self, out: list, f: int, present=True) -> None:
        """Every parent in ``f``'s table takes the cluster's marginal. ``present`` is the
        update's presence flag: one known only at run time may keep the cluster and the beliefs
        as they were, so the movements are recorded under it and the sync state is left as it
        was."""
        marginals = mode_marginals(out[f])
        traced = present is not True
        before = dict(self.synced[f])
        for g, belief in zip(self.parents[f], marginals, strict=True):
            out[g] = belief
            self.moved(g, flag=present if traced else None)
        if traced:
            self.synced[f] = before
            return
        self.synced[f] = {g: self.version[g] for g in self.parents[f]}
        self.updated.add(f)

    def joint_over(self, out: list, f: int, gs: tuple[int, ...]) -> tuple[Array, np.ndarray]:
        """Cluster ``f``'s log joint belief over the configurations of ``gs`` (all in its table,
        row-major in that order), and the map from its table's configurations to theirs."""
        table = self.parents[f]
        sizes = out[f].parent_sizes
        to_gs = configuration_map(sizes, tuple(table.index(g) for g in gs))
        n = math.prod(sizes[table.index(g)] for g in gs)
        reads = jnp.asarray(
            np.where(to_gs[:, None] == np.arange(n)[None, :], 0.0, -np.inf),
            out[f].mode_log_probs.dtype,
        )
        return _log_matmul(mode_joint_log_probs(out[f])[None], reads)[0], to_gs

    def open_leaf(self, out: list, v: int, via: int, gs: tuple[int, ...], log_prior, present):
        """Record ``out[v]``, a mode-joint belief over the configurations of ``gs`` just updated
        by a switching modality whose message ``via`` has taken, as a leaf of ``via``. The
        separator is the leaf's joint over ``gs``; where a run-time ``present`` is unset it is
        ``log_prior``, the joint the leaf's tables then hold."""
        self.leaves[v] = (via, gs)
        joint = mode_joint_log_probs(out[v])
        self.separators[v] = joint if present is True else jnp.where(present, joint, log_prior)

    def _sync_leaf(self, out: list, v: int) -> Array:
        """Leaf ``v`` takes its cluster's current joint over its parents: its tables multiplied
        by the ratio of that joint to the separator, which then becomes the separator. Returns
        the message's log normaliser (zero while the two agreed on the separator)."""
        via, gs = self.leaves[v]
        joint, _ = self.joint_over(out, via, gs)
        out[v], log_norm = condition_mode_mixture_discrete(
            out[v], _log_ratio(joint, self.separators[v])
        )
        self.separators[v] = joint
        return log_norm

    def update_leaf(self, out: list, v: int, condition, present=True) -> Array:
        """Update leaf ``v`` by evidence on its state alone: its cluster absorbs its parents'
        moved beliefs, the leaf takes the cluster's joint (:meth:`_sync_leaf`), ``condition``
        (a map from the leaf to ``(posterior, log_evidence)`` that leaves the tables as they are)
        updates it, and the cluster takes the ratio of the leaf's new joint to the separator,
        which then becomes the separator, and publishes. ``present`` is as :meth:`publish` takes
        it; under a run-time flag the separator is kept where it is unset. Returns the log
        evidence with the messages' log normalisers."""
        before = self.separators[v]
        log_norm, _ = self.begin(out, self.leaves[v][0])
        log_norm = log_norm + self._sync_leaf(out, v)
        out[v], log_ev = condition(out[v])
        return log_ev + log_norm + self.send_leaf(out, v, before, present)

    def send_leaf(self, out: list, v: int, before: Array, present=True) -> Array:
        """After an update of leaf ``v``: its cluster takes the ratio of the leaf's new joint to
        the separator, which then becomes the separator, and publishes. ``present`` is as
        :meth:`publish` takes it; under a run-time flag the separator is ``before`` where it is
        unset. Returns the message's log normaliser."""
        via, gs = self.leaves[v]
        joint = mode_joint_log_probs(out[v])
        _, to_gs = self.joint_over(out, via, gs)
        out[via], log_send = condition_mode_mixture_discrete(
            out[via], _log_ratio(joint, self.separators[v])[to_gs]
        )
        self.publish(out, via, present)
        self.separators[v] = joint if present is True else jnp.where(present, joint, before)
        return log_send

    def grow_leaf(self, out: list, v: int, gs: tuple[int, ...]) -> Array:
        """Before a switching modality reading ``gs`` (all in the cluster's table) updates leaf
        ``v``: the cluster absorbs its parents' moved beliefs, the leaf takes its joint
        (:meth:`_sync_leaf`), and the parents of ``gs`` the leaf's table does not hold are
        appended to it through the cluster's conditional of them given the parents it holds, so
        the leaf's joint over its table is the cluster's and becomes the separator. The leaf's
        state is independent of the appended parents given the ones it holds, which on a tree of
        cliques is the exact joint's independence. Returns the messages' log normalisers."""
        via, held = self.leaves[v]
        log_norm, absorbed = self.begin(out, via)
        if absorbed:
            self.publish(out, via)
        log_norm = log_norm + self._sync_leaf(out, v)
        new = tuple(g for g in gs if g not in held)
        if not new:
            return log_norm
        joint, _ = self.joint_over(out, via, held + new)
        n_held = math.prod(out[v].parent_sizes)
        log_cond = _log_ratio(
            joint.reshape(n_held, -1), self.joint_over(out, via, held)[0][:, None]
        )
        q = out[v]
        table = q.mode_log_probs[:, :, None] + log_cond[None]
        sizes = out[via].parent_sizes
        table_of = self.parents[via]
        out[v] = ModeMixtureGaussian(
            log_weights=q.log_weights,
            means=q.means,
            chols=q.chols,
            mode_log_probs=table.reshape(q.num_components, -1),
            parent_sizes=(*q.parent_sizes, *(sizes[table_of.index(g)] for g in new)),
            banked_parents=q.banked_parents,
        )
        self.leaves[v] = (via, held + new)
        self.separators[v] = joint
        return log_norm

    def close(self, out: list) -> list[Array]:
        """The end of the tick: bring every cluster and its parents' beliefs into agreement, then
        sum out the parents appended to the tables. Returns the log normalisers of the messages
        absorbed here, which belong to the tick's evidence (the correction for what separate
        messages to several parents of one cluster could not say about their correlation; zero
        for one parent whose levels all have mass).

        A cluster whose parents' beliefs moved after its last update absorbs them and every parent
        in its table takes its marginal. A parent the cluster absorbed alone already holds that
        marginal and is not marked as moved again; the others are, so the clusters that hold them
        absorb in turn. On a tree of clusters this settles within one pass per cluster. Where it
        has not (clusters joined in a loop), the clusters absorb and publish all their parents
        for a fixed number of rounds (:meth:`_settle`), whose normalisers are returned with the
        others; the posterior is then an approximation, and the beliefs agree with the clusters
        holding them once the rounds have converged. The exchange is sum-product on the graph of
        clusters and parents, so the total of the normalisers is, once converged, the Bethe
        approximation's share of the evidence; before that it depends on the count of rounds.

        Every leaf then takes its cluster's joint over its parents and becomes a plain mixture
        again; the normalisers of those messages are returned too (zero while each leaf and its
        cluster agreed on the separator)."""
        normalisers = []
        for _ in range(len(self.own) + 1):
            settled = True
            for f in self.own:
                stale = self._stale(f)
                if not stale:
                    continue
                settled = False
                log_norm, moved = self._absorb(out, f, stale)
                normalisers.append(log_norm)
                marginals = mode_marginals(out[f])
                for p, g in enumerate(self.parents[f]):
                    out[g] = (
                        marginals[p]
                        if moved is None
                        else _hybrid.where_tree(moved, marginals[p], out[g])
                    )
                    if p not in stale or len(stale) > 1:
                        self.moved(g, flag=moved)
                self.synced[f] = {g: self.version.get(g, 0) for g in self.parents[f]}
            if settled:
                break
        if any(self._stale(f) for f in self.own):
            normalisers.append(self._settle(out, list(self.own)))
        for v in list(self.leaves):
            normalisers.append(self._sync_leaf(out, v))
            out[v] = out[v].mixture
        self.leaves.clear()
        self.separators.clear()
        for f, own in self.own.items():
            for p in range(len(self.parents[f]) - 1, len(own) - 1, -1):
                out[f] = sum_out_parent(out[f], p)
            self.parents[f] = list(own)
        return normalisers

    def _settle(self, out: list, clusters: list[int]) -> Array:
        """Absorb and publish every parent of ``clusters`` in turn, ``rounds`` times (the
        system's ``num_iters``, the count the mean-field sweep runs for, and at least once): a
        fixed count, so the tick stays differentiable. The rounds are undamped and nothing
        checks that they converged. Returns the sum of the absorbed messages' log normalisers,
        which goes to zero as the rounds converge."""
        parents = sorted({g for f in clusters for g in self.parents[f]})

        def one_round(state, _):
            cl, beliefs, total = state
            cl, beliefs = list(cl), dict(beliefs)
            for i, f in enumerate(clusters):
                table = self.parents[f]
                cl[i], log_norm = absorb_parent_beliefs(
                    cl[i], tuple(range(len(table))), tuple(beliefs[g].log_probs for g in table)
                )
                total = total + log_norm
                for g, belief in zip(table, mode_marginals(cl[i]), strict=True):
                    beliefs[g] = belief
            return (tuple(cl), beliefs, total), None

        zero = jnp.zeros((), out[clusters[0]].mode_log_probs.dtype)
        start = (tuple(out[f] for f in clusters), {g: out[g] for g in parents}, zero)
        first, _ = one_round(start, None)  # the carry's structure, whatever the beliefs came as
        (cl, beliefs, total), _ = jax.lax.scan(
            one_round, first, None, length=max(self.rounds - 1, 0)
        )
        for f, q in zip(clusters, cl, strict=True):
            out[f] = q
        for g in parents:
            out[g] = beliefs[g]
            self.moved(g)
        for f in clusters:
            self.synced[f] = {g: self.version.get(g, 0) for g in self.parents[f]}
        return total


def _log_ratio(new: Array, old: Array) -> Array:
    """``log (new / old)`` of two log joints over one set of configurations, ``-inf`` where
    ``old`` has no mass (``0 / 0 = 0``), with a zero (not NaN) gradient there."""
    empty = jnp.isneginf(old)
    return jnp.where(empty, -jnp.inf, new - jnp.where(empty, 0.0, old))


def _leaf_at_budget(grown: MixtureGaussian, sizes: tuple[int, ...], k: int) -> ModeMixtureGaussian:
    """A switching grow over the joint configurations ``u`` of parents of ``sizes`` (slot ``s``
    conditioned under configuration ``s % M``, component-major) as a mode-joint belief over
    ``u`` at ``k`` components: slot ``s`` has the one-hot table at ``s % M``. Over budget, the
    components merge as :func:`~hybrid_aif.objectives.hybrid.pad_mixture` merges them, each
    merged component's table the weight-average of its members' (so the joint over ``u`` is
    kept); under it, dead components (``-inf`` weight, component 0's moments and table) pad."""
    n_conf = math.prod(sizes)
    n = grown.num_components
    one_hot = (np.arange(n) % n_conf)[:, None] == np.arange(n_conf)[None, :]
    if n > k:
        reduced, table = grown.reduce(k, aux=jnp.asarray(one_hot, grown.means.dtype))
        log_table = _log_of(table)
    else:
        reduced = _hybrid.pad_mixture(grown, k)
        log_table = jnp.where(one_hot, 0.0, -jnp.inf).astype(grown.means.dtype)
        log_table = jnp.concatenate([log_table, jnp.repeat(log_table[:1], k - n, axis=0)])
    return ModeMixtureGaussian(
        log_weights=reduced.log_weights,
        means=reduced.means,
        chols=reduced.chols,
        mode_log_probs=log_table,
        parent_sizes=sizes,
    )


def _with_mode_table(post: MixtureGaussian, q: ModeMixtureGaussian) -> ModeMixtureGaussian:
    """``post``'s components with ``q``'s mode tables."""
    return ModeMixtureGaussian(
        log_weights=post.log_weights,
        means=post.means,
        chols=post.chols,
        mode_log_probs=q.mode_log_probs,
        parent_sizes=q.parent_sizes,
        banked_parents=q.banked_parents,
    )


def _leaf_condition(H, c, R_chol, y):
    """The update :meth:`_Clusters.update_leaf` applies for ``y = H x + c + eps``: each
    component's Kalman condition and re-weighting, the tables unchanged. ``H``, ``c`` and
    ``R_chol`` are as :func:`_condition_mixture` takes them."""

    def update(q: ModeMixtureGaussian):
        post, log_ev, _ = condition_mixture_components(q, H, c, R_chol, y)
        return _with_mode_table(post, q), log_ev

    return update


def _to_table(log_lik: Array, deps: tuple[int, ...], parents: list[int], sizes) -> Array:
    """A log-likelihood over ``deps`` (one axis each, in order) as one over the joint
    configurations of ``parents`` (row-major), constant over the parents it does not read."""
    order = [deps.index(g) for g in parents if g in deps]
    t = jnp.transpose(log_lik, order)
    shape = tuple(sizes[p] if g in deps else 1 for p, g in enumerate(parents))
    return jnp.broadcast_to(t.reshape(shape), tuple(sizes)).reshape(-1)


def _by_modality_mode(grown: ModeMixtureGaussian, mode_of: np.ndarray, n_obs: int):
    """A switching grow's belief over (component ``z``, configuration ``u``) as the
    ``K · P`` mixture over (component, modality mode ``j``), component-major: the pair ``(z,
    j)`` weighs ``Σ_{u: mode_of[u] = j}`` of the grown weights and holds ``z``'s Kalman
    posterior under model ``j``."""
    m = grown.num_configurations
    k, d = grown.num_components // m, grown.dim
    if m == n_obs and np.array_equal(mode_of, np.arange(m)):  # one configuration per mode
        return MixtureGaussian(log_weights=grown.log_weights, means=grown.means, chols=grown.chols)
    reads = jnp.asarray(
        np.where(mode_of[:, None] == np.arange(n_obs)[None, :], 0.0, -np.inf),
        grown.log_weights.dtype,
    )
    lw = _log_matmul(grown.log_weights.reshape(k, m), reads)  # (K, P)
    first = np.array([np.flatnonzero(mode_of == j)[0] for j in range(n_obs)])
    return MixtureGaussian(
        log_weights=lw.reshape(-1),
        means=grown.means.reshape(k, m, d)[:, first].reshape(k * n_obs, d),
        chols=grown.chols.reshape(k, m, d, d)[:, first].reshape(k * n_obs, d, d),
    )


def _condition_cluster(clusters: _Clusters, out: list, f: int, H, c, R_chol, y):
    """Condition cluster factor ``f`` on ``y = H x + c + eps``, a model that does not depend on
    the configuration: the cluster absorbs its parents' moved beliefs, each component takes its
    Kalman update and is re-weighted (:func:`~hybrid_aif.inference.mode_mixture.
    condition_mode_mixture`), and the parents take its marginals. ``H``, ``c`` and ``R_chol`` are
    one array for every component or one per component, as :func:`_condition_mixture` takes
    them. Returns ``(posterior, log_evidence, per_component_loglik)``, the log evidence including
    the absorbed message's normaliser; the caller stores the posterior and publishes it."""
    log_norm, _ = clusters.begin(out, f)
    q = out[f]
    post, log_ev, ll = condition_mixture_components(q, H, c, R_chol, y)
    posterior = ModeMixtureGaussian(
        log_weights=post.log_weights,
        means=post.means,
        chols=post.chols,
        mode_log_probs=q.mode_log_probs,
        parent_sizes=q.parent_sizes,
        banked_parents=q.banked_parents,
    )
    return posterior, log_ev + log_norm, ll


def _condition_mixture(system, out: list, f: int, H, c, R_chol, y, who: str):
    """Condition the mixture factor ``f`` of ``out``, one with no own mode parents, on
    ``y = H x + c + eps``.

    Every component takes the Kalman update and the weights are re-scored; ``H``, ``c`` and
    ``R_chol`` are each one array for every component or one per component (``(K, d_obs, d)``,
    ``(K, d_obs)``, and a :class:`~hybrid_aif.inference.linear_gaussian.DiagonalNoise` of scale
    ``(K, d_obs)``: a linearised neural modality reads each component at its own mean, and its
    components are conditioned in state space). A factor held jointly with its own mode parents
    is conditioned by :func:`_condition_cluster`. Returns ``(posterior, log_evidence)``; the
    caller stores the posterior.
    """
    if system._mixture_schedule_of(f) != "mode_aligned":
        raise NotImplementedError(
            f"{who} observes mixture-carried factor {system._facs[f]!r} under "
            "mixture_schedule='runnalls': filtering a mixture belief against evidence "
            "needs mode-owned slots (the per-mode evidence a cross-mode Runnalls merge "
            'destroys). Declare System(mixture_schedule="mode_aligned"), or '
            f'mixture_schedule={{{system._facs[f]!r}: "mode_aligned"}} for this factor alone, '
            "to enable it."
        )
    posterior, log_ev, _ = condition_mixture_components(out[f], H, c, R_chol, y)
    return posterior, log_ev


def infer_states(
    system,
    params: SystemParams,
    observations: Mapping[str, Array | None],
    priors: Mapping[str, Belief] | None = None,
    detail: bool = False,
    externals: Mapping[str, Array] | None = None,
    present: Mapping[str, bool | Array] | None = None,
    support_floor: float = SUPPORT_FLOOR,
    key: Array | None = None,
) -> tuple[dict[str, Belief], InferenceDetail | None]:
    params = system._params_in(params, "infer_states")
    validation._validate_cells(system, params, system._facs)
    names = system._names(params)
    positional_priors = (
        None if priors is None else system._beliefs_in(params, priors, "infer_states")
    )
    sensed = None
    if system._sensed_columns:
        sensed = system._sensed_priors(params, priors, "infer_states")
        if positional_priors is None:
            positional_priors = system._initial_priors(params, "infer_states")
        positional_priors = (*positional_priors, *sensed)
    observations_in = keyed.observations_in(names, observations, "infer_states")
    validation._check_observations(names.modalities, params, observations_in, "infer_states")
    flags = None if present is None else keyed.present_in(names, present, "infer_states")
    flagged = [
        v
        for v, flag in (present or {}).items()
        if flag is not False and observations.get(v) is None
    ]
    #  on the amortized path None is also the datum of a modality no module reads, flagged or not
    if flagged and not system._is_amortized(system._p(params)):
        raise ValueError(
            f"infer_states: observations[{flagged[0]!r}] is None, which is an absent modality, "
            f"and present[{flagged[0]!r}] is given as other than False; pass an array of the "
            "observation's form with the flag, or leave the flag out"
        )
    beliefs, info = system._infer_states(
        params,
        observations_in,
        positional_priors,
        detail,
        externals,
        _absent_unsupplied(system, observations_in, flags),
        support_floor,
        key,
        "infer_states",
    )
    posteriors = None
    if sensed is not None:
        s = system._table.num_states
        posteriors = dict(zip(system._sensed, beliefs[s:], strict=True))
        beliefs = beliefs[:s]
    return system._beliefs_out(params, beliefs, priors, posteriors), (
        None if info is None else keyed.detail_out(names, info)
    )


def _infer_states(
    system,
    params: SystemParams,
    observations: tuple[Array | None, ...],
    priors: tuple[Belief, ...] | None = None,
    detail: bool = False,
    externals: Mapping[str, Array] | None = None,
    present: tuple[bool | Array, ...] | Array | None = None,
    support_floor: float = SUPPORT_FLOOR,
    key: Array | None = None,
    face: str = "this face",
) -> tuple[tuple[Belief, ...], InferenceDetail | None]:
    """:meth:`infer_states` over positional tuples; ``present`` holds one flag per modality,
    or is a ``(M,)`` bool array."""
    params = system._p(params)
    beliefs, info = _infer_states_expected(
        system, params, observations, priors, detail, externals, present, support_floor, face
    )
    if key is None:
        return beliefs, info
    return _collapse_posterior(system, params, beliefs, key, face), info


def _collapse_posterior(
    system, params: SystemParams, beliefs: tuple[Belief, ...], key: Array, face: str = "this face"
) -> tuple[Belief, ...]:
    """One draw per factor, as a belief of its family; family-aware on the amortized path."""
    params = system._p(params)
    if system._is_amortized(params):
        return _amortized.collapse_codes(system._amortized_structure(params, face), beliefs, key)
    families = system._families(params)
    clusters = system._mode_clusters(families)
    return _sample.collapse_beliefs(beliefs, key, clusters)


def _infer_states_expected(
    system,
    params: SystemParams,
    observations: tuple[Array, ...],
    priors: tuple[Belief, ...] | None = None,
    detail: bool = False,
    externals: Mapping[str, Array] | None = None,
    present: tuple[bool | Array, ...] | Array | None = None,
    support_floor: float = SUPPORT_FLOOR,
    face: str = "this face",
) -> tuple[tuple[Belief, ...], InferenceDetail | None]:
    """The mean-field posterior: :meth:`infer_states` without the collapse."""
    params = system._p(params)
    masks = system._present(present, len(params.likelihood))
    if system._is_amortized(params):
        system._refuse_sensed(face)
        system._validate(params, face)
        structure = system._amortized_structure(params, face)
        if len(observations) != len(params.likelihood):
            raise ValueError(
                f"got {len(observations)} observations for {len(params.likelihood)} "
                "modalities (pass None for a modality no recognition module reads)"
            )
        priors = tuple(system._initial_priors(params, face) if priors is None else priors)
        if masks is not None:
            #  the modalities the modules read are present together (update) or absent
            #  together (predict-only); others may be masked freely
            read = _amortized.read_modalities(structure.plan)
            flags = [masks[m] for m in read]
            if flags and all(f is False for f in flags):
                return priors, None
            if any(f is False for f in flags) and not all(f is False for f in flags):
                raise ValueError(
                    "infer_states(present=...) on the amortized path: the recognition "
                    f"modules read modalities {read} as one parent tuple, so they are present "
                    "together or absent together; these flags keep some and drop others"
                )
            #  traced flags cannot be refused here: they reduce with ``all``, so a split
            #  reads as absent (``replay`` refuses it on the concrete flags)
            traced = [f for f in flags if f is not True]
            together = None if not traced else jnp.all(jnp.stack(traced))
        else:
            together = None
        beliefs = _amortized.recognize(
            structure.plan,
            params.recognition,
            priors,
            tuple(observations),
            externals,
            system._names().modalities,
        )
        if together is not None:  # traced flags: all present, or a predict-only tick
            beliefs = tuple(_hybrid.where_tree(together, beliefs, priors))
        return beliefs, None
    validation._validate_analytic_declaration(system, params)  # before any family derivation
    n_mods = len(params.likelihood)
    pre_reduce: list[MixtureGaussian | None] = [None] * n_mods
    folded: list[Array | None] = [None] * n_mods
    mode_log_ev: list[Array | None] = [None] * n_mods
    log_ev: list[Array | None] = [None] * n_mods
    flags: list[Array | None] = [None] * len(params.transition)
    free_energy: list[Array | None] = [None]
    # each LG modality's log evidence, the term the tick's free energy subtracts
    evidence_terms: list[Array | None] = [None] * n_mods
    # the log normalisers of the messages the clusters absorb at the end of the tick, evidence
    # the modalities' terms do not hold
    closing_terms: list[Array] = []
    # each recognition message's ``- log Z + E_q[log m]`` and its log normaliser, and each
    # covered modality's ``- E_q[log p(o | s)]`` by modality name
    message_terms: list[Array] = []
    message_log_z: dict[str, Array] = {}
    covered_terms: dict[str, Array] = {}

    def _detail() -> InferenceDetail | None:
        if not detail:
            return None
        if free_energy[0] is None:  # the sum starts in the dtype of the terms it adds
            terms = [t for t in (*evidence_terms, *message_terms) if t is not None]
            dtype = jnp.result_type(*terms) if terms else tree_float_dtype(params.likelihood)
            total = jnp.zeros((), dtype)
        else:
            total = free_energy[0]
        for ev in (*evidence_terms, *closing_terms):
            if ev is not None:
                total = total - ev
        for term in message_terms:
            total = total + term
        for entry in system.recognition or ():  # an absent entry's normaliser is zero
            if entry.variable in system._facs:
                message_log_z.setdefault(f"recognition:{entry.variable}", jnp.zeros_like(total))
        return InferenceDetail(
            folded_mass=tuple(folded) if any(d is not None for d in folded) else (),
            pre_reduce=tuple(pre_reduce),
            mode_log_evidence=tuple(mode_log_ev),
            log_evidence=tuple(log_ev),
            unsupported=tuple(flags),
            free_energy=total,
            recognition_log_evidence=dict(message_log_z),
            covered_terms=dict(covered_terms),
        )

    if not system._is_hybrid(params):
        A_deps = system.A_deps
        if system._sensed_columns:
            #  an observed action node joins the sweep as one more categorical variable,
            #  after the state factors; its prior is the caller's (the agent's prediction)
            n, s = len(system.B_deps), system._table.num_states
            at = {n + k: s + i for i, k in enumerate(system._sensed_columns)}
            A_deps = tuple(tuple(at.get(g, g) for g in deps) for deps in A_deps)
        priors_used = system._initial_priors(params, face) if priors is None else priors
        rows = _measurements(
            system,
            params,
            tuple(priors_used),
            observations,
            externals,
            masks,
            (True,) * len(system.B_deps),
        )
        # a modality a recognition entry covers is not inverted: the entry's message stands for it
        tab_covered = _amortized.covered_modalities(system.recognition, system.modality_names)
        kept = tuple(m for m in range(len(params.likelihood)) if m not in tab_covered)
        lls, deps, obs_all, masks_all, exempt = _append_rows(
            tuple(params.likelihood[m] for m in kept),
            tuple(A_deps[m] for m in kept),
            tuple(observations[m] for m in kept),
            None if masks is None else tuple(masks[m] for m in kept),
            (),
            rows,
            {f: f for f in range(len(priors_used))},
        )
        beliefs, sub_flags = fpi_support(
            lls,
            deps,
            priors_used,
            obs_all,
            num_iters=system.num_iters,
            masks=masks_all,
            support_floor=support_floor,
            support_exempt=exempt,
        )
        flags[:] = list(sub_flags)[: len(flags)]
        pre = beliefs
        if detail and rows:
            pre, _ = fpi_support(
                tuple(params.likelihood[m] for m in kept),
                tuple(A_deps[m] for m in kept),
                priors_used,
                tuple(observations[m] for m in kept),
                num_iters=system.num_iters,
                masks=None if masks is None else tuple(masks[m] for m in kept),
                support_floor=support_floor,
            )
        if detail:
            free_energy[0] = mean_field_free_energy(
                tuple(params.likelihood[m] for m in kept),
                tuple(A_deps[m] for m in kept),
                priors_used,
                pre,
                tuple(observations[m] for m in kept),
                None if masks is None else tuple(masks[m] for m in kept),
            )
            _categorical_terms(
                rows,
                pre,
                beliefs,
                {f: f for f in range(len(priors_used))},
                message_terms,
                message_log_z,
            )
        return beliefs, _detail()
    s, n_sensed = system._table.num_states, len(system._sensed_columns)
    if n_sensed and (priors is None or len(priors) != s + n_sensed):
        system._refuse_sensed(face)  # only infer_states carries the observed nodes' priors
    A_deps = system._engine_A_deps
    families = system._families(params)
    mods, facs = (system.modality_names, system._facs)
    for m, a in enumerate(params.likelihood):
        if isinstance(a, LGObservation):
            continue
        if isinstance(a, MLPConditional):
            _neural_continuous(system, m, families, s)  # refuses two continuous parents
            continue
        continuous = [facs[f] for f in A_deps[m] if f < s and families[f] != _hybrid.CATEGORICAL]
        if continuous:
            raise NotImplementedError(
                f"modality {mods[m]!r} observes continuous factor(s) {continuous} with a "
                f"non-linear-Gaussian likelihood ({type(a).__name__}): discrete-given-"
                "continuous / MNLR observation models are out of scope"
            )
    system._validate(params, face, declared=True)
    priors = system._initial_priors(params, face) if priors is None else priors
    out: list[Belief] = list(priors)
    clusters = _Clusters(system, families, out)
    routed_flags: list = []
    measurements = _measurements(
        system,
        params,
        tuple(priors),
        observations,
        externals,
        masks,
        tuple(fam == _hybrid.CATEGORICAL for fam in families[:s]),
    )
    rows = tuple(r for r in measurements if r.kind == _amortized.CATEGORICAL_KIND)
    cat_f = (
        *(f for f, fam in enumerate(families) if fam == _hybrid.CATEGORICAL),
        *range(s, s + n_sensed),
    )
    covered = _amortized.covered_modalities(system.recognition, mods)
    cat_m = tuple(
        m
        for m, a in enumerate(params.likelihood)
        if isinstance(a, TabularObservation) and m not in covered
    )
    # a Gaussian emission over categorical parents alone joins the tabular sweep as the
    # one-row tensor of its predictive scores (structure-learning.md S2); its scores are
    # densities, so the support check skips it
    emission_m = tuple(
        m for m, a in enumerate(params.likelihood) if _emission.is_emission(a) and m not in covered
    )
    # a neural likelihood over categorical parents alone joins the sweep as its log-density table
    neural_tab_m = tuple(
        m
        for m, a in enumerate(params.likelihood)
        if isinstance(a, MLPConditional)
        and m not in covered
        and not any(g < s and families[g] != _hybrid.CATEGORICAL for g in A_deps[m])
    )
    # discrete evidence tying an own parent of a cluster to another state factor is written into
    # that cluster's joint (the first cluster, in factor order, holding one of its parents), its
    # parents outside the cluster appended to the table for the rest of the tick; it leaves the
    # mean-field sweep. Evidence on one parent alone stays in the sweep, exact there, and reaches
    # the cluster through that parent's belief.
    to_cluster = {
        m: owner
        for m in (*cat_m, *emission_m, *neural_tab_m)
        if len(set(A_deps[m])) > 1
        and all(g < s for g in A_deps[m])
        and (
            owner := next(
                (f for f, own in clusters.own.items() if any(g in own for g in A_deps[m])),
                None,
            )
        )
        is not None
    }
    # collect: each cluster takes its discrete evidence first, so the sweep reads its parents at
    # the cluster's marginals (distribute) and the cluster later absorbs only what the sweep adds
    for m, f in sorted(to_cluster.items()):
        present = True if masks is None else masks[m]
        if present is False:
            continue
        log_lik, support = _discrete_evidence(system, params, m, observations[m], priors, s)
        clusters.extend(out, f, A_deps[m])
        before = None if present is True else list(out)
        log_norm, _ = clusters.begin(out, f)
        out[f], log_ev[m] = condition_mode_mixture_discrete(
            out[f], _to_table(log_lik, A_deps[m], clusters.parents[f], out[f].parent_sizes)
        )
        log_ev[m] = log_ev[m] + log_norm
        clusters.publish(out, f, present)
        out, log_ev[m] = _present_select(present, out, before, log_ev[m])
        evidence_terms[m] = log_ev[m]
        if support is not None:
            for g, worst in zip(A_deps[m], support, strict=True):
                flag = worst < support_floor
                if present is not True:
                    flag = jnp.logical_and(present, flag)
                routed_flags.append((g, flag))
    sweep_priors = tuple(out[f] for f in cat_f) if to_cluster else tuple(priors[f] for f in cat_f)
    swept_cat_m = tuple(m for m in cat_m if m not in to_cluster)
    swept_emission_m = tuple(m for m in emission_m if m not in to_cluster)
    swept_neural_m = tuple(m for m in neural_tab_m if m not in to_cluster)
    pos: dict[int, int] = {}
    row_pre: tuple = ()
    if cat_f:
        pos = {f: i for i, f in enumerate(cat_f)}
        sub_m = swept_cat_m + swept_emission_m + swept_neural_m
        sub_lls: list = [params.likelihood[m] for m in swept_cat_m]
        sub_obs: list = [observations[m] for m in swept_cat_m]
        for m in swept_emission_m:
            shape = tuple(priors[f].probs.shape[-1] for f in A_deps[m])
            if masks is not None and masks[m] is False:
                sub_lls.append(jnp.zeros((1, *shape), tree_float_dtype(params.likelihood[m])))
            else:
                sub_lls.append(
                    _emission.emission_log_likelihood(params.likelihood[m], observations[m], shape)
                )
            sub_obs.append(jnp.zeros((), jnp.int32))
        for m in swept_neural_m:
            shape = tuple(priors[f].probs.shape[-1] for f in A_deps[m])
            if masks is not None and masks[m] is False:
                sub_lls.append(jnp.zeros((1, *shape), tree_float_dtype(params.likelihood[m])))
            else:
                sub_lls.append(
                    _neural_table(
                        params.likelihood[m], jnp.asarray(observations[m]), A_deps[m], shape
                    )[None]
                )
            sub_obs.append(jnp.zeros((), jnp.int32))
        sub_deps = tuple(tuple(pos[f] for f in A_deps[m]) for m in sub_m)
        sub_masks = None if masks is None else tuple(masks[m] for m in sub_m)
        exempt = tuple(range(len(swept_cat_m), len(sub_m)))
        lls, deps, obs_all, masks_all, exempt_all = _append_rows(
            tuple(sub_lls), sub_deps, tuple(sub_obs), sub_masks, exempt, rows, pos
        )
        sub_posteriors, sub_flags = fpi_support(
            lls,
            deps,
            sweep_priors,
            obs_all,
            num_iters=system.num_iters,
            masks=masks_all,
            support_floor=support_floor,
            support_exempt=exempt_all,
        )
        swept = {cat_f[i] for d in deps for i in d}
        for f, q, flag in zip(cat_f, sub_posteriors, sub_flags, strict=True):
            out[f] = q
            if f in swept:
                clusters.moved(f)
            if f < s:
                flags[f] = flag
        if detail:  # the tabular stage's free energy, before any LG mode message
            pre = sub_posteriors
            if rows:  # the belief the categorical messages are applied to: the sweep without them
                pre, _ = fpi_support(
                    tuple(sub_lls),
                    sub_deps,
                    sweep_priors,
                    tuple(sub_obs),
                    num_iters=system.num_iters,
                    masks=sub_masks,
                    support_floor=support_floor,
                    support_exempt=exempt,
                )
            free_energy[0] = mean_field_free_energy(
                tuple(sub_lls),
                sub_deps,
                sweep_priors,
                pre,
                tuple(sub_obs),
                sub_masks,
            )
            row_pre = pre
    for g, flag in routed_flags:
        flags[g] = flag if flags[g] is None else jnp.logical_or(flags[g], flag)
    # a neural modality's linearisation and a noise map are read at the belief the factor holds
    # when the modality is reached (the sequential extended filter): the tick's prior for the
    # first modality over it, the running posterior after an earlier one; a mixture-carried
    # factor is read at each of its current components' means
    for m, a in enumerate(params.likelihood):
        neural = isinstance(a, MLPConditional)
        if not (isinstance(a, LGObservation) or neural) or m in emission_m or m in covered:
            continue  # tabular, emissions and neural tables: the FPI sub-model; covered: the entry
        if neural and m in neural_tab_m:
            continue
        present = True if masks is None else masks[m]
        deps = A_deps[m]
        if neural:
            f = _neural_continuous(system, m, families, s)[0]
            #  the state mode parents switch the model; action nodes hold their point level
            obs_parents = tuple(g for g in deps if g < s and g != f)
        else:
            f, obs_parents = deps[0], deps[1:]
        if (
            not neural
            and obs_parents
            and _hybrid.selects_by_nodes(a, families[f])
            and all(g >= s for g in obs_parents)
        ):
            #  a channel read through action nodes alone selects its head and noise at the
            #  node's level, the node's prior being a point; the factor keeps its family
            a = _hybrid.select_observation(
                _continuous.lg_point(a),
                tuple(
                    _hybrid.prior_point_level(
                        priors[g],
                        system._sensed[g - s],
                        mods[m],
                        facs[f],
                        families[f] == _hybrid.MIXTURE,
                        present,
                    )
                    for g in obs_parents
                ),
            )
            obs_parents = ()
        cluster = f in clusters
        leaf = bool(obs_parents) and f in clusters.leaves
        if cluster and obs_parents and present is not False:
            #  the parents the modality reads outside the cluster's table join it for the rest
            #  of the tick, so later evidence on the factor reaches them
            clusters.extend(out, f, obs_parents)
        # a switching modality on a factor held with no parent, whose mode parents include a
        # cluster's own parents, reads them from that cluster's joint and sends its message back
        # into it (the first such cluster, the other mode parents appended to its table); on a
        # leaf, through the leaf's cluster
        via = (
            clusters.leaves[f][0]
            if leaf
            else None
            if cluster or not obs_parents or any(g >= s for g in obs_parents)
            else next(
                (h for h, own in clusters.own.items() if any(g in own for g in obs_parents)),
                None,
            )
        )
        if via is not None and present is not False:
            clusters.extend(out, via, obs_parents)
        leaf_norm = None
        if leaf and present is not False:
            #  the leaf's table takes the parents it does not hold before the update, whether or
            #  not a run-time flag then keeps it, so the factor has one shape either way; the
            #  messages' normalisers belong to the tick's evidence under either branch
            leaf_norm = clusters.grow_leaf(out, f, obs_parents)
            if present is not True:
                closing_terms.append(leaf_norm)
                leaf_norm = jnp.zeros_like(leaf_norm)
        before = None
        if present is not True:
            before = list(out)
            if obs_parents:
                #  the switching update brings the factor to the static budget, so its
                #  absence must leave the factor at the SAME shape: the prior, brought to the
                #  budget
                if cluster:
                    before[f] = fit_mode_mixture(
                        before[f],
                        system._mixture_k_of(f),
                        system._mixture_surplus_of(f),
                        group_parents=len(clusters.own[f]),
                    )
                elif not leaf:  # a leaf is at the budget already
                    before[f] = _hybrid.pad_mixture(before[f], system._mixture_k_of(f))
            if present is False:
                out = before  # statically absent: the factors keep their priors
                continue
        if neural:
            #  linearised at the belief the factor holds now, per component and, with
            #  state mode parents, per mode configuration (``(K, M, ...)``)
            lin_H, lin_c, lin_R, _ = _observation_model(
                system, a, m, out[f], out, priors, families, s, present
            )
        if obs_parents and (cluster or leaf):
            #  a cluster factor or a leaf: each (component, configuration of its table) pair is
            #  scored under the modality mode the configuration reads. A cluster's pairs are
            #  reduced within each configuration of the factor's own mode parents and every
            #  parent in the table takes its marginal (mixture-filtering.md, the note of
            #  2026-11-28); a leaf's are brought to the budget as at its first switching update
            #  and its cluster takes the message
            if cluster:
                log_norm, _ = clusters.begin(out, f)
                table = clusters.parents[f]
            else:
                log_norm, table = leaf_norm, clusters.leaves[f][1]
                separator = clusters.separators[f]
            q = out[f]
            mode_of = configuration_map(q.parent_sizes, tuple(table.index(g) for g in obs_parents))
            n_obs = math.prod(out[g].probs.shape[-1] for g in obs_parents)
            if neural:
                H, c, R_chol = lin_H, lin_c, lin_R
            else:
                H = _per_mode(a.H, n_obs, 2)
                c = _per_mode(a.c, n_obs, 1)
                R_chol = _per_mode(a.R_chol, n_obs, 2)
            grown, log_ev[m], mode_log_ev[m] = grow_mode_mixture_switching(
                q, H, c, R_chol, observations[m], mode_of
            )
            log_ev[m] = log_ev[m] + log_norm
            pre_reduce[m] = _by_modality_mode(grown, mode_of, n_obs)
            if leaf:
                pairs = MixtureGaussian(
                    log_weights=grown.log_weights, means=grown.means, chols=grown.chols
                )
                out[f] = _leaf_at_budget(pairs, q.parent_sizes, system._mixture_k_of(f))
                log_ev[m] = log_ev[m] + clusters.send_leaf(out, f, separator, present)
                out, log_ev[m] = _present_select(present, out, before, log_ev[m])
                evidence_terms[m] = log_ev[m]
                continue
            n_own = len(clusters.own[f])
            n_groups = math.prod(q.parent_sizes[:n_own])
            k_f, surplus_f = system._mixture_k_of(f), system._mixture_surplus_of(f)
            per = -(-k_f // n_groups) + surplus_f
            if surplus_f == 0 and q.banked_parents >= n_own and q.num_components <= n_groups * per:
                # the cluster lies in banks over its own parents (canonical_cluster's
                # invariant): a configuration's live candidates are at most its slots' worth of
                # components times the appended parents' configurations, so they are kept in
                # grow order and merged by Runnalls only past the slots; any candidate past that
                # count is folded and its mass reported, zero while the invariant holds
                out[f], folded[m] = reduce_mode_mixture(
                    group_leading(grown, n_groups),
                    k_f,
                    per,
                    group_parents=n_own,
                    in_order=True,
                    grow_layout=True,
                    live_cap=per * (q.num_configurations // n_groups),
                )
            else:
                # no layout known, or a surplus: Runnalls within each configuration over all
                # its candidates, then (with a surplus) across configurations
                out[f], folded[m] = reduce_mode_mixture(
                    group_leading(grown, n_groups),
                    k_f,
                    per,
                    group_parents=n_own,
                    grow_layout=True,
                )
            clusters.publish(out, f, present)
            out, log_ev[m] = _present_select(present, out, before, log_ev[m])
            if present is not True:
                folded[m] = jnp.where(present, folded[m], jnp.zeros_like(folded[m]))
            evidence_terms[m] = log_ev[m]
            continue
        if obs_parents:
            # Switching observation: grow the factor to K*M and read the mode message from the
            # grown weights before reducing (mixture-filtering.md Guidance)
            q = out[f]
            if via is not None:
                log_norm, _ = clusters.begin(out, via)
                mode_lp, via_of = clusters.joint_over(out, via, obs_parents)
            else:
                mode_lp = _hybrid._mode_log_weights(tuple(out[g] for g in obs_parents))
            if neural:
                grown, per_mode_ev, ll_km = condition_mixture_switching_components(
                    q, lin_H, lin_c, lin_R, observations[m], mode_lp, per_component=True
                )
            else:
                grown, per_mode_ev, ll_km = condition_mixture_switching_components(
                    q, a.H, a.c, a.R_chol, observations[m], mode_lp
                )
            if via is not None:
                out[via], _ = condition_mode_mixture_discrete(out[via], per_mode_ev[via_of])
                clusters.publish(out, via, present)
                log_ev[m] = jax.scipy.special.logsumexp(mode_lp + per_mode_ev) + log_norm
            else:
                updated = switching_mode_message(tuple(out[g] for g in obs_parents), per_mode_ev)
                for g, q_mode in zip(obs_parents, updated, strict=True):
                    out[g] = q_mode
                clusters.moved(*obs_parents)
                log_ev[m] = jax.scipy.special.logsumexp(mode_lp + per_mode_ev)
            pre_reduce[m], mode_log_ev[m] = grown, per_mode_ev
            if via is not None:
                #  the factor stays a leaf of the cluster for the rest of the tick, held with
                #  the modality's parents; where the modality is absent, independent of them
                sizes = tuple(
                    out[via].parent_sizes[clusters.parents[via].index(g)] for g in obs_parents
                )
                out[f] = _leaf_at_budget(grown, sizes, system._mixture_k_of(f))
                if before is not None:
                    before[f] = ModeMixtureGaussian.independent(before[f], mode_lp, sizes)
                clusters.open_leaf(out, f, via, obs_parents, mode_lp, present)
            else:
                out[f] = _hybrid.pad_mixture(grown, system._mixture_k_of(f))
            out, log_ev[m] = _present_select(present, out, before, log_ev[m])
            evidence_terms[m] = log_ev[m]
            continue
        if neural:
            #  one mode configuration; the noise is a DiagonalNoise, sliced leaf by leaf
            H, c, R_chol = jax.tree.map(lambda x: x[:, 0], (lin_H, lin_c, lin_R))
            if families[f] != _hybrid.MIXTURE:
                H, c, R_chol = jax.tree.map(lambda x: x[0], (H, c, R_chol))
        elif families[f] != _hybrid.MIXTURE:
            H, c = a.H, a.c
            R_chol = a.R_chol_at(out[f].loc) if a.noise_map else a.R_chol
        else:
            H, c = a.H, a.c
            R_chol = a.R_chol_at(out[f].means) if a.noise_map else a.R_chol
        if families[f] != _hybrid.MIXTURE:
            out[f], log_ev[m] = condition(out[f], H, c, R_chol, observations[m])
            out, log_ev[m] = _present_select(present, out, before, log_ev[m])
            evidence_terms[m] = log_ev[m]
            continue
        if cluster:
            out[f], log_ev[m], mode_log_ev[m] = _condition_cluster(
                clusters, out, f, H, c, R_chol, observations[m]
            )
            clusters.publish(out, f, present)
        elif f in clusters.leaves:
            log_ev[m] = clusters.update_leaf(
                out, f, _leaf_condition(H, c, R_chol, observations[m]), present
            )
        else:
            out[f], log_ev[m] = _condition_mixture(
                system, out, f, H, c, R_chol, observations[m], f"modality {mods[m]!r}"
            )
        out, log_ev[m] = _present_select(present, out, before, log_ev[m])
        evidence_terms[m] = log_ev[m]
    for ms in measurements:
        if ms.kind != _amortized.GAUSSIAN_KIND:
            continue
        # a Gaussian measurement of the factor through the identity map, applied after every
        # modality's update so it multiplies the posterior the tick's evidence has left
        f, present = ms.factor, ms.present
        d = ms.loc.shape[-1]
        R_chol = jnp.diag(ms.scale)
        H, c = jnp.eye(d, dtype=R_chol.dtype), jnp.zeros(d, R_chol.dtype)
        before = None if present is True else list(out)
        if f in clusters:
            out[f], log_z, _ = _condition_cluster(clusters, out, f, H, c, R_chol, ms.loc)
            clusters.publish(out, f, present)
        elif f in clusters.leaves:
            log_z = clusters.update_leaf(out, f, _leaf_condition(H, c, R_chol, ms.loc), present)
        elif families[f] == _hybrid.MIXTURE:
            out[f], log_z = _condition_mixture(
                system, out, f, H, c, R_chol, ms.loc, f"recognition entry {ms.variable!r}"
            )
        else:
            out[f], log_z = condition(out[f], H, c, R_chol, ms.loc)
        out, log_z = _present_select(present, out, before, log_z)
        if detail:
            expect = (
                _amortized.mixture_message_expectation
                if families[f] == _hybrid.MIXTURE
                else _amortized.gaussian_message_expectation
            )(out[f], ms.loc, ms.scale)
            term = -log_z + expect
            message_terms.append(term if present is True else jnp.where(present, term, 0.0))
            message_log_z[f"recognition:{ms.variable}"] = log_z
    closing_terms.extend(clusters.close(out))
    if detail:
        _categorical_terms(rows, row_pre, out, pos, message_terms, message_log_z)
        for m in sorted(covered):
            a = params.likelihood[m]
            present = True if masks is None else masks[m]
            term = jnp.zeros((), tree_float_dtype((a, out)))  # an absent modality's term
            if present is not False:
                term = expected_nll(
                    system, a, m, observations[m], out, priors, families, s, present
                )
                term = term if present is True else jnp.where(present, term, 0.0)
                message_terms.append(term)
            covered_terms[mods[m]] = term
    return tuple(out), _detail()


def _absent_unsupplied(
    system, observations: tuple, present: tuple[bool | Array, ...] | None
) -> tuple[bool | Array, ...] | None:
    """``present`` (one flag per modality, or ``None`` for all) with every modality that was
    given no datum (``None``, or a generated variable's key left out) flagged absent: its slot
    is not clamped and learns nothing that tick."""
    unsupplied = [m for m, datum in enumerate(observations) if datum is None]
    if not unsupplied:
        return present
    flags = list(system._present(present, len(observations)) or [True] * len(observations))
    for m in unsupplied:
        flags[m] = False
    return tuple(flags)


def _present(
    present: tuple[bool | Array, ...] | Array | None, n_mods: int
) -> tuple[bool | Array, ...] | None:
    """``present`` as one flag per modality: Python bools static, anything else a 0-d
    bool."""
    if present is None:
        return None
    if isinstance(present, tuple | list):
        flags = tuple(present)
    else:
        present = jnp.asarray(present)
        if present.shape != (n_mods,):
            raise ValueError(
                f"present has shape {present.shape} but this System has {n_mods} modalities; "
                f"pass one flag per modality, shape ({n_mods},)"
            )
        flags = tuple(present[m] for m in range(n_mods))
    if len(flags) != n_mods:
        raise ValueError(f"present has {len(flags)} entries for {n_mods} modalities")
    return tuple(f if isinstance(f, bool) else jnp.asarray(f, bool) for f in flags)


def predict_beliefs(
    system,
    params: SystemParams,
    beliefs: Mapping[str, Belief],
    policy: Array,
    key: Array | None = None,
) -> list[dict[str, Belief]]:
    params = system._params_in(params, "predict_beliefs")
    steps = _predict_beliefs(
        system,
        params,
        system._beliefs_in(params, beliefs, "predict_beliefs"),
        policy,
        key,
        "predict_beliefs",
    )
    plan = jnp.asarray(policy)
    return [
        system._beliefs_out(
            params, b, sensed=system._sensed_predictions(params, plan[t], "predict_beliefs")
        )
        for t, b in enumerate(steps)
    ]


def _predict_beliefs(
    system,
    params: SystemParams,
    beliefs: tuple[Belief, ...],
    policy: Array,
    key: Array | None = None,
    face: str = "this face",
) -> list[tuple[Belief, ...]]:
    """:meth:`predict_beliefs` over the positional belief tuple."""
    params = system._p(params)
    policy = system._check_plan(policy, "policy", params)
    if policy.ndim != 2:
        raise ValueError(
            f"policy must be a single (horizon, ·) plan, got {policy.shape}: one column per "
            "control node"
        )
    horizon = policy.shape[0]
    if horizon == 0:
        return []
    keys = None if key is None else jax.random.split(key, horizon)
    # The first step runs unrolled: it brings the carry to its canonical
    # form (mixture factors padded to ``mixture_k``), which the scan needs fixed.
    first = system._update_empirical_prior(
        params, beliefs, policy[0], key=None if keys is None else keys[0], face=face
    )
    if horizon == 1:
        return [first]

    def step(carry, xs):
        action, k_t = xs
        pushed = system._update_empirical_prior(params, carry, action, key=k_t, face=face)
        return pushed, pushed

    _, rest = jax.lax.scan(step, first, (policy[1:], None if keys is None else keys[1:]))

    def at(t: int) -> tuple[Belief, ...]:
        return jax.tree_util.tree_map(lambda a: a[t], rest)

    return [first, *(at(t) for t in range(horizon - 1))]


def update_empirical_prior(
    system,
    params: SystemParams,
    beliefs: Mapping[str, Belief],
    action: Mapping[str, Array],
    key: Array | None = None,
) -> dict[str, Belief]:
    params = system._params_in(params, "update_empirical_prior")
    names = system._names(params)
    positional = keyed.actions_in(names, action, "update_empirical_prior")
    pushed = system._update_empirical_prior(
        params,
        system._beliefs_in(params, beliefs, "update_empirical_prior"),
        positional,
        key=key,
        face="update_empirical_prior",
    )
    return system._beliefs_out(
        params, pushed, sensed=system._sensed_predictions(params, positional)
    )


def _update_empirical_prior(
    system,
    params: SystemParams,
    beliefs: tuple[Belief, ...],
    action: Array | None,
    key: Array | None = None,
    face: str = "this face",
) -> tuple[Belief, ...]:
    """:meth:`update_empirical_prior` over the positional tuple and the positional action
    (one level per control node, the flat float vector of an all-continuous space, or a
    mixed space's :class:`~hybrid_aif.controls.ControlStep`; ``None`` for a rollout with no
    action parent)."""
    params = system._p(params)
    if system._is_amortized(params):
        system._refuse_sensed(face)
        system._validate(params, face)
        structure = system._amortized_structure(params, face)
        return _amortized.predict(
            params.transition,
            system._B,
            structure.families,
            system._ctl(face),
            system._num_controls(params, face),
            system._control_layout(params),
            tuple(beliefs),
            action,
            key,
        )
    if not system._is_hybrid(params):
        validation._validate_table_arity(system, params, system._facs)
        if params.control or not system._table.default_wiring:
            system._validate(
                params, face
            )  # a box on a table's node raises; shared-control tables checked
        pushed = expected_states(beliefs, params.transition, action, system._B, system._table)
        return pushed if key is None else _sample.collapse_beliefs(pushed, key)
    system._validate(params, face)
    families = system._families(params)
    transition = _hybrid.make_transition(
        params.transition,
        system._B,
        families,
        system._mixture_per_factor("mixture_k"),
        system._mixture_per_factor("mixture_schedule"),
        table=system._table,
        space=system._space(params),
        mixture_surplus=system._mixture_per_factor("mixture_surplus"),
        cells=system._cell_parents(),
    )
    clusters = system._mode_clusters(families)
    pushed = transition(
        _hybrid.prepare_beliefs(
            beliefs,
            families,
            system._mixture_per_factor("mixture_k"),
            clusters,
            system._mixture_per_factor("mixture_surplus"),
        ),
        action,
    )
    return pushed if key is None else _sample.collapse_beliefs(pushed, key, clusters)
