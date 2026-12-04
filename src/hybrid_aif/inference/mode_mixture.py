"""Bayesian updates and read-outs of a mixture whose components carry mode tables.

The belief is ``q(z, c, x) = q(z) q(c | z) q(x | z)`` over a component index ``z``, the
configuration ``c`` of the factor's own categorical mode parents and its state ``x``. Each
update is Bayes' rule on that form:

- Gaussian evidence ``y = H x + c + eps`` (one observation model): each component's Kalman
  condition, ``q(z) ∝ q(z) N_z(y)``; the tables are unchanged.
- Discrete evidence ``ℓ(c)`` over the configurations: ``q(z) ∝ q(z) Σ_c q(c | z) ℓ(c)`` and
  ``q(c | z) ∝ q(c | z) ℓ(c)``; ``x`` is unchanged.
- Switching Gaussian evidence, the observation model chosen by the configuration: each
  (component, configuration) pair becomes a component, of weight ``q(z) q(c | z) N_zc(y)``,
  Kalman-conditioned under its configuration's model, with the one-hot table at ``c``.
- Prediction, the configuration moving by ``T(c' | c)`` and ``x`` by the dynamics of the new
  configuration: each (component, new configuration) pair becomes a component of weight
  ``q(z) Σ_c q(c | z) T(c' | c)``, with the one-hot table at ``c'``.

The two grows multiply the component count by ``M``;
:func:`~hybrid_aif.distributions.mode_mixture.reduce_mode_mixture` brings it back
(:func:`group_leading` lays a grow out for a reduction grouped by the leading parents,
:func:`fit_mode_mixture` brings any belief to a budget). The belief and the parents' own
categorical beliefs agree by messages: :func:`absorb_parent_beliefs` brings the belief up to date
with newer beliefs about its parents, and :func:`mode_marginals` gives the beliefs it implies.
:func:`pair_log_weights` weighs a switching modality's (component, mode) pairs. The functions
take one belief (no batch axes) unless they say otherwise; ``jax.vmap`` maps them over a batch.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from hybrid_aif.distributions.categorical import Categorical
from hybrid_aif.distributions.gaussian import Gaussian
from hybrid_aif.distributions.mixture import MixtureGaussian
from hybrid_aif.distributions.mode_mixture import ModeMixtureGaussian, reduce_mode_mixture
from hybrid_aif.inference.linear_gaussian import condition, predict
from hybrid_aif.inference.mixture_filter import (
    _log_matmul,
    _log_softmax,
    _logsumexp,
    _marginals,
    condition_mixture_components,
)

# ------------------------------------------------------------------------------- read-outs


def mode_joint_log_probs(q: ModeMixtureGaussian) -> Array:
    """The joint mode belief ``log q(c) = log Σ_z q(z) q(c | z)``, ``(..., M)``, normalised.
    Batch axes broadcast."""
    lw = _log_softmax(q.log_weights, axis=-1)
    return _log_matmul(lw[..., None, :], q.mode_log_probs)[..., 0, :]


def mode_marginals(q: ModeMixtureGaussian) -> tuple[Categorical, ...]:
    """Each parent's marginal of :func:`mode_joint_log_probs`, one :class:`Categorical` per
    parent in ``parent_sizes`` order. Batch axes broadcast."""
    return _marginals(mode_joint_log_probs(q), q.parent_sizes)


def configuration_moments(q: ModeMixtureGaussian) -> tuple[Array, Array, Array]:
    """Per configuration ``c``: its mass ``q(c)``, ``(..., M)``, and the mean ``(..., M, d)`` and
    covariance ``(..., M, d, d)`` of ``p(x | c) ∝ Σ_z q(z) q(c | z) q(x | z)``. A configuration
    with no mass has a zero mean and covariance. Batch axes broadcast."""
    w = jnp.exp(_log_softmax(q.log_weights, axis=-1))
    table = jnp.exp(q.mode_log_probs)
    mass = jnp.einsum("...k,...km->...m", w, table)
    safe = jnp.where(mass > 0, mass, 1.0)
    resp = jnp.where(mass[..., None, :] > 0, w[..., :, None] * table / safe[..., None, :], 0.0)
    mean = jnp.einsum("...km,...kd->...md", resp, q.means)
    covs = q.chols @ jnp.swapaxes(q.chols, -1, -2)
    dev = q.means[..., None, :, :] - mean[..., :, None, :]  # (..., M, K, d)
    cov = jnp.einsum("...km,...kij->...mij", resp, covs) + jnp.einsum(
        "...km,...mki,...mkj->...mij", resp, dev, dev
    )
    return mass, mean, cov


# ------------------------------------------------------------------------------- the table


def extend_mode_mixture(q: ModeMixtureGaussian, log_probs: Array) -> ModeMixtureGaussian:
    """Append a parent the belief does not hold, independent of ``z``, ``c`` and ``x`` at the
    belief ``log_probs`` ``(..., E)`` (normalised here): ``q(c, e | z) = q(c | z) q(e)``, the new
    parent last in the configuration order. Batch axes broadcast."""
    log_e = _log_softmax(jnp.asarray(log_probs, q.mode_log_probs.dtype), axis=-1)
    table = q.mode_log_probs[..., :, :, None] + log_e[..., None, None, :]
    k, m, e = q.num_components, q.num_configurations, log_e.shape[-1]
    return ModeMixtureGaussian(
        log_weights=q.log_weights,
        means=q.means,
        chols=q.chols,
        mode_log_probs=table.reshape(table.shape[:-3] + (k, m * e)),
        parent_sizes=(*q.parent_sizes, e),
        banked_parents=q.banked_parents,
    )


def sum_out_parent(q: ModeMixtureGaussian, parent: int) -> ModeMixtureGaussian:
    """Marginalise parent ``parent`` (its position in ``parent_sizes``) out of every mode table:
    ``q(c_rest | z) = Σ_{c_parent} q(c | z)``. Batch axes broadcast."""
    sizes = q.parent_sizes
    n = len(sizes)
    if not 0 <= parent < n:
        raise ValueError(f"sum_out_parent: parent {parent} of {n}")
    table = q.mode_log_probs.reshape(q.mode_log_probs.shape[:-1] + sizes)
    table = _logsumexp(table, axis=parent - n)
    rest = sizes[:parent] + sizes[parent + 1 :]
    return ModeMixtureGaussian(
        log_weights=q.log_weights,
        means=q.means,
        chols=q.chols,
        mode_log_probs=table.reshape(q.log_weights.shape + (math.prod(rest),)),
        parent_sizes=rest,
        banked_parents=min(q.banked_parents, parent),
    )


# ------------------------------------------------------------------------------- updates


def condition_mode_mixture(
    q: ModeMixtureGaussian, H: Array, c: Array, R_chol: Array, y: Array
) -> tuple[ModeMixtureGaussian, Array]:
    """Condition on ``y = H x + c + eps``, ``eps ~ N(0, R_chol R_cholᵀ)``, an observation model
    that does not depend on the configuration: each component's Kalman condition at weight
    ``q(z) N(y; H μ_z + c, H Σ_z Hᵀ + R)``, the tables unchanged. Returns ``(posterior,
    log_evidence)``, the log evidence ``log p(y)`` exact. Batch axes broadcast."""
    post, log_evidence, _ = condition_mixture_components(q, H, c, R_chol, y)
    return _with_table(post.log_weights, post.means, post.chols, q), log_evidence


def condition_mode_mixture_discrete(
    q: ModeMixtureGaussian, log_likelihood: Array
) -> tuple[ModeMixtureGaussian, Array]:
    """Condition on discrete evidence of log-likelihood ``log ℓ(c)`` ``(..., M)`` over the
    configurations: ``q(z) ∝ q(z) Σ_c q(c | z) ℓ(c)``, ``q(c | z) ∝ q(c | z) ℓ(c)``, ``x``
    unchanged. A component the evidence rules out takes weight zero and keeps its table.
    Returns ``(posterior, log_evidence)``, ``log Σ_c q(c) ℓ(c)``. Batch axes broadcast."""
    log_lik = jnp.asarray(log_likelihood, q.mode_log_probs.dtype)
    lw = _log_softmax(q.log_weights, axis=-1)
    per_slot = _log_matmul(q.mode_log_probs, log_lik[..., :, None])[..., 0]  # (..., K)
    joint = lw + per_slot
    log_evidence = _logsumexp(joint, axis=-1)
    post_lw = _log_softmax(joint, axis=-1)
    ruled_out = jnp.isneginf(per_slot)[..., None]
    table = jnp.where(
        ruled_out, q.mode_log_probs, _log_softmax(q.mode_log_probs + log_lik[..., None, :])
    )
    return _with_table(post_lw, q.means, q.chols, q, table), log_evidence


def absorb_parent_beliefs(
    q: ModeMixtureGaussian, parents: tuple[int, ...], log_beliefs: tuple[Array, ...]
) -> tuple[ModeMixtureGaussian, Array]:
    """Bring the belief up to date with newer beliefs about some of its parents.

    ``parents`` are positions in ``parent_sizes`` and ``log_beliefs`` the newer log-beliefs
    ``log q_g`` ``(..., size_g)`` about them. The belief absorbs the discrete evidence
    ``ℓ(c) = Π_g q_g(c_g) / W_g(c_g)``, ``W_g`` its own marginal for parent ``g``
    (:func:`mode_marginals`), a level it gives no mass contributing zero
    (:func:`condition_mode_mixture_discrete`): with one parent its marginal for that parent is
    then ``q_g`` on the levels it gives mass, and with beliefs equal to its marginals it is
    unchanged. Returns ``(belief, log_normaliser)``, ``log Σ_c q(c) ℓ(c)``: zero for one parent
    whose every level with belief has mass, lowered by the log of the belief mass on levels it
    gives none. Batch axes broadcast."""
    if not parents:
        return q, jnp.zeros(q.batch_shape, q.mode_log_probs.dtype)
    sizes = q.parent_sizes
    n = len(sizes)
    marginals = mode_marginals(q)
    dtype = q.mode_log_probs.dtype
    log_lik = jnp.zeros(q.batch_shape + sizes, dtype)
    for g, log_b in zip(parents, log_beliefs, strict=True):
        w_g = marginals[g].log_probs
        empty = jnp.isneginf(w_g)
        ratio = jnp.where(empty, -jnp.inf, jnp.asarray(log_b, dtype) - jnp.where(empty, 0.0, w_g))
        shape = [1] * n
        shape[g] = sizes[g]
        log_lik = log_lik + ratio.reshape(ratio.shape[:-1] + tuple(shape))
    return condition_mode_mixture_discrete(
        q, log_lik.reshape(log_lik.shape[: log_lik.ndim - n] + (q.num_configurations,))
    )


def configuration_map(sizes: tuple[int, ...], positions: tuple[int, ...]) -> np.ndarray:
    """``(M,)``: the joint configuration of the parents at ``positions`` (row-major in that
    order) of each configuration of parents of ``sizes`` (row-major). Static."""
    m = math.prod(sizes)
    if not positions:
        return np.zeros(m, int)
    grid = np.stack(np.unravel_index(np.arange(m), sizes), axis=-1).reshape(m, len(sizes))
    return np.ravel_multi_index(tuple(grid[:, p] for p in positions), [sizes[p] for p in positions])


def pair_log_weights(q: ModeMixtureGaussian, parents: tuple[int | Array, ...]) -> Array:
    """The ``(K, M_P)`` log-weight of each (component, joint configuration of ``parents``) pair.

    ``parents`` are a modality's categorical parents in its order: an ``int`` is a parent the
    belief holds (its position in ``parent_sizes``), an array the log-belief ``(n,)`` of a
    parent outside it. The weight is ``q(z)`` times ``Σ_c q(c | z)`` over the configurations
    that agree with the pair on the held parents, times the beliefs of the parents outside.
    Normalised over both axes. Unbatched."""
    held = tuple(p for p in parents if isinstance(p, int))
    sizes = q.parent_sizes
    dtype = q.mode_log_probs.dtype
    lw = _log_softmax(q.log_weights, axis=-1)
    if held:
        to_held = configuration_map(sizes, held)
        n_held = math.prod(sizes[p] for p in held)
        reads = jnp.asarray(
            np.where(to_held[:, None] == np.arange(n_held)[None, :], 0.0, -np.inf), dtype
        )
        log_held = _log_matmul(q.mode_log_probs, reads)  # (K, n_held)
    else:
        log_held = jnp.zeros((q.num_components, 1), dtype)
    # the joint over (held, outside) parents, then the modality's order
    out_sizes = [sizes[p] for p in held]
    joint = log_held.reshape((q.num_components, *out_sizes))
    for p in parents:
        if isinstance(p, int):
            continue
        log_b = jnp.asarray(p, dtype)
        joint = joint[..., None] + log_b.reshape((1,) * joint.ndim + (-1,))
        out_sizes.append(log_b.shape[-1])
    order_held = [i for i, p in enumerate(parents) if isinstance(p, int)]
    order_out = [i for i, p in enumerate(parents) if not isinstance(p, int)]
    position = order_held + order_out  # the joint's axes, in the modality's positions
    perm = [0] + [1 + position.index(i) for i in range(len(parents))]
    joint = jnp.transpose(joint, perm).reshape(q.num_components, -1)
    return lw[:, None] + joint


def grown_mode_mixture(m: MixtureGaussian, parent_sizes: tuple[int, ...]) -> ModeMixtureGaussian:
    """A component-major grown mixture (slot ``s`` produced under configuration ``s % M`` of
    parents of ``parent_sizes``, as :func:`~hybrid_aif.inference.mixture_rollout.propagate`
    leaves it) as the belief whose slot ``s`` has the one-hot table at ``s % M``. Batch axes
    broadcast through."""
    sizes = tuple(int(s) for s in parent_sizes)
    n_conf = math.prod(sizes)
    n = m.num_components
    if n % n_conf:
        raise ValueError(f"grown_mode_mixture: {n} grown components over {n_conf} configurations")
    table = _one_hot_tables(n // n_conf, n_conf, m.means.dtype)
    return ModeMixtureGaussian(
        log_weights=m.log_weights,
        means=m.means,
        chols=m.chols,
        mode_log_probs=jnp.broadcast_to(table, m.batch_shape + table.shape),
        parent_sizes=sizes,
        banked_parents=len(sizes),
    )


def split_configurations(q: ModeMixtureGaussian) -> ModeMixtureGaussian:
    """The same belief with every (component, configuration) pair a component: component
    ``z · M + c`` of weight ``q(z) q(c | z)``, ``q(x | z)``'s moments and the one-hot table at
    ``c``, the layout :func:`~hybrid_aif.distributions.mode_mixture.reduce_mode_mixture` takes.
    Unbatched."""
    k, n_conf, d = q.num_components, q.num_configurations, q.dim
    lw = _log_softmax(q.log_weights, axis=-1)[:, None] + q.mode_log_probs
    order = np.repeat(np.arange(k), n_conf)
    return ModeMixtureGaussian(
        log_weights=_log_softmax(lw.reshape(k * n_conf), axis=-1),
        means=q.means[order].reshape(k * n_conf, d),
        chols=q.chols[order].reshape(k * n_conf, d, d),
        mode_log_probs=_one_hot_tables(k, n_conf, lw.dtype),
        parent_sizes=q.parent_sizes,
        banked_parents=len(q.parent_sizes),
    )


def group_leading(grown: ModeMixtureGaussian, n_groups: int) -> ModeMixtureGaussian:
    """A grown belief (slot ``z · M + u``, as the grows here leave it) laid out for a reduction
    grouped by the configuration ``o`` of its first parents, ``n_groups`` of them, ``u = o · E +
    e``: slot ``(z · E + e) · G + o`` holds the candidate of slot ``z · M + o · E + e``, so
    :func:`~hybrid_aif.distributions.mode_mixture.reduce_mode_mixture` with ``group_parents``
    groups the candidates by ``o``. Unchanged when the first parents are all of them. Unbatched."""
    m = grown.num_configurations
    e = m // n_groups
    if e == 1:
        return grown
    k = grown.num_components // m
    perm = (
        np.arange(k)[:, None, None] * m
        + np.arange(n_groups)[None, None, :] * e
        + np.arange(e)[None, :, None]
    ).reshape(-1)
    return ModeMixtureGaussian(
        log_weights=grown.log_weights[perm],
        means=grown.means[perm],
        chols=grown.chols[perm],
        mode_log_probs=grown.mode_log_probs[perm],
        parent_sizes=grown.parent_sizes,
        banked_parents=grown.banked_parents,
    )


def fit_mode_mixture(
    q: ModeMixtureGaussian, k: int, surplus: int = 0, group_parents: int | None = None
) -> ModeMixtureGaussian:
    """The belief at exactly ``k`` components: unchanged when it has ``k`` and, without surplus,
    is known to lie in banks over the grouping parents (``banked_parents``); otherwise each
    (component, configuration) pair becomes a component (:func:`split_configurations`) and
    :func:`~hybrid_aif.distributions.mode_mixture.reduce_mode_mixture` brings the pairs to ``k``,
    grouped by the configuration of the first ``group_parents`` parents (all by default), with
    ``surplus`` extra slots per group before its merge across groups; a group whose live pairs
    fit its slots keeps them in pair order, dead ones after. With ``k`` a multiple of
    the group count and no surplus every table of the result is one-hot on the grouping parents,
    group ``g`` at slots ``g · k/G`` onwards, a group with fewer pairs than its slots padded with
    dead ones. Batch axes broadcast through."""
    n_group_parents = len(q.parent_sizes) if group_parents is None else group_parents
    if q.num_components == k and (surplus > 0 or q.banked_parents >= n_group_parents):
        return q
    n_groups = (
        q.num_configurations if group_parents is None else math.prod(q.parent_sizes[:group_parents])
    )
    per = max(1, -(-k // n_groups)) + surplus

    def one(belief: ModeMixtureGaussian) -> ModeMixtureGaussian:
        grown = group_leading(split_configurations(belief), n_groups)
        return reduce_mode_mixture(
            grown,
            k,
            per_configuration=per,
            group_parents=group_parents,
            in_order=True,
            grow_layout=True,
        )[0]

    core = one
    for _ in q.batch_shape:
        core = jax.vmap(core)
    return core(q)


def grow_mode_mixture_switching(
    q: ModeMixtureGaussian,
    H: Array,
    c: Array,
    R_chol: Array,
    y: Array,
    mode_of: np.ndarray,
) -> tuple[ModeMixtureGaussian, Array, Array]:
    """Condition on a switching observation ``y = H_j x + c_j + eps_j``, ``eps_j ~ N(0, R_j
    R_jᵀ)``, whose model ``j`` is read off the configuration.

    ``H`` ``(P, d_obs, d)``, ``c`` ``(P, d_obs)`` and ``R_chol`` ``(P, d_obs, d_obs)`` are the
    modality's ``P`` models, and ``mode_of`` ``(M,)``, static, the model each configuration
    reads (a modality reading some of the parents, or a parent appended by
    :func:`extend_mode_mixture`). They may instead lead with the component axis,
    ``(K, P, ...)``, one model per (component, mode) pair (a neural modality linearised at each
    component's mean; its noise may be a :class:`~hybrid_aif.inference.linear_gaussian.
    DiagonalNoise`). Each (component ``z``, configuration ``c``) pair becomes component
    ``z · M + c`` with weight ``q(z) q(c | z) N(y; H_j μ_z + c_j, S_zj)``, ``j = mode_of[c]``,
    the Kalman posterior under model ``j``, and the one-hot table at ``c``. Returns

    - the grown belief, ``K · M`` components, log-weights normalised (a pair of weight zero is
      dead);
    - the log evidence ``log p(y)``, exact;
    - ``mode_log_evidence`` ``(P,)``: ``log p(y | j)``, the configurations reading model ``j``
      at their belief given ``j``; ``-inf`` where no configuration reading ``j`` has belief.
    """
    mode_of = np.asarray(mode_of)
    n_conf, n_obs = q.num_configurations, c.shape[-2]
    if mode_of.shape != (n_conf,) or mode_of.min() < 0 or mode_of.max() >= n_obs:
        raise ValueError(
            f"grow_mode_mixture_switching: mode_of must map the {n_conf} configurations to the "
            f"{n_obs} models, got shape {mode_of.shape}"
        )
    k, d = q.num_components, q.dim
    comps = Gaussian(loc=q.means[:, None, :], chol=q.chols[:, None, :, :])
    post, log_lik = condition(comps, H, c, R_chol, y[None, None, :])  # (K, P)
    prior = _log_softmax(q.log_weights, axis=-1)[:, None] + q.mode_log_probs  # log q(z, c)
    joint = prior + log_lik[:, mode_of]  # (K, M)
    log_evidence = _logsumexp(joint, axis=(0, 1))
    reads = jnp.where(mode_of[:, None] == np.arange(n_obs)[None, :], 0.0, -jnp.inf).astype(
        joint.dtype
    )  # (M, P): configuration c reads model j
    num = _logsumexp(_logsumexp(joint, axis=0)[:, None] + reads, axis=0)
    den = _logsumexp(_logsumexp(prior, axis=0)[:, None] + reads, axis=0)
    empty = jnp.isneginf(den)
    mode_log_evidence = jnp.where(empty, -jnp.inf, num - jnp.where(empty, 0.0, den))
    grown_lw = _log_softmax(joint.reshape(k * n_conf), axis=-1)
    grown = ModeMixtureGaussian(
        log_weights=grown_lw,
        means=post.loc[:, mode_of].reshape(k * n_conf, d),
        chols=post.chol[:, mode_of].reshape(k * n_conf, d, d),
        mode_log_probs=_one_hot_tables(k, n_conf, joint.dtype),
        parent_sizes=q.parent_sizes,
        banked_parents=len(q.parent_sizes),
    )
    return grown, log_evidence, mode_log_evidence


def grow_mode_mixture_prediction(
    q: ModeMixtureGaussian, log_transition: Array, F: Array, b: Array, Q_chol: Array
) -> ModeMixtureGaussian:
    """One step of prediction: the configuration moves by ``T(c' | c)`` and ``x`` by
    ``x' = F_c' x + b_c' + eps``, ``eps ~ N(0, Q_c' Q_c'ᵀ)``.

    ``log_transition`` ``(M, M)`` is ``log T[c', c]`` (the new configuration first, as a
    :class:`~hybrid_aif.distributions.ConditionalCategorical` table is laid out); ``F``
    ``(M, d, d)``, ``b`` ``(M, d)`` and ``Q_chol`` ``(M, d, r)`` the dynamics of each new
    configuration. Each (component ``z``, new configuration ``c'``) pair becomes component
    ``z · M + c'`` of weight ``q(z) Σ_c q(c | z) T(c' | c)``, the prediction of ``q(x | z)``
    under ``c'``'s dynamics, and the one-hot table at ``c'``. Returns the grown belief, ``K · M``
    components, log-weights normalised.
    """
    k, n_conf = q.num_components, q.num_configurations
    log_t = jnp.asarray(log_transition, q.mode_log_probs.dtype)
    if log_t.shape != (n_conf, n_conf):
        raise ValueError(
            f"grow_mode_mixture_prediction: log_transition must be ({n_conf}, {n_conf}), got "
            f"{log_t.shape}"
        )
    moved = _log_matmul(q.mode_log_probs, log_t.T)  # log Σ_c q(c | z) T(c' | c), (K, M)
    lw = _log_softmax(q.log_weights, axis=-1)[:, None] + moved
    comps = Gaussian(loc=q.means[:, None, :], chol=q.chols[:, None, :, :])
    pred = predict(comps, F, b, Q_chol)  # (K, M)
    d = q.dim
    return ModeMixtureGaussian(
        log_weights=_log_softmax(lw.reshape(k * n_conf), axis=-1),
        means=pred.loc.reshape(k * n_conf, d),
        chols=pred.chol.reshape(k * n_conf, d, d),
        mode_log_probs=_one_hot_tables(k, n_conf, lw.dtype),
        parent_sizes=q.parent_sizes,
        banked_parents=len(q.parent_sizes),
    )


# ------------------------------------------------------------------------------- helpers


def _one_hot_tables(k: int, n_conf: int, dtype) -> Array:
    """``(K · M, M)`` log tables, slot ``s`` one-hot at configuration ``s % M``."""
    one_hot = (np.arange(k * n_conf) % n_conf)[:, None] == np.arange(n_conf)[None, :]
    return jnp.where(one_hot, 0.0, -jnp.inf).astype(dtype)


def _with_table(log_w, means, chols, q: ModeMixtureGaussian, table=None) -> ModeMixtureGaussian:
    return ModeMixtureGaussian(
        log_weights=log_w,
        means=means,
        chols=chols,
        mode_log_probs=q.mode_log_probs if table is None else table,
        parent_sizes=q.parent_sizes,
        banked_parents=q.banked_parents,
    )
