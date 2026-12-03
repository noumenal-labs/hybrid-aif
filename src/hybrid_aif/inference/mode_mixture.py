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
:func:`~hybrid_aif.distributions.mode_mixture.reduce_mode_mixture` brings it back. The functions
take one belief (no batch axes) unless they say otherwise; ``jax.vmap`` maps them over a batch.
"""

import math

import jax.numpy as jnp
import numpy as np
from jax import Array

from hybrid_aif.distributions.categorical import Categorical
from hybrid_aif.distributions.gaussian import Gaussian
from hybrid_aif.distributions.mode_mixture import ModeMixtureGaussian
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
    :func:`extend_mode_mixture`). Each (component ``z``, configuration ``c``) pair becomes
    component ``z · M + c`` with weight ``q(z) q(c | z) N(y; H_j μ_z + c_j, S_zj)``, ``j =
    mode_of[c]``, the Kalman posterior under model ``j``, and the one-hot table at ``c``. Returns

    - the grown belief, ``K · M`` components, log-weights normalised (a pair of weight zero is
      dead);
    - the log evidence ``log p(y)``, exact;
    - ``mode_log_evidence`` ``(P,)``: ``log p(y | j)``, the configurations reading model ``j``
      at their belief given ``j``; ``-inf`` where no configuration reading ``j`` has belief.
    """
    mode_of = np.asarray(mode_of)
    n_conf, n_obs = q.num_configurations, H.shape[0]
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
    )
