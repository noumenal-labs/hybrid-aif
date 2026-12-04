"""Collapsing a belief onto one draw: the sampled rollout's carry, per family.

The sampled rollout carries one draw from each predicted belief, as a belief of the same family
(a one-hot categorical, a zero-covariance Gaussian, a mixture with one component's point), so
every consumer reads it as any other belief. The amortized code family collapses inside
:func:`hybrid_aif.inference.amortized.predict` instead.

A collapsed belief is a point mass: fine as a carry, but a collapsed Gaussian or mixture has no
finite entropy or KL and cannot be conditioned (no Cholesky factor). A collapsed categorical
keeps finite entropy and KL, its zeros floored at :data:`~hybrid_aif.inference.discrete.LOG_ZERO`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from hybrid_aif.distributions import Categorical, Gaussian, MixtureGaussian, ModeMixtureGaussian
from hybrid_aif.inference.discrete import LOG_ZERO


def collapse(belief: object, key: Array) -> object:
    """One draw from ``belief``, returned as a belief of the same family.

    A raw probability vector collapses to a one-hot vector, a :class:`Categorical` to a one-hot
    :class:`Categorical`, a :class:`Gaussian` to a point mass, a :class:`MixtureGaussian` to one
    component drawn by weight, then its point; a :class:`ModeMixtureGaussian` draws the
    component, then the configuration from its table, then the point, every slot's table one-hot
    at the drawn configuration. Anything else is refused by name.
    """
    if isinstance(belief, ModeMixtureGaussian):
        return _collapse_mode_mixture(belief, key, {})
    if isinstance(belief, Categorical):
        draw = jax.random.categorical(key, belief.logits, axis=-1)
        onehot = jax.nn.one_hot(draw, belief.num_levels, dtype=belief.logits.dtype)
        #  log(0) floored at LOG_ZERO: the probabilities are still exactly one-hot in
        #  float32, and entropy/KL stay finite instead of 0 * -inf
        return Categorical(logits=jnp.maximum(jnp.log(onehot), LOG_ZERO))
    if isinstance(belief, Gaussian):
        return Gaussian(loc=belief.sample(key), chol=jnp.zeros_like(belief.chol))
    if isinstance(belief, MixtureGaussian):
        k_comp, k_point = jax.random.split(key)
        comp = jax.random.categorical(k_comp, belief.log_weights, axis=-1)
        onehot = jax.nn.one_hot(comp, belief.num_components, dtype=belief.means.dtype)
        mean = jnp.einsum("...k,...kd->...d", onehot, belief.means)
        chol = jnp.einsum("...k,...kij->...ij", onehot, belief.chols)
        point = Gaussian(loc=mean, chol=chol).sample(k_point)
        means = jnp.broadcast_to(point[..., None, :], belief.means.shape)
        return MixtureGaussian(
            log_weights=jnp.log(onehot), means=means, chols=jnp.zeros_like(belief.chols)
        )
    if hasattr(belief, "shape"):  # a bare probability vector
        probs = jnp.asarray(belief)
        draw = jax.random.categorical(key, jnp.log(probs), axis=-1)
        return jax.nn.one_hot(draw, probs.shape[-1], dtype=probs.dtype)
    raise TypeError(
        f"cannot collapse a belief of type {type(belief).__name__} onto a draw: the sampled "
        "rollout is defined for Categorical, Gaussian and MixtureGaussian beliefs, probability "
        "vectors, and amortized codes (inference.amortized.predict)"
    )


def _collapse_mode_mixture(q: ModeMixtureGaussian, key: Array, fixed: dict) -> ModeMixtureGaussian:
    """One draw of (component, configuration, state) from ``q``, conditioned on the levels in
    ``fixed`` (parent position to a drawn level): the component by ``q(z) Σ_c q(c | z)`` over the
    configurations that agree with them, the configuration by ``q(c | z)`` on those, then the
    state from the component. Returned as the belief with one live component, its point, and
    every slot's table one-hot at the drawn configuration."""
    k_rest, k_conf = jax.random.split(key)
    sizes = q.parent_sizes
    grid = np.stack(np.unravel_index(np.arange(math.prod(sizes)), sizes), axis=-1)
    grid = grid.reshape(-1, len(sizes))
    agree = jnp.ones((grid.shape[0],), bool)
    for p, level in fixed.items():
        agree = agree & (jnp.asarray(grid[:, p]) == level)
    table = jnp.where(agree, jnp.exp(q.mode_log_probs), 0.0)  # (..., K, M)
    log_w = q.log_weights
    if fixed:
        reach = jnp.sum(table, axis=-1)
        log_w = log_w + jnp.where(reach > 0, jnp.log(jnp.where(reach > 0, reach, 1.0)), -jnp.inf)
    point = collapse(MixtureGaussian(log_weights=log_w, means=q.means, chols=q.chols), k_rest)
    onehot = jax.nn.one_hot(
        jnp.argmax(point.log_weights, axis=-1), q.num_components, dtype=q.means.dtype
    )
    chosen = jnp.einsum("...k,...km->...m", onehot, table)
    log_chosen = jnp.where(chosen > 0, jnp.log(jnp.where(chosen > 0, chosen, 1.0)), -jnp.inf)
    conf = jax.random.categorical(k_conf, log_chosen, axis=-1)
    conf_hot = jax.nn.one_hot(conf, q.num_configurations, dtype=q.means.dtype)
    tables = jnp.broadcast_to(conf_hot[..., None, :], q.mode_log_probs.shape)
    return ModeMixtureGaussian(
        log_weights=point.log_weights,
        means=point.means,
        chols=point.chols,
        mode_log_probs=jnp.where(tables > 0, 0.0, -jnp.inf).astype(q.means.dtype),
        parent_sizes=sizes,
        banked_parents=len(sizes),
    )


def collapse_beliefs(
    beliefs: tuple[object, ...], key: Array, clusters: tuple[tuple[int, ...], ...] = ()
) -> tuple[object, ...]:
    """:func:`collapse` each factor's belief under its own split of ``key``. ``clusters`` gives,
    per factor, the categorical factors its :class:`ModeMixtureGaussian` holds jointly
    (:func:`~hybrid_aif.objectives.hybrid.mode_cluster_parents`): the clusters draw in factor
    order, each conditioned on the levels earlier clusters drew for the parents they share, and
    each of their parents takes the level drawn for it, so the draw is joint on a tree of
    clusters."""
    keys = jax.random.split(key, len(beliefs))
    out = [collapse(b, k) for b, k in zip(beliefs, keys, strict=True)]
    drawn: dict[int, Array] = {}
    for f, own in enumerate(clusters):
        if not own or not isinstance(beliefs[f], ModeMixtureGaussian):
            continue
        fixed = {p: drawn[g] for p, g in enumerate(own) if g in drawn}
        if fixed:
            out[f] = _collapse_mode_mixture(beliefs[f], keys[f], fixed)
        q = out[f]
        conf = jnp.argmax(q.mode_log_probs[..., 0, :], axis=-1)
        levels = jnp.unravel_index(conf, q.parent_sizes) if len(own) > 1 else (conf,)
        for g, level, size in zip(own, levels, q.parent_sizes, strict=True):
            drawn[g] = level
            onehot = jax.nn.one_hot(level, size, dtype=q.means.dtype)
            out[g] = Categorical(logits=jnp.maximum(jnp.log(onehot), LOG_ZERO))
    return tuple(out)
