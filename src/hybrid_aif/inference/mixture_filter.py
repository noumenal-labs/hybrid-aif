"""Gaussian-sum conditioning: exact Bayesian update of a mixture on LG evidence.

Conditioning a :class:`MixtureGaussian` on ``y = H x + c + eps`` is exact and keeps ``K``: each
component gets the exact Kalman ``condition`` and is re-weighted by its marginal likelihood
(the Gaussian-sum filter measurement step, Alspach & Sorenson 1972); dead components stay dead.
Under mode-aligned scheduling, a factor's own mode parents own contiguous banks of its components:
:func:`bank_mode_prior` gives an update's mode prior (the banks' joint brought up to date by the
parents' beliefs), :func:`bank_prior_log_weights` the components' weights under it, and
:func:`bank_evidence_message` the non-switching message to the parents;
:func:`bank_switching_message` and :func:`bank_aligned_posterior` condition such a factor on a
switching observation, and :func:`bank_pair_log_weights` weighs its (component, modality mode)
pairs for a switching observation's predictive. The switching functions condition a mixture
without banks on a mode-dependent observation model.

Design: docs/design/mixture-filtering.md D1, D3, Phase 1.5 addendum
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.nn import log_softmax
from jax.scipy.special import logsumexp

from hybrid_aif.distributions.categorical import Categorical
from hybrid_aif.distributions.gaussian import Gaussian
from hybrid_aif.distributions.mixture import MixtureGaussian
from hybrid_aif.inference.linear_gaussian import condition


def condition_mixture_components(
    m: MixtureGaussian, H: Array, c: Array, R_chol: Array, y: Array
) -> tuple[MixtureGaussian, Array, Array]:
    """:func:`condition_mixture` plus the per-component predictive log-densities.

    Returns ``(posterior, log_evidence, loglik)``: the first two as :func:`condition_mixture`, and
    ``loglik`` the ``(..., K)`` per-component ``log N(y; H mu_j + c, H Sigma_j H^T + R)`` (what
    :func:`observation_loglik` returns), from one Kalman ``condition``.
    """
    # Per-component exact Kalman condition (y broadcast across the K axis).
    post, log_marginal = condition(m.components, H, c, R_chol, y[..., None, :])
    prior_lw = log_softmax(m.log_weights, axis=-1)  # normalize gauge; dead stay -inf
    unnorm_post_lw = prior_lw + log_marginal  # -inf + finite = -inf for dead slots
    log_evidence = logsumexp(unnorm_post_lw, axis=-1)
    posterior = MixtureGaussian(
        log_weights=unnorm_post_lw - log_evidence[..., None],
        means=post.loc,
        chols=post.chol,
    )
    return posterior, log_evidence, log_marginal


def condition_mixture(
    m: MixtureGaussian, H: Array, c: Array, R_chol: Array, y: Array
) -> tuple[MixtureGaussian, Array]:
    """Exact Bayesian update of ``m`` on ``y = H x + c + eps``, ``eps ~ N(0, RR^T)``.

    Returns ``(posterior, log_evidence)``: the ``K``-component mixture of per-component Kalman
    posteriors with log-weights ``log w_j + log N(y; H mu_j + c, H Sigma_j H^T + R)``, renormalized,
    and the exact ``log p(y) = log sum_j w_j N(y; H mu_j + c, S_j)``. Prior weights are normalized
    first, so ``log_evidence`` is gauge-free; dead (``-inf``) components contribute nothing, so both
    outputs are invariant to zero-weight padding. Batch axes broadcast per the distribution
    contract.
    """
    posterior, log_evidence, _ = condition_mixture_components(m, H, c, R_chol, y)
    return posterior, log_evidence


def observation_loglik(m: MixtureGaussian, H: Array, c: Array, R_chol: Array, y: Array) -> Array:
    """Per-component predictive log-density ``log N(y; H mu_j + c, H Sigma_j H^T + R)``.

    Shape ``(..., K)``. Dead components carry a finite padding value; the mode message masks them
    through their ``-inf`` prior log-weight.
    """
    _, ll = condition(m.components, H, c, R_chol, y[..., None, :])
    return ll


def mode_evidence_message(
    mode_beliefs: tuple[Categorical, ...],
    prior_log_weights: Array,
    obs_loglik: Array,
) -> tuple[Categorical, ...]:
    """Update discrete mode belief(s) from mode-aligned per-bank integrated evidence.

    ``mode_beliefs`` is one prior :class:`Categorical` per discrete parent, in declaration order,
    with cardinalities multiplying to ``M``. ``prior_log_weights`` and ``obs_loglik`` are
    ``(..., K)``, laid out as mode-owned contiguous banks (slot ``= config * (K // M) + local``,
    configurations row-major over the parents). The message is
    ``q(mode=cfg) ∝ q_prior(mode=cfg) · p(y | mode=cfg)``, with ``p(y | mode=cfg)`` the bank's
    within-group-normalized evidence, so the prior mode mass enters once. Returns one Categorical
    per parent: exact for a single parent, mean-field marginals otherwise.
    """
    parent_shape = tuple(b.probs.shape[-1] for b in mode_beliefs)
    M = 1
    for s in parent_shape:
        M *= s
    return _mode_marginals(mode_beliefs, mode_bank_evidence(prior_log_weights, obs_loglik, M))


def _logsumexp(x: Array, axis) -> Array:
    """``logsumexp`` over ``axis``, ``-inf`` where every entry is ``-inf``, with a zero (not NaN)
    gradient there."""
    dead = jnp.all(jnp.isneginf(x), axis=axis, keepdims=True)
    out = logsumexp(jnp.where(dead, 0.0, x), axis=axis, keepdims=True)
    return jnp.squeeze(jnp.where(dead, -jnp.inf, out), axis=axis)


def _log_softmax(x: Array, axis: int = -1) -> Array:
    """``log_softmax`` over ``axis``, ``-inf`` throughout a slice that is all ``-inf`` (a bank
    with no mass), with a zero (not NaN) gradient there."""
    dead = jnp.all(jnp.isneginf(x), axis=axis, keepdims=True)
    return jnp.where(dead, -jnp.inf, log_softmax(jnp.where(dead, 0.0, x), axis=axis))


def _log_matmul(log_a: Array, log_b: Array) -> Array:
    """``log(exp(log_a) @ exp(log_b))`` over the last two axes (batch axes broadcast), as one
    contraction of the shifted exponentials: ``-inf`` where every term is zero, with a zero (not
    NaN) gradient there, and rows or columns that are all ``-inf`` allowed."""
    peak_a = jnp.max(log_a, axis=-1, keepdims=True)
    peak_a = jax.lax.stop_gradient(jnp.where(jnp.isfinite(peak_a), peak_a, 0.0))
    peak_b = jnp.max(log_b, axis=-2, keepdims=True)
    peak_b = jax.lax.stop_gradient(jnp.where(jnp.isfinite(peak_b), peak_b, 0.0))
    p = jnp.exp(log_a - peak_a) @ jnp.exp(log_b - peak_b)
    pos = p > 0
    return jnp.where(pos, jnp.log(jnp.where(pos, p, 1.0)), -jnp.inf) + peak_a + peak_b


def _bank_mode_ratio(prior_log_weights: Array, mode_beliefs: tuple[Categorical, ...]) -> Array:
    """``log W(c) + sum_g log (q_g(c_g) / W_g(c_g))``, ``(..., M)``, unnormalised: the
    :func:`bank_mode_prior` before it is normalised, a level with no components at ``-inf``."""
    sizes = tuple(b.probs.shape[-1] for b in mode_beliefs)
    m = math.prod(sizes)
    k = prior_log_weights.shape[-1]
    if k % m != 0:
        raise ValueError(
            f"bank_mode_prior: K={k} is not a multiple of the mode count M={m}; "
            "mode-aligned banks require mixture_k to be a multiple of M"
        )
    batch = prior_log_weights.shape[:-1]
    lw = _log_softmax(prior_log_weights, axis=-1).reshape(batch + (m, k // m))
    log_w = _logsumexp(lw, axis=-1).reshape(batch + sizes)  # the bank joint W(c)
    n = len(sizes)
    out = log_w
    for a, belief in enumerate(mode_beliefs):
        others = tuple(-n + i for i in range(n) if i != a)
        marginal = _logsumexp(log_w, axis=others)  # W_g, (..., size_a)
        empty = jnp.isneginf(marginal)
        ratio = jnp.where(empty, 0.0, belief.log_probs - jnp.where(empty, 0.0, marginal))
        out = out + jnp.expand_dims(ratio, others)
    return out.reshape(batch + (m,))


def bank_mode_prior(prior_log_weights: Array, mode_beliefs: tuple[Categorical, ...]) -> Array:
    """The mode prior ``log W'(c)``, ``(..., M)``, for an update of a mixture in mode-owned banks
    (:func:`mode_bank_evidence`'s layout) whose own mode parents hold ``mode_beliefs``.

    The banks' masses ``W(c)`` are a joint over the parents and the beliefs ``q_g`` their
    marginals, each brought up to date by messages from elsewhere; the prior is the bank joint
    brought up to date by what each parent has learned since:
    ``W'(c) ∝ W(c) · prod_g q_g(c_g) / W_g(c_g)``, ``W_g`` the marginal of ``W`` over parent
    ``g``, a parent level whose banks hold no components contributing zero. With one parent
    ``W' = q`` on the levels that hold components; with beliefs equal to the banks' marginals
    ``W' = W``. Normalised.
    """
    return _log_softmax(_bank_mode_ratio(prior_log_weights, mode_beliefs), axis=-1)


def bank_mode_log_normaliser(
    prior_log_weights: Array, mode_beliefs: tuple[Categorical, ...]
) -> Array:
    """``log sum_c W(c) · prod_g q_g(c_g) / W_g(c_g)``, the normaliser :func:`bank_mode_prior`
    divides by (``W`` normalised). It enters a modality's log evidence. Zero for one parent
    whose every level with belief has components, and for beliefs equal to the banks' marginals;
    a level with belief but no components lowers it by the log of the belief mass that has
    components."""
    return _logsumexp(_bank_mode_ratio(prior_log_weights, mode_beliefs), axis=-1)


def bank_prior_log_weights(
    prior_log_weights: Array, mode_beliefs: tuple[Categorical, ...]
) -> Array:
    """The log-weights ``log W'(c(k)) + log (w_k / W_c(k))`` of a mixture in mode-owned banks
    (:func:`mode_bank_evidence`'s layout): each bank's components keep their within-bank weights
    and the bank takes its configuration's mode prior :func:`bank_mode_prior`. A bank with no
    components, or whose configuration has prior zero, has weight zero (``-inf``)."""
    joint = bank_mode_prior(prior_log_weights, mode_beliefs)  # (..., M)
    m = joint.shape[-1]
    lw = prior_log_weights.reshape(prior_log_weights.shape[:-1] + (m, -1))
    within = _log_softmax(lw, axis=-1)
    return (joint[..., :, None] + within).reshape(prior_log_weights.shape)


def bank_evidence_message(
    prior_log_weights: Array, mode_beliefs: tuple[Categorical, ...], obs_loglik: Array
) -> tuple[tuple[Categorical, ...], Array]:
    """A non-switching LG observation's message to the own mode parents of a mixture in
    mode-owned banks: the joint mode posterior ``∝ W'(c) · p(y | c)`` (:func:`bank_mode_prior`,
    :func:`mode_bank_evidence`), returned as one marginal per parent, and the log evidence
    ``log sum_c W'(c) p(y | c)`` plus :func:`bank_mode_log_normaliser`. ``obs_loglik`` is the
    per-component ``(..., K)``."""
    ratio = _bank_mode_ratio(prior_log_weights, mode_beliefs)  # log W' + its log-normaliser
    joint = ratio + mode_bank_evidence(prior_log_weights, obs_loglik, ratio.shape[-1])
    sizes = tuple(b.probs.shape[-1] for b in mode_beliefs)
    return _marginals(joint, sizes), _logsumexp(joint, axis=-1)


def _marginals(log_joint: Array, sizes: tuple[int, ...]) -> tuple[Categorical, ...]:
    """Each parent's marginal of an unnormalised joint log-density ``(..., M)``, row-major over
    parents of ``sizes``."""
    post = _log_softmax(log_joint, axis=-1)
    if len(sizes) == 1:
        return (Categorical(logits=post),)
    resh = post.reshape(post.shape[:-1] + sizes)
    n = len(sizes)
    return tuple(
        Categorical(logits=_logsumexp(resh, axis=tuple(-n + i for i in range(n) if i != a)))
        for a in range(n)
    )


def mode_bank_evidence(prior_log_weights: Array, obs_loglik: Array, M: int) -> Array:
    """``log p(y | mode=cfg)`` per mode configuration, ``(..., M)``: each mode-owned bank's
    within-bank-normalised evidence, so the prior mode mass enters nowhere here. A bank with no
    mass scores ``-inf``."""
    K = prior_log_weights.shape[-1]
    if K % M != 0:
        raise ValueError(
            f"mode_evidence_message: K={K} is not a multiple of the mode count M={M}; "
            "mode-aligned banks require mixture_k to be a multiple of M"
        )
    spb = K // M
    lw = prior_log_weights.reshape(prior_log_weights.shape[:-1] + (M, spb))
    ll = obs_loglik.reshape(obs_loglik.shape[:-1] + (M, spb))
    within = _log_softmax(lw, axis=-1)  # p(x | mode=cfg) weights, per bank
    return _logsumexp(within + ll, axis=-1)


def _mode_marginals(
    mode_beliefs: tuple[Categorical, ...], log_ev: Array
) -> tuple[Categorical, ...]:
    """Combine a joint mode prior with per-configuration log-evidence into marginals.

    ``log_ev`` is ``log p(y | mode=cfg)``, shape ``(..., M)``, row-major over the parents. Returns
    ``q(mode=cfg) ∝ q_prior(mode=cfg) · p(y | mode=cfg)`` as one Categorical per parent (exact for
    one parent, mean-field marginals otherwise).
    """
    sizes = tuple(b.probs.shape[-1] for b in mode_beliefs)
    return _marginals(_joint_log_probs(mode_beliefs) + log_ev, sizes)


def _per_mode(arr: Array, m: int, event_ndims: int) -> Array:
    """Bring a shared or per-mode observation array to a leading mode axis ``(M, *event)``.

    A shared array (rank ``event_ndims``) is broadcast across the ``M`` modes; a per-mode array's
    leading parent axes are flattened row-major to ``M``, matching :func:`_mode_marginals`.
    """
    event = arr.shape[arr.ndim - event_ndims :]
    if arr.ndim == event_ndims:
        return jnp.broadcast_to(arr, (m,) + event)
    return arr.reshape((m,) + event)


def condition_mixture_switching_components(
    m: MixtureGaussian,
    H: Array,
    c: Array,
    R_chol: Array,
    y: Array,
    mode_log_probs: Array,
    per_component: bool = False,
) -> tuple[MixtureGaussian, Array, Array]:
    """Grow-condition ``m`` on a switching LG observation with the mode uncertain.

    The model is ``y = H_j x + c_j + eps``, ``eps ~ N(0, R_j R_j^T)``, with mode prior
    ``mode_log_probs`` ``(..., M)`` (joint over the modality's categorical parents, row-major);
    ``H``/``c``/``R_chol`` are shared or per-mode (:func:`_per_mode`). With ``per_component`` they
    are given per (component, mode) pair, ``(K, M, d_obs, d)``, ``(K, M, d_obs)`` and
    ``(K, M, d_obs, d_obs)`` (a neural modality linearised at each component's mean), and every
    pair is conditioned under its own model; the rest is as below. Each ``(component k, mode
    j)`` pair gets the exact Kalman condition under ``(H_j, c_j, R_j)`` with weight ``w_k · q(j) ·
    N(y; H_j mu_k + c_j, S_kj)``. Returns

    - the ``K·M``-component posterior, component-major (slot ``k*M + j``, as
      :func:`~hybrid_aif.inference.mixture_rollout.propagate`), log-weights normalized; reduce it
      afterwards under any schedule, ``runnalls`` included;
    - ``mode_log_evidence`` ``(..., M)``: ``log p(y | mode=j)``, normalized within each hypothesis
      (the mode prior is not folded in, so :func:`switching_mode_message` counts it once);
    - ``log_marginal`` ``(..., K, M)``: ``log N(y; H_j mu_k + c_j, S_kj)`` per pair.

    Dead components stay dead; batch axes of ``m`` broadcast through.

    Design: docs/design/mixture-filtering.md, Phase 1.5 addendum
    """
    mm = mode_log_probs.shape[-1]
    d = m.dim
    if per_component:
        Hs, cs, Rs = H, c, R_chol  # (K, M, ...)
    else:
        Hs = _per_mode(H, mm, 2)  # (M, d_obs, d)
        cs = _per_mode(c, mm, 1)  # (M, d_obs)
        Rs = _per_mode(R_chol, mm, 2)  # (M, d_obs, d_obs)
    comps = Gaussian(loc=m.means[..., :, None, :], chol=m.chols[..., :, None, :, :])  # (..., K, 1)
    post, log_marginal = condition(comps, Hs, cs, Rs, y[..., None, None, :])  # batch (..., K, M)
    prior_lw = log_softmax(m.log_weights, axis=-1)  # (..., K); dead stay -inf
    mode_log_evidence = logsumexp(prior_lw[..., :, None] + log_marginal, axis=-2)  # (..., M)
    grown_lw = prior_lw[..., :, None] + mode_log_probs[..., None, :] + log_marginal  # (..., K, M)
    grown_lw = grown_lw - logsumexp(grown_lw, axis=(-2, -1))[..., None, None]
    batch = grown_lw.shape[:-2]
    grown = MixtureGaussian(
        log_weights=grown_lw.reshape(batch + (m.num_components * mm,)),
        means=post.loc.reshape(batch + (m.num_components * mm, d)),
        chols=post.chol.reshape(batch + (m.num_components * mm, d, d)),
    )
    return grown, mode_log_evidence, log_marginal


def condition_mixture_switching(
    m: MixtureGaussian,
    H: Array,
    c: Array,
    R_chol: Array,
    y: Array,
    mode_log_probs: Array,
) -> tuple[MixtureGaussian, Array]:
    """:func:`condition_mixture_switching_components` without the per-pair log-marginals:
    the grown posterior and ``mode_log_evidence`` ``(..., M)``."""
    grown, mode_log_evidence, _ = condition_mixture_switching_components(
        m, H, c, R_chol, y, mode_log_probs
    )
    return grown, mode_log_evidence


def switching_mode_message(
    mode_beliefs: tuple[Categorical, ...], mode_log_evidence: Array
) -> tuple[Categorical, ...]:
    """Discrete mode posterior from a switching observation's per-mode log-evidence.

    ``q(mode=cfg) ∝ q_prior(mode=cfg) · p(y | mode=cfg)``, with ``mode_log_evidence`` from
    :func:`condition_mixture_switching`; one updated :class:`Categorical` per parent.
    """
    return _mode_marginals(mode_beliefs, mode_log_evidence)


class _BankTables:
    """Static index tables pairing a mode-aligned mixture's banks with a switching modality's
    mode configurations.

    The union ``U`` of the factor's own mode parents ``O`` (first, in bank order) and the
    modality's parents not among them is enumerated row-major. ``bank[u]`` and ``mode[u]`` are
    the configuration of ``O`` and of the modality's parents ``P`` that ``u`` restricts to;
    ``consistent[c, j]`` says bank ``c`` and modality configuration ``j`` agree on the shared
    parents; ``pair_k[c]`` and ``pair_j[c]`` list, component-major, the ``(component,
    configuration)`` pairs of bank ``c`` that agree.
    """

    def __init__(self, sizes: tuple[int, ...], n_own: int, obs_axes: tuple[int, ...], k: int):
        own_sizes = sizes[:n_own]
        obs_sizes = tuple(sizes[a] for a in obs_axes)
        self.n_banks = math.prod(own_sizes)
        self.n_obs = math.prod(obs_sizes)
        if k % self.n_banks != 0:
            raise ValueError(
                f"a mode-aligned mixture of K={k} components cannot hold M={self.n_banks} "
                "mode-owned banks; mixture_k must be a multiple of M"
            )
        self.per_bank = k // self.n_banks
        grid = np.stack(np.unravel_index(np.arange(math.prod(sizes)), sizes), axis=-1)
        grid = grid.reshape(-1, len(sizes))
        self.bank = np.ravel_multi_index(tuple(grid[:, :n_own].T), own_sizes)
        self.mode = np.ravel_multi_index(tuple(grid[:, list(obs_axes)].T), obs_sizes)
        self.consistent = np.zeros((self.n_banks, self.n_obs), bool)
        self.consistent[self.bank, self.mode] = True
        self.obs_grid = np.stack(np.unravel_index(np.arange(self.n_obs), obs_sizes), axis=-1)
        self.obs_grid = self.obs_grid.reshape(-1, len(obs_sizes))
        slots = np.arange(k).reshape(self.n_banks, self.per_bank)
        self.pair_k = np.stack(
            [np.repeat(slots[c], self.consistent[c].sum()) for c in range(self.n_banks)]
        )
        self.pair_j = np.stack(
            [
                np.tile(np.flatnonzero(self.consistent[c]), self.per_bank)
                for c in range(self.n_banks)
            ]
        )


def bank_switching_message(
    union_beliefs: tuple[Categorical, ...],
    n_own: int,
    obs_axes: tuple[int, ...],
    prior_log_weights: Array,
    log_marginal: Array,
) -> tuple[tuple[Categorical, ...], Array, Array, Array]:
    """A switching LG observation of a mode-aligned mixture whose banks are its own mode parents.

    ``union_beliefs`` are the beliefs over ``U``: the factor's own mode parents ``O`` (the first
    ``n_own``, in bank order), then the modality's parents ``P`` not among them; ``obs_axes``
    places each of the modality's parents in ``U``. ``prior_log_weights`` ``(K,)`` holds the
    carried weights in mode-owned banks (:func:`mode_bank_evidence`'s layout over ``O``) and
    ``log_marginal`` ``(K, M_P)`` the per-pair ``log N(y; H_j mu_k + c_j, S_kj)``
    (:func:`condition_mixture_switching_components`). A pair ``(k, j)`` is live when ``k``'s bank
    and ``j`` agree on the parents ``O`` and ``P`` share. Per configuration ``u`` of ``U``,
    ``p(y | u)`` is the bank of ``u`` read within-bank normalised under the modality's
    configuration of ``u``, and the prior is ``W'(u restricted to O) · prod_{g in P \\ O}
    q_g(u_g)``, ``W'`` the banks' joint brought up to date by the own parents' beliefs
    (:func:`bank_mode_prior`). Returns

    - one posterior per parent of ``U``: its marginal of the joint mode posterior
      ``q(u | y) ∝ prior(u) p(y | u)``;
    - the log evidence ``log sum_u prior(u) p(y | u)`` plus :func:`bank_mode_log_normaliser`;
    - ``mode_log_evidence`` ``(M_P,)``: ``log p(y | j)``, with the own parents the modality does
      not read at ``W'`` given the ones it reads;
    - the pair log-weights ``(K, M_P)``, normalised, ``-inf`` off the live pairs: ``log W'`` of
      ``k``'s bank plus ``k``'s within-bank weight (:func:`bank_prior_log_weights`), the beliefs
      of ``P``'s parents outside ``O``, and ``log N_kj``; each bank's posterior mass is then its
      configuration's joint posterior.

    Unbatched: one belief per parent, one mixture.
    """
    sizes = tuple(b.probs.shape[-1] for b in union_beliefs)
    k = prior_log_weights.shape[-1]
    t = _BankTables(sizes, n_own, obs_axes, k)
    lw = log_softmax(prior_log_weights, axis=-1)
    within = _log_softmax(lw.reshape(t.n_banks, t.per_bank), axis=-1)
    ll = log_marginal.reshape(t.n_banks, t.per_bank, t.n_obs)
    bank_ev = _logsumexp(within[:, :, None] + ll, axis=1)  # (M_O, M_P); a dead bank: -inf
    log_p_u = bank_ev[t.bank, t.mode]  # (M_U,)
    own_prior = bank_mode_prior(prior_log_weights, union_beliefs[:n_own])  # log W'(o), (M_O,)
    grid_u = np.stack(np.unravel_index(np.arange(len(t.bank)), sizes), axis=-1)
    grid_u = grid_u.reshape(-1, len(sizes))
    prior_u = own_prior[t.bank]
    for a in range(n_own, len(sizes)):
        prior_u = prior_u + union_beliefs[a].log_probs[grid_u[:, a]]
    joint = prior_u + log_p_u  # (M_U,)
    posteriors = _marginals(joint, sizes)
    log_evidence = _logsumexp(joint, axis=-1) + bank_mode_log_normaliser(
        prior_log_weights, union_beliefs[:n_own]
    )
    # p(y | j): the own parents the modality does not read at W' given the ones it reads
    shared = tuple(a for a in range(n_own) if a in obs_axes)
    shared_sizes = tuple(sizes[a] for a in shared)
    own_grid = np.stack(np.unravel_index(np.arange(t.n_banks), sizes[:n_own]), axis=-1)
    own_grid = own_grid.reshape(t.n_banks, n_own)
    bank_shared = (
        np.ravel_multi_index(tuple(own_grid[:, a] for a in shared), shared_sizes)
        if shared
        else np.zeros(t.n_banks, int)
    )
    to_shared = np.where(
        bank_shared[:, None] == np.arange(math.prod(shared_sizes))[None, :], 0.0, -np.inf
    )
    shared_prior = _logsumexp(own_prior[:, None] + jnp.asarray(to_shared, own_prior.dtype), axis=0)
    given = shared_prior[bank_shared][t.bank]  # log W'_S of u's shared digits
    empty = jnp.isneginf(given)
    cond = jnp.where(empty, -jnp.inf, own_prior[t.bank] - jnp.where(empty, 0.0, given))
    to_mode = jnp.asarray(
        np.where(t.mode[:, None] == np.arange(t.n_obs)[None, :], 0.0, -np.inf), log_p_u.dtype
    )
    mode_log_evidence = _logsumexp((cond + log_p_u)[:, None] + to_mode, axis=0)
    extra_lp = jnp.zeros((t.n_obs,), lw.dtype)
    for i, a in enumerate(obs_axes):
        if a >= n_own:
            extra_lp = extra_lp + union_beliefs[a].log_probs[t.obs_grid[:, i]]
    live = np.repeat(t.consistent, t.per_bank, axis=0)  # (K, M_P)
    banked = bank_prior_log_weights(prior_log_weights, union_beliefs[:n_own])  # W' w_k / W_c
    pair_lw = jnp.where(live, banked[:, None] + extra_lp[None, :] + log_marginal, -jnp.inf)
    pair_lw = pair_lw - logsumexp(pair_lw)
    return posteriors, log_evidence, mode_log_evidence, pair_lw


def bank_pair_weights(
    weights: Array,
    union_beliefs: tuple[Categorical, ...],
    n_own: int,
    obs_axes: tuple[int, ...],
) -> Array:
    """The ``(K, M_P)`` weight of each (component, modality configuration) pair of a mixture in
    mode-owned banks: the component's weight ``weights[k]`` (normalised) where its bank and the
    configuration agree on the parents both read, times the beliefs of the modality's parents
    outside the factor's own, and zero elsewhere. ``union_beliefs``, ``n_own`` and ``obs_axes``
    are as :func:`bank_switching_message` takes them. Unbatched."""
    sizes = tuple(b.probs.shape[-1] for b in union_beliefs)
    t = _BankTables(sizes, n_own, obs_axes, weights.shape[-1])
    extra = jnp.ones((t.n_obs,), weights.dtype)
    for i, a in enumerate(obs_axes):
        if a >= n_own:
            extra = extra * union_beliefs[a].probs[t.obs_grid[:, i]]
    live = np.repeat(t.consistent, t.per_bank, axis=0)  # (K, M_P)
    return jnp.where(live, weights[:, None] * extra[None, :], 0.0)


def bank_pair_log_weights(
    prior_log_weights: Array,
    union_beliefs: tuple[Categorical, ...],
    n_own: int,
    obs_axes: tuple[int, ...],
) -> Array:
    """The ``(K, M_P)`` log-weight of each (component, modality configuration) pair of a mixture
    in mode-owned banks, under the joint the banks and the beliefs describe: the component's
    weight under the mode prior (:func:`bank_prior_log_weights`, ``log W'`` of its bank plus its
    within-bank weight) where its bank and the configuration agree on the parents both read,
    plus the log-beliefs of the modality's parents outside the factor's own; ``-inf`` elsewhere.
    Normalised over both axes. ``union_beliefs``, ``n_own`` and ``obs_axes`` are as
    :func:`bank_switching_message` takes them. Unbatched."""
    sizes = tuple(b.probs.shape[-1] for b in union_beliefs)
    t = _BankTables(sizes, n_own, obs_axes, prior_log_weights.shape[-1])
    banked = bank_prior_log_weights(prior_log_weights, union_beliefs[:n_own])  # (K,)
    extra_lp = jnp.zeros((t.n_obs,), banked.dtype)
    for i, a in enumerate(obs_axes):
        if a >= n_own:
            extra_lp = extra_lp + union_beliefs[a].log_probs[t.obs_grid[:, i]]
    live = np.repeat(t.consistent, t.per_bank, axis=0)  # (K, M_P)
    pair_lw = jnp.where(live, banked[:, None] + extra_lp[None, :], -jnp.inf)
    total = _logsumexp(pair_lw, axis=(-2, -1))
    return pair_lw - jnp.where(jnp.isneginf(total), 0.0, total)


def bank_aligned_posterior(
    grown: MixtureGaussian,
    sizes: tuple[int, ...],
    n_own: int,
    obs_axes: tuple[int, ...],
    budget: int,
) -> MixtureGaussian:
    """The bank-aligned factor posterior, ``budget`` components, from the live pairs of ``grown``.

    ``grown`` is the component-major ``K·M_P`` pair mixture whose log-weights
    :func:`bank_switching_message` gives (``sizes``, ``n_own`` and ``obs_axes`` as its beliefs
    over ``U``). Each bank of the factor's own mode parents keeps its own live pairs, in grow
    order, brought to its ``budget // M_O`` slots by :func:`fit_banks`: with ``budget = K`` and
    the modality's parents all among the factor's own, every component keeps its slot.
    """
    n_obs = math.prod(sizes[a] for a in obs_axes)
    t = _BankTables(sizes, n_own, obs_axes, grown.num_components // n_obs)
    order = (t.pair_k * n_obs + t.pair_j).reshape(-1)  # bank-major: bank c's live pairs
    gathered = MixtureGaussian(
        log_weights=grown.log_weights[order],
        means=grown.means[order],
        chols=grown.chols[order],
    )
    return fit_banks(gathered, budget, t.n_banks)


def fit_banks(m: MixtureGaussian, budget: int, n_banks: int) -> MixtureGaussian:
    """Bring a mixture in ``n_banks`` contiguous mode-owned banks to ``budget`` components, slot
    ``c * (budget // n_banks) + local`` staying bank ``c``'s: a bank with fewer components than
    its ``budget // n_banks`` slots is padded with dead slots (``-inf`` log-weight, the bank's
    first slot's moments), a bank with more is reduced by Runnalls within the bank
    (:meth:`MixtureGaussian.reduce_mode_aligned`), and one with exactly that many is kept in
    order. Batch axes broadcast through; the component count and ``budget`` must be multiples of
    ``n_banks``."""
    k = m.num_components
    if k % n_banks != 0 or budget % n_banks != 0:
        raise ValueError(
            f"a mode-aligned mixture of {k} components brought to {budget} cannot hold "
            f"M={n_banks} mode-owned banks; mixture_k must be a multiple of M"
        )
    per_in, per_out = k // n_banks, budget // n_banks
    if per_in == per_out:
        return m
    slots = np.arange(k).reshape(n_banks, per_in)
    if per_in > per_out:
        order = slots.T.reshape(-1)  # component-major over the banks: slot i * M + c is bank c's
        grouped = MixtureGaussian(
            log_weights=m.log_weights[..., order],
            means=m.means[..., order, :],
            chols=m.chols[..., order, :, :],
        )
        return grouped.reduce_mode_aligned(budget, n_banks)
    order = np.concatenate([slots, np.repeat(slots[:, :1], per_out - per_in, axis=1)], axis=1)
    dead = np.zeros((n_banks, per_out), bool)
    dead[:, per_in:] = True
    order, dead = order.reshape(-1), dead.reshape(-1)
    return MixtureGaussian(
        log_weights=jnp.where(dead, -jnp.inf, m.log_weights[..., order]),
        means=m.means[..., order, :],
        chols=m.chols[..., order, :, :],
    )


def _joint_log_probs(beliefs: tuple[Categorical, ...]) -> Array:
    """Joint log-probabilities of independent categoricals, flattened row-major."""
    joint = beliefs[0].log_probs
    for b in beliefs[1:]:
        joint = joint[..., :, None] + b.log_probs[..., None, :]
        joint = joint.reshape(joint.shape[:-2] + (-1,))
    return joint
