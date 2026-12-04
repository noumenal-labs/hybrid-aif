"""Prediction and the planner's switching predictive on a mode-aligned mixture in mode-owned banks.

Under ``mixture_schedule="mode_aligned"`` a mixture-carried factor ``x`` whose transition switches
on categorical factors ``O`` (its own mode parents) holds one joint ``p(c, x) = p(c) p(x | c)``:
bank ``c`` is ``p(x | c)`` and the bank masses ``W`` a joint over ``O``, brought up to date by the
parents' beliefs as ``W'(c) ∝ W(c) prod_g q_g(c_g) / W_g(c_g)``
(``docs/design/mixture-filtering.md`` D3). One step of prediction is then

    p(c', x') = sum_c W'(c) T(c' | c) ∫ p(x' | x, c') p(x | c) dx,

``T(c' | c)`` the product over the own parents of each one's transition, read at the old levels
of its parents among ``O`` and with its other parents at their beliefs. A switching modality
``y`` with categorical parents ``P`` read on such a factor pairs component ``k`` with mode ``j``
at the weight ``W'`` of ``k``'s bank times ``k``'s within-bank weight where ``k``'s bank and
``j`` agree on ``O ∩ P``, times the beliefs of ``P``'s parents outside ``O``.

Every reference here is a NumPy enumeration of those sums, written without the library's code
paths: one-step prediction (one and two own parents, a parent whose transition reads another
own parent, one whose transition reads a factor outside ``O``, an action-dependent mode
transition, linear and nonlinear transitions, a closed pair, a four-dimensional state, beliefs
that moved after the banks' last update), a multi-step predict and update filter in a regime
where nothing merges, and the planner's predictive (its density, entropy bounds, conditional
entropy and utility). ``mixture_k`` is large enough throughout that no reduction merges a live
component, so the library is exact and the comparisons hold at 1e-9 under 64-bit mode.
"""

import dataclasses
import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrid_aif import Grid
from hybrid_aif.distributions import (
    Categorical,
    ConditionalCategorical,
    ConditionalDirichlet,
    ConditionalGaussian,
    Gaussian,
    MixtureGaussian,
    ModeMixtureGaussian,
)
from hybrid_aif.factors import (
    LinearGaussianObservation,
    LinearGaussianTransition,
    NonlinearGaussianTransition,
)
from hybrid_aif.objectives import continuous
from hybrid_aif.objectives.hybrid import closed_pairs
from hybrid_aif.system import System, SystemParams

TOL = 1e-9
NAMES = "abcd"


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


def _configs(sizes):
    return list(itertools.product(*(range(s) for s in sizes)))


def _mvn(y, m, s):
    e = y - m
    return np.exp(-0.5 * e @ np.linalg.solve(s, e)) / np.sqrt(np.linalg.det(2 * np.pi * s))


# --------------------------------------------------------------------------------- the model


class Model:
    """Categorical factors of ``sizes`` (beliefs ``beliefs``), factor ``g``'s transition reading
    ``deps[g]`` (categorical indices) through ``tables[g]``, an array ``(L_g, *parent sizes,
    U_g)``, ``U_g`` its control levels (1 when uncontrolled). ``x`` (dimension ``d``) switches on
    ``own``; its prior is ``w`` ``(K,)`` in banks over ``own``, ``mu`` ``(K, d)``, ``chol``
    ``(K, d, d)``; its transition is ``x' = F_c x + b_c + eps``, ``eps ~ N(0, Q_c Q_cᵀ)``, per own
    configuration ``c`` (row-major), linear or written as a nonlinear map."""

    def __init__(self, sizes, beliefs, deps, tables, own, w, mu, chol, F, b, Q, controlled=None):
        self.sizes, self.own = tuple(sizes), tuple(own)
        self.beliefs = [np.asarray(q, float) for q in beliefs]
        self.deps = tuple(tuple(d) for d in deps)
        self.tables = [np.asarray(t, float) for t in tables]
        self.w, self.mu, self.chol = (np.asarray(a, float) for a in (w, mu, chol))
        self.F, self.b, self.Q = (np.asarray(a, float) for a in (F, b, Q))
        self.controlled = tuple(controlled or (False,) * len(sizes))

    @property
    def own_sizes(self):
        return tuple(self.sizes[g] for g in self.own)

    @property
    def n_banks(self):
        return int(np.prod(self.own_sizes))

    @property
    def d(self):
        return self.mu.shape[-1]


class ModeAffine(eqx.Module):
    """``f(x, levels) = F[c] x + b[c]``, ``c`` the joint own configuration (row-major)."""

    F: jax.Array
    b: jax.Array
    sizes: tuple = eqx.field(static=True)

    def __call__(self, x, controls):
        c = jnp.ravel_multi_index(tuple(controls[: len(self.sizes)]), self.sizes, mode="clip")
        return self.F[c] @ x + self.b[c]


def _system(model, mixture_k, nonlinear=False, modalities=(), policy_len=1, cells=None):
    n = len(model.sizes)
    names = tuple(NAMES[i] for i in range(n))
    system = System(
        A_deps=tuple(deps for _, deps, _ in modalities),
        B_deps=(*model.deps, model.own),
        controlled=(*model.controlled, False),
        policy_len=policy_len,
        mixture_k=mixture_k,
        mixture_schedule="mode_aligned",
        modality_names=tuple(name for name, _, _ in modalities),
        state_names=(*names, "x"),
        **({} if cells is None else {"cells": cells}),
    )
    transition = {
        name: ConditionalCategorical(
            log_table=jnp.log(jnp.asarray(t)), parent_ndims=len(model.deps[g]) + 1
        )
        for g, (name, t) in enumerate(zip(names, model.tables, strict=True))
    }
    osz, d = model.own_sizes, model.d
    innovations = ConditionalGaussian(
        loc=jnp.zeros((*osz, d)) if nonlinear else jnp.asarray(model.b).reshape(*osz, d),
        chol=jnp.asarray(model.Q).reshape(*osz, d, d),
        parent_ndims=len(osz),
    )
    if nonlinear:
        transition["x"] = NonlinearGaussianTransition(
            ModeAffine(jnp.asarray(model.F), jnp.asarray(model.b), osz), innovations
        )
    else:
        transition["x"] = LinearGaussianTransition(
            F=jnp.asarray(model.F).reshape(*osz, d, d), innovations=innovations
        )
    priors = {
        name: Categorical.from_probs(jnp.asarray(q))
        for name, q in zip(names, model.beliefs, strict=True)
    }
    priors["x"] = ModeMixtureGaussian.from_banks(
        MixtureGaussian(
            log_weights=jnp.log(jnp.asarray(model.w)),
            means=jnp.asarray(model.mu),
            chols=jnp.asarray(model.chol),
        ),
        model.own_sizes,
    )
    params = SystemParams(
        likelihood={name: lik for name, _, lik in modalities},
        transition=transition,
        initial_state_prior=priors,
        obs_targets={},
        state_targets={},
        terminal_targets={},
    )
    return system, params, priors


# ----------------------------------------------------------------------- the exact references


def _mode_prior(model, w=None, beliefs=None):
    """``W'(c)`` over the own configurations, normalised."""
    w = model.w if w is None else w
    beliefs = model.beliefs if beliefs is None else beliefs
    osz = model.own_sizes
    bank = w.reshape(model.n_banks, -1).sum(-1)
    bank = (bank / bank.sum()).reshape(osz)
    out = bank.copy()
    for a, g in enumerate(model.own):
        marginal = bank.sum(axis=tuple(i for i in range(len(osz)) if i != a))
        ratio = np.divide(beliefs[g], marginal, out=np.zeros_like(marginal), where=marginal > 0)
        shape = [1] * len(osz)
        shape[a] = -1
        out = out * ratio.reshape(shape)
    out = out.reshape(-1)
    return out / out.sum()


def _mode_transition(model, beliefs=None, action=None):
    """``T[c, c']`` over own configurations: each own parent's table at the old levels of its
    parents among ``own``, its other parents summed out under their beliefs."""
    beliefs = model.beliefs if beliefs is None else beliefs
    action = action or {}
    osz = model.own_sizes
    T = np.zeros((model.n_banks, model.n_banks))
    for i, c in enumerate(_configs(osz)):
        for j, c2 in enumerate(_configs(osz)):
            p = 1.0
            for a, g in enumerate(model.own):
                outside = [h for h in model.deps[g] if h not in model.own]
                total = 0.0
                for z in _configs([model.sizes[h] for h in outside]):
                    level = dict(zip(model.own, c, strict=True))
                    level.update(zip(outside, z, strict=True))
                    idx = (c2[a], *(level[h] for h in model.deps[g]), action.get(g, 0))
                    weight = np.prod([beliefs[h][level[h]] for h in outside])
                    total += model.tables[g][idx] * weight
                p *= total
            T[i, j] = p
    return T


def _exact_predict(model, w=None, mu=None, cov=None, beliefs=None, action=None):
    """The exact one-step prediction as weighted components ``(c', weight, mean, cov)``."""
    w = model.w if w is None else w
    mu = model.mu if mu is None else mu
    cov = model.chol @ np.swapaxes(model.chol, -1, -2) if cov is None else cov
    prior = _mode_prior(model, w, beliefs)
    T = _mode_transition(model, beliefs, action)
    spb = len(w) // model.n_banks
    out = []
    for c2 in range(model.n_banks):
        F, b, Q = model.F[c2], model.b[c2], model.Q[c2]
        for k in range(len(w)):
            c = k // spb
            mass = w[c * spb : (c + 1) * spb].sum()
            if w[k] == 0.0 or mass == 0.0:
                continue
            weight = prior[c] * w[k] / mass * T[c, c2]
            out.append((c2, weight, F @ mu[k] + b, F @ cov[k] @ F.T + Q @ Q.T))
    return out


def _bank_density(comps, bank, x):
    return sum(wt * _mvn(x, m, s) for c, wt, m, s in comps if c == bank)


def _library_bank_density(q, n_banks, bank, x):
    w = np.asarray(jax.nn.softmax(q.log_weights))
    means, chols = np.asarray(q.means), np.asarray(q.chols)
    spb = len(w) // n_banks
    return sum(
        w[s] * _mvn(x, means[s], chols[s] @ chols[s].T)
        for s in range(bank * spb, (bank + 1) * spb)
        if w[s] > 0
    )


def _check_prediction(model, pred, exact, points, check_beliefs=True):
    """Each predicted bank's density ``p(c', x')`` at ``points``, and, with ``check_beliefs``,
    each own parent's predicted belief against the banks' marginal."""
    q = pred["x"]
    for bank in range(model.n_banks):
        for x in points:
            np.testing.assert_allclose(
                _library_bank_density(q, model.n_banks, bank, x),
                _bank_density(exact, bank, x),
                rtol=0,
                atol=TOL,
            )
    masses = np.zeros(model.n_banks)
    for c, wt, *_ in exact:
        masses[c] += wt
    w = np.asarray(jax.nn.softmax(q.log_weights)).reshape(model.n_banks, -1).sum(-1)
    np.testing.assert_allclose(w, masses, rtol=0, atol=TOL)
    if check_beliefs:
        joint = masses.reshape(model.own_sizes)
        for a, g in enumerate(model.own):
            marginal = joint.sum(axis=tuple(i for i in range(len(model.own)) if i != a))
            np.testing.assert_allclose(np.asarray(pred[NAMES[g]].probs), marginal, rtol=0, atol=TOL)


def _points(d, n=4, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d)) * 1.3


# ------------------------------------------------------------------------- one-step prediction

STICKY = np.array([[0.9, 0.1], [0.1, 0.9]])[..., None]  # T[a', a, u]


def _one_parent(beliefs=(0.6, 0.4), table=STICKY, w=(0.36, 0.24, 0.28, 0.12)):
    """``x`` switches on a sticky ``a``; two components per bank (the probe's model)."""
    return Model(
        sizes=(2,),
        beliefs=[beliefs],
        deps=[(0,)],
        tables=[table],
        own=(0,),
        w=w,
        mu=[[-1.0], [-0.5], [1.0], [1.5]],
        chol=np.array([0.4, 0.3, 0.5, 0.35])[:, None, None],
        F=np.ones((2, 1, 1)),
        b=[[-0.5], [0.5]],
        Q=np.full((2, 1, 1), 0.1),
    )


def test_one_own_parent_sticky_matches_enumeration():
    model = _one_parent()
    system, params, priors = _system(model, mixture_k=8)
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(1))
    # the probe's numbers: E[x' | c'] per bank
    q = pred["x"]
    w = np.asarray(jax.nn.softmax(q.log_weights)).reshape(2, -1)
    m = np.asarray(q.means)[:, 0].reshape(2, -1)
    np.testing.assert_allclose((w * m).sum(-1) / w.sum(-1), [-1.16551724, 1.37142857], atol=1e-8)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_beliefs_moved_after_the_last_update_are_calibrated_first(nonlinear):
    """The banks hold ``(0.6, 0.4)`` and the belief moved to ``(0.2, 0.8)``: the components
    enter at ``W' = q`` before they grow."""
    model = _one_parent(beliefs=(0.2, 0.8))
    system, params, priors = _system(model, mixture_k=8, nonlinear=nonlinear)
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(1))


def _two_parents(deps, bank_mass=None, seed=4, d=1, tables=None):
    """``x`` switches on ``a`` and ``b`` (two components per bank); ``deps`` are their
    transitions' parents. ``bank_mass`` (row-major over ``(a, b)``) defaults to the product of
    the beliefs."""
    rng = np.random.default_rng(seed)
    qa, qb = np.array([0.55, 0.45]), np.array([0.3, 0.7])
    if bank_mass is None:
        bank_mass = np.outer(qa, qb).reshape(-1)
    bank_mass = np.asarray(bank_mass, float)
    within = np.array([0.65, 0.35])
    w = (bank_mass[:, None] * within).reshape(-1)
    k = len(w)
    a = rng.normal(size=(k, d, d)) * 0.3
    covs = a @ np.swapaxes(a, -1, -2) + 0.05 * np.eye(d)
    if tables is None:
        tables = []
        for g in range(2):
            shape = (2, *(2 for _ in deps[g]), 1)
            t = rng.uniform(0.1, 1.0, size=shape)
            tables.append(t / t.sum(0, keepdims=True))
    marg_a = bank_mass.reshape(2, 2).sum(1)
    marg_b = bank_mass.reshape(2, 2).sum(0)
    return Model(
        sizes=(2, 2),
        beliefs=[marg_a, marg_b],
        deps=deps,
        tables=tables,
        own=(0, 1),
        w=w,
        mu=rng.normal(size=(k, d)) * 1.5,
        chol=np.linalg.cholesky(covs),
        F=np.eye(d) + rng.normal(size=(4, d, d)) * 0.2,
        b=rng.normal(size=(4, d)) * 0.6,
        Q=np.broadcast_to(0.15 * np.eye(d), (4, d, d)),
    )


@pytest.mark.parametrize("nonlinear", [False, True])
def test_two_own_parents_each_sticky(nonlinear):
    model = _two_parents(deps=[(0,), (1,)])
    system, params, priors = _system(model, mixture_k=32, nonlinear=nonlinear)
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(1))


def test_two_own_parents_with_correlated_banks():
    """Banks correlated over ``(a, b)``, each parent sticky on itself: the prediction and each
    parent's belief stay the banks' (each parent reads one own parent)."""
    model = _two_parents(deps=[(0,), (1,)], bank_mass=[0.4, 0.05, 0.1, 0.45])
    system, params, priors = _system(model, mixture_k=32)
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(1))


def test_a_parent_whose_transition_reads_another_own_parent():
    """``a``'s transition reads ``a`` and ``b``; ``b`` is sticky. With the banks the product of
    the beliefs the parents' predicted beliefs are the banks' marginals."""
    model = _two_parents(deps=[(0, 1), (1,)])
    system, params, priors = _system(model, mixture_k=32)
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(1))


def test_a_parent_reading_another_own_parent_on_correlated_banks():
    """Correlated banks, ``a``'s transition reading ``a`` and ``b``: the predicted banks are
    exact, and each parent's predicted belief is their marginal (not the step of ``a``'s table
    at the parents' marginals)."""
    model = _two_parents(deps=[(0, 1), (1,)], bank_mass=[0.4, 0.05, 0.1, 0.45])
    system, params, priors = _system(model, mixture_k=32)
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(1))


def test_a_parent_whose_transition_reads_nothing_in_the_own_is_unchanged():
    """``b``'s transition reads nothing (no own parent): its predicted belief is the step of its
    table, bit for bit the one under ``"runnalls"`` (which carries no banks), while ``a``'s is
    the banks' marginal."""
    rng = np.random.default_rng(9)
    t_b = rng.uniform(0.1, 1.0, size=(2, 1))
    t_b /= t_b.sum(0, keepdims=True)
    t_a = rng.uniform(0.1, 1.0, size=(2, 2, 2, 1))
    t_a /= t_a.sum(0, keepdims=True)
    model = _two_parents(deps=[(0, 1), ()], bank_mass=[0.4, 0.05, 0.1, 0.45], tables=[t_a, t_b])
    system, params, priors = _system(model, mixture_k=32)
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(1))
    runnalls = dataclasses.replace(system, mixture_schedule="runnalls")
    plain = runnalls.update_empirical_prior(params, priors, {})
    assert np.array_equal(np.asarray(pred["b"].logits), np.asarray(plain["b"].logits))


def test_learned_counts_read_the_own_parents_jointly_from_the_banks():
    """``a``'s table learned within the plan, reading ``a`` and ``b`` on correlated banks: the
    step absorbs ``mean[a' | a, b] W'(a, b)``, the banks' joint, not the product of the
    beliefs."""
    model = _two_parents(deps=[(0, 1), (1,)], bank_mass=[0.4, 0.05, 0.1, 0.45])
    system, params, priors = _system(model, mixture_k=32)
    system = dataclasses.replace(system, plan_learning=("transition:a",), epistemic=())
    conc = 2.0 + np.arange(8.0).reshape(2, 2, 2, 1)
    params = dataclasses.replace(
        params,
        transition={
            **params.transition,
            "a": ConditionalDirichlet(concentration=jnp.asarray(conc), parent_ndims=3),
        },
    )
    ctx = system.planner_context(params, priors)
    carry = ctx.transition_fn(ctx.init_beliefs, jnp.zeros((0,), jnp.int32))
    got = np.asarray(carry.counts["transition:a"]) - conc
    mean = conc / conc.sum(0, keepdims=True)
    joint = _mode_prior(model).reshape(2, 2)
    np.testing.assert_allclose(got, mean * joint[None, :, :, None], rtol=0, atol=TOL)
    product = np.outer(*model.beliefs)  # the parents' marginals' product differs here
    assert not np.allclose(got, mean * product[None, :, :, None], atol=1e-3)


def test_a_parent_whose_transition_reads_a_factor_outside_the_own():
    """``a`` (own) reads ``a`` and ``c`` (not own, three levels); ``c`` is uniform-sticky."""
    rng = np.random.default_rng(7)
    t_a = rng.uniform(0.1, 1.0, size=(2, 2, 3, 1))
    t_a /= t_a.sum(0, keepdims=True)
    t_c = rng.uniform(0.1, 1.0, size=(3, 3, 1))
    t_c /= t_c.sum(0, keepdims=True)
    base = _one_parent()
    model = Model(
        sizes=(2, 3),
        beliefs=[[0.6, 0.4], [0.2, 0.5, 0.3]],
        deps=[(0, 1), (1,)],
        tables=[t_a, t_c],
        own=(0,),
        w=base.w,
        mu=base.mu,
        chol=base.chol,
        F=base.F,
        b=base.b,
        Q=base.Q,
    )
    system, params, priors = _system(model, mixture_k=8)
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(1))


@pytest.mark.parametrize("level", [0, 1])
def test_an_action_dependent_mode_transition(level):
    """``a``'s transition has a control axis: stay (level 0) or flip (level 1)."""
    table = np.stack([[[0.9, 0.1], [0.1, 0.9]], [[0.2, 0.8], [0.8, 0.2]]], axis=-1)
    base = _one_parent(table=table)
    model = Model(
        sizes=(2,),
        beliefs=base.beliefs,
        deps=[(0,)],
        tables=[table],
        own=(0,),
        w=base.w,
        mu=base.mu,
        chol=base.chol,
        F=base.F,
        b=base.b,
        Q=base.Q,
        controlled=(True,),
    )
    system, params, priors = _system(model, mixture_k=8)
    (name,) = system.action_names
    pred = system.update_empirical_prior(params, priors, {name: jnp.asarray(level)})
    _check_prediction(model, pred, _exact_predict(model, action={0: level}), _points(1))


@pytest.mark.parametrize("nonlinear", [False, True])
def test_a_four_dimensional_state(nonlinear):
    model = _two_parents(deps=[(0, 1), (1,)], d=4, seed=11)
    system, params, priors = _system(model, mixture_k=32, nonlinear=nonlinear)
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(4, n=3))


def test_a_mode_transition_that_ignores_the_old_mode_predicts_as_before():
    """``a``'s transition reads nothing in ``O``: every component grows into mode ``c'`` at its
    weight times ``q'(c')``, the outer product the prediction always took."""
    table = np.array([[0.7], [0.3]])[:, None, :].repeat(2, axis=1)  # T[a', a, u] = (0.7, 0.3)
    model = _one_parent(table=table)
    system, params, priors = _system(model, mixture_k=8)
    pred = system.update_empirical_prior(params, priors, {})
    q_next = np.array([0.7, 0.3])
    outer = [
        (c2, model.w[k] * q_next[c2], model.mu[k] + model.b[c2], model.chol[k] ** 2 + 0.01)
        for c2 in range(2)
        for k in range(4)
    ]
    _check_prediction(model, pred, outer, _points(1))


def test_a_gaussian_prior_enters_every_bank_at_the_beliefs():
    """A Gaussian prior is independent of the modes: each bank takes it at the belief, and the
    prediction is the outer product of the components and the predicted belief."""
    model = _one_parent()
    system, params, priors = _system(model, mixture_k=4)
    priors = {**priors, "x": Gaussian(loc=jnp.asarray([0.2]), chol=jnp.asarray([[0.6]]))}
    pred = system.update_empirical_prior(params, priors, {})
    q = np.array([0.6, 0.4])
    q_next = STICKY[..., 0] @ q
    exact = [
        (c2, q_next[c2], np.array([0.2]) + model.b[c2], np.array([[0.36 + 0.01]])) for c2 in (0, 1)
    ]
    _check_prediction(model, pred, exact, _points(1))


# --------------------------------------------------------------------------------- closed pair

ONE_CELL = Grid(shape=(1,), low=-10.0, high=10.0, axes=(0,))


def test_a_closed_pair_reads_its_own_parent_at_the_bank():
    """``a`` reads itself and ``x`` through a one-cell grid, and ``x`` switches on ``a``: a
    closed pair whose parent ``a`` is among ``x``'s own, so each component's child reads ``a``
    at its bank. One cell makes ``T(a' | a, cell) = T(a' | a)``."""
    table = np.array([[0.85, 0.25], [0.15, 0.75]])[:, :, None]  # T[a', a, cell]
    model = _one_parent(beliefs=(0.3, 0.7), table=table[..., None])
    system, params, priors = _system(model, mixture_k=8, cells={"x": ONE_CELL})
    system = dataclasses.replace(system, B_deps=((0, 1), (0,)))
    params = dataclasses.replace(
        params,
        transition={
            **params.transition,
            "a": ConditionalCategorical(log_table=jnp.log(jnp.asarray(table)), parent_ndims=2),
        },
    )
    assert closed_pairs(
        tuple(params.transition.values()),
        system._B,
        system._families(params),
        system._cell_parents(),
    ) == {0: 1}
    pred = system.update_empirical_prior(params, priors, {})
    sticky = Model(
        sizes=(2,), beliefs=model.beliefs, deps=[(0,)], tables=[table[:, :, :1]], own=(0,),
        w=model.w, mu=model.mu, chol=model.chol, F=model.F, b=model.b, Q=model.Q,
    )  # fmt: skip
    _check_prediction(sticky, pred, _exact_predict(sticky), _points(1))


# ------------------------------------------------------------------- the multi-step filter


def _exact_filter(model, ys, H, c, R, reads):
    """Exact filtering by enumeration: components ``(own config, weight, mean, cov)``, predicted
    by the mode transition and ``x``'s per-mode dynamics, conditioned on ``y = H_j x + c_j +
    eps_j`` (``j`` the configuration of ``reads`` among the own parents, or one model when it
    reads none). Returns per step the posterior components and the log evidence."""
    spb = len(model.w) // model.n_banks
    covs = model.chol @ np.swapaxes(model.chol, -1, -2)
    comps = [
        (k // spb, model.w[k], model.mu[k], covs[k]) for k in range(len(model.w)) if model.w[k] > 0
    ]
    T = _mode_transition(model)
    osz = model.own_sizes
    out = []
    for t, y in enumerate(ys):
        if t > 0:
            comps = [
                (c2, wt * T[c, c2], model.F[c2] @ m + model.b[c2],
                 model.F[c2] @ s @ model.F[c2].T + model.Q[c2] @ model.Q[c2].T)
                for c, wt, m, s in comps
                for c2 in range(model.n_banks)
            ]  # fmt: skip
        post, ev = [], 0.0
        for cfg, wt, m, s in comps:
            levels = np.unravel_index(cfg, osz)
            read_levels = [levels[model.own.index(g)] for g in reads]
            j = (
                int(np.ravel_multi_index(read_levels, [model.sizes[g] for g in reads]))
                if reads
                else 0
            )
            h, off, r = H[j], c[j], R[j]
            S = h @ s @ h.T + r @ r.T
            lik = _mvn(y, h @ m + off, S)
            gain = s @ h.T @ np.linalg.inv(S)
            post.append((cfg, wt * lik, m + gain @ (y - h @ m - off), s - gain @ h @ s))
            ev += wt * lik
        comps = [(cfg, wt / ev, m, s) for cfg, wt, m, s in post]
        out.append((comps, np.log(ev)))
    return out


@pytest.mark.parametrize("reads", [(), (0,)])
def test_a_multi_step_filter_matches_the_exact_filter(reads):
    """Three ticks of infer, predict, infer, predict, infer on a sticky ``a`` with one component
    per bank and ``mixture_k`` holding every mode history (nothing merges); ``y`` reads ``x``,
    switching on ``a`` or not."""
    model = Model(
        sizes=(2,),
        beliefs=[[0.6, 0.4]],
        deps=[(0,)],
        tables=[np.array([[0.8, 0.3], [0.2, 0.7]])[..., None]],
        own=(0,),
        w=[0.6, 0.4],
        mu=[[-0.8], [0.9]],
        chol=np.array([0.5, 0.6])[:, None, None],
        F=np.array([0.9, 1.1])[:, None, None],
        b=[[-0.4], [0.5]],
        Q=np.array([0.3, 0.25])[:, None, None],
    )
    n_obs = 2 if reads else 1
    H = np.array([1.0, 0.6])[:n_obs, None, None]
    c = np.array([0.0, 0.3])[:n_obs, None]
    R = np.array([0.4, 0.7])[:n_obs, None, None]
    shape = (2,) if reads else ()
    y_model = LinearGaussianObservation(
        H=jnp.asarray(H).reshape(*shape, 1, 1),
        c=jnp.asarray(c).reshape(*shape, 1),
        noise=jnp.asarray(R).reshape(*shape, 1, 1),
    )
    system, params, priors = _system(model, mixture_k=8, modalities=(("y", (1, *reads), y_model),))
    ys = [np.array([0.3]), np.array([-0.9]), np.array([1.4])]
    exact = _exact_filter(model, ys, H, c, R, reads)
    beliefs = priors
    for t, y in enumerate(ys):
        if t > 0:
            beliefs = system.update_empirical_prior(params, beliefs, {})
        beliefs, detail = system.infer_states(
            params, {"y": jnp.asarray(y)}, priors=beliefs, detail=True
        )
        comps, log_ev = exact[t]
        np.testing.assert_allclose(float(detail.log_evidence["y"]), log_ev, rtol=0, atol=TOL)
        mass = np.zeros(2)
        for cfg, wt, *_ in comps:
            mass[cfg] += wt
        np.testing.assert_allclose(np.asarray(beliefs["a"].probs), mass, rtol=0, atol=TOL)
        q = beliefs["x"]
        for bank in range(2):
            for x in _points(1, n=3, seed=t):
                np.testing.assert_allclose(
                    _library_bank_density(q, 2, bank, x),
                    sum(wt * _mvn(x, m, s) for cfg, wt, m, s in comps if cfg == bank),
                    rtol=0,
                    atol=TOL,
                )


# ------------------------------------------------------------------ the planner's predictive

HJ, CJ, RJ = np.array([1.0, 0.7]), np.array([0.0, 0.4]), np.array([0.2, 0.6])


def _pairs_exact(model, reads, outside_beliefs=(), w=None, beliefs=None):
    """The exact ``(weight, mean, var)`` of each (component, mode) pair of a 1-D ``y`` reading
    ``x`` and ``reads`` (indices of categorical factors; own ones agree with the bank, the rest
    at their beliefs, ``outside_beliefs`` in ``reads`` order for the non-own)."""
    w = model.w if w is None else w
    beliefs = model.beliefs if beliefs is None else beliefs
    prior = _mode_prior(model, w, beliefs)
    spb = len(w) // model.n_banks
    sizes = [model.sizes[g] for g in reads]
    out = []
    for k in range(len(w)):
        bank = k // spb
        mass = w[bank * spb : (bank + 1) * spb].sum()
        levels = np.unravel_index(bank, model.own_sizes)
        for j, cfg in enumerate(_configs(sizes)):
            weight = prior[bank] * w[k] / mass
            for g, level in zip(reads, cfg, strict=True):
                if g in model.own:
                    weight *= float(levels[model.own.index(g)] == level)
                else:
                    weight *= beliefs[g][level]
            var = HJ[j] ** 2 * model.chol[k, 0, 0] ** 2 + RJ[j] ** 2
            out.append((weight, HJ[j] * model.mu[k, 0] + CJ[j], var, j))
    return out


def _mix_pdf(pairs, y):
    return sum(
        wt * np.exp(-0.5 * (y - m) ** 2 / v) / np.sqrt(2 * np.pi * v) for wt, m, v, _ in pairs
    )


def _entropy(pairs):
    grid = np.linspace(-12, 12, 200001)
    p = _mix_pdf(pairs, grid)
    integrand = np.where(p > 0, -p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    return float(np.trapezoid(integrand, grid))


def _y_model(n):
    return LinearGaussianObservation(
        H=jnp.asarray(HJ[:n]).reshape(n, 1, 1),
        c=jnp.asarray(CJ[:n]).reshape(n, 1),
        noise=jnp.asarray(RJ[:n]).reshape(n, 1, 1),
    )


@pytest.mark.parametrize("beliefs", [(0.6, 0.4), (0.25, 0.75)])
def test_the_switching_predictive_reads_the_banks(beliefs):
    """``y`` switches on ``a``, ``x``'s own parent: pair ``(k, j)`` weighs ``W'(bank) w_k / W``
    where ``j`` is ``k``'s bank and zero elsewhere. Density (the repro: −1.5267 exact), the
    entropy's bounds, and the conditional entropy."""
    model = _one_parent(beliefs=beliefs)
    priors = {
        "a": Categorical.from_probs(jnp.asarray(beliefs)),
        "x": ModeMixtureGaussian.from_banks(
            MixtureGaussian(
                log_weights=jnp.log(jnp.asarray(model.w)),
                means=jnp.asarray(model.mu),
                chols=jnp.asarray(model.chol),
            ),
            (2,),
        ),
    }
    qs = (priors["a"], priors["x"])
    modes = continuous.switching_modes(qs, (1, 0), (0,))
    assert isinstance(modes, continuous.ClusterModes)
    pairs = _pairs_exact(model, (0,))
    y_model = _y_model(2)
    q_y = continuous.predictive_obs(priors["x"], y_model, modes)
    got = float(q_y.log_prob(jnp.asarray([1.0])))
    np.testing.assert_allclose(got, np.log(_mix_pdf(pairs, 1.0)), rtol=0, atol=TOL)
    if beliefs == (0.6, 0.4):
        np.testing.assert_allclose(got, -1.5267, atol=1e-4)
    h = continuous.predictive_entropy(priors["x"], y_model, modes)
    exact_h = _entropy(pairs)
    assert float(h.lower) - 1e-6 <= exact_h <= float(h.upper) + 1e-6
    p_j = np.zeros(2)
    for wt, _, _, j in pairs:
        p_j[j] += wt
    cond = continuous.conditional_obs_entropy(y_model, modes, q=priors["x"])
    want = sum(p_j[j] * 0.5 * np.log(2 * np.pi * np.e * RJ[j] ** 2) for j in range(2))
    np.testing.assert_allclose(float(cond), want, rtol=0, atol=TOL)


def test_the_switching_predictive_with_a_parent_outside_the_own():
    """``x`` switches on ``a`` and ``b``; ``y`` reads ``b`` (own) and ``c`` (not own): a pair is
    live where ``k``'s bank agrees on ``b``, weighed by ``c``'s belief."""
    model = _two_parents(deps=[(0,), (1,)], bank_mass=[0.4, 0.05, 0.1, 0.45])
    model.mu = model.mu[:, :1]
    model.chol = model.chol[:, :1, :1]
    qc = np.array([0.35, 0.65])
    beliefs = [*model.beliefs, qc]
    sizes = (2, 2, 2)
    qs = (
        Categorical.from_probs(jnp.asarray(beliefs[0])),
        Categorical.from_probs(jnp.asarray(beliefs[1])),
        Categorical.from_probs(jnp.asarray(qc)),
        ModeMixtureGaussian.from_banks(
            MixtureGaussian(
                log_weights=jnp.log(jnp.asarray(model.w)),
                means=jnp.asarray(model.mu),
                chols=jnp.asarray(model.chol),
            ),
            (2, 2),
        ),
    )
    modes = continuous.switching_modes(qs, (3, 1, 2), (0, 1))
    model.sizes = sizes
    rng = np.random.default_rng(5)
    H4, C4, R4 = rng.uniform(0.5, 1.5, 4), rng.normal(size=4) * 0.3, rng.uniform(0.2, 0.7, 4)
    y_model = LinearGaussianObservation(
        H=jnp.asarray(H4).reshape(2, 2, 1, 1),
        c=jnp.asarray(C4).reshape(2, 2, 1),
        noise=jnp.asarray(R4).reshape(2, 2, 1, 1),
    )
    prior = _mode_prior(model, beliefs=beliefs)
    spb = len(model.w) // 4
    pdf, p_j = 0.0, np.zeros(4)
    for k in range(len(model.w)):
        bank = k // spb
        mass = model.w[bank * spb : (bank + 1) * spb].sum()
        b_level = np.unravel_index(bank, (2, 2))[1]
        for j, (b, cc) in enumerate(_configs((2, 2))):
            if b != b_level:
                continue
            wt = prior[bank] * model.w[k] / mass * qc[cc]
            var = H4[j] ** 2 * model.chol[k, 0, 0] ** 2 + R4[j] ** 2
            pdf += (
                wt
                * np.exp(-0.5 * (0.4 - H4[j] * model.mu[k, 0] - C4[j]) ** 2 / var)
                / np.sqrt(2 * np.pi * var)
            )
            p_j[j] += wt
    q_y = continuous.predictive_obs(qs[3], y_model, modes)
    np.testing.assert_allclose(
        float(q_y.log_prob(jnp.asarray([0.4]))), np.log(pdf), rtol=0, atol=TOL
    )
    cond = continuous.conditional_obs_entropy(y_model, modes, q=qs[3])
    want = sum(p_j[j] * 0.5 * np.log(2 * np.pi * np.e * R4[j] ** 2) for j in range(4))
    np.testing.assert_allclose(float(cond), want, rtol=0, atol=TOL)
    # an unselected own parent with the factor unselected: q(y | c) per c, exact KT bracket
    leaf = continuous.selected_obs_entropy(qs[3], y_model, modes, (False, False, True))
    exact, bounds = 0.0, (0.0, 0.0)
    for cc in range(2):
        sub = []
        for k in range(len(model.w)):
            bank = k // spb
            mass = model.w[bank * spb : (bank + 1) * spb].sum()
            b = np.unravel_index(bank, (2, 2))[1]
            j = 2 * b + cc
            wt = prior[bank] * model.w[k] / mass * qc[cc]
            var = H4[j] ** 2 * model.chol[k, 0, 0] ** 2 + R4[j] ** 2
            sub.append((wt, H4[j] * model.mu[k, 0] + C4[j], var, j))
        total = sum(s[0] for s in sub)
        exact += total * _entropy([(wt / total, m, v, j) for wt, m, v, j in sub])
        kt = MixtureGaussian(
            log_weights=jnp.log(jnp.asarray([wt / total for wt, *_ in sub])),
            means=jnp.asarray([[m] for _, m, _, _ in sub]),
            chols=jnp.asarray([[[np.sqrt(v)]] for _, _, v, _ in sub]),
        ).entropy()
        bounds = (bounds[0] + total * float(kt.lower), bounds[1] + total * float(kt.upper))
    np.testing.assert_allclose([float(leaf.lower), float(leaf.upper)], bounds, rtol=0, atol=TOL)
    assert float(leaf.lower) - 1e-6 <= exact <= float(leaf.upper) + 1e-6
    # the factor selected: E H[y | x, s] by quadrature over x given s
    for mask in ((True, True, False), (True, False, True)):
        leaf = continuous.selected_obs_entropy(qs[3], y_model, modes, mask)
        keep = mask[1:]
        exact = 0.0
        xs = np.linspace(-8, 8, 1601)
        ys = np.linspace(-10, 10, 2001)
        for s_cfg in _configs([2 for k in keep if k]):
            # p(x, u | s) on the grid: per unselected level u, sum over components
            joint_xu = {}
            for k in range(len(model.w)):
                bank = k // spb
                mass = model.w[bank * spb : (bank + 1) * spb].sum()
                b_level = np.unravel_index(bank, (2, 2))[1]
                for b, cc in _configs((2, 2)):
                    cfg = (b, cc)
                    if (
                        b != b_level
                        or tuple(v for v, k2 in zip(cfg, keep, strict=True) if k2) != s_cfg
                    ):
                        continue
                    u = tuple(v for v, k2 in zip(cfg, keep, strict=True) if not k2)
                    wt = prior[bank] * model.w[k] / mass * qc[cc]
                    sd = model.chol[k, 0, 0]
                    dens = (
                        wt
                        * np.exp(-0.5 * ((xs - model.mu[k, 0]) / sd) ** 2)
                        / (np.sqrt(2 * np.pi) * sd)
                    )
                    joint_xu[(u, 2 * b + cc)] = joint_xu.get((u, 2 * b + cc), 0.0) + dens
            p_s = sum(np.trapezoid(v, xs) for v in joint_xu.values())
            p_x = sum(joint_xu.values()) / p_s
            h_x = np.zeros_like(xs)
            for i, x in enumerate(xs):
                if p_x[i] < 1e-300:
                    continue
                py = 0.0
                for (_, j), v in joint_xu.items():
                    weight = v[i] / p_s / p_x[i]
                    py = py + weight * np.exp(-0.5 * ((ys - H4[j] * x - C4[j]) / R4[j]) ** 2) / (
                        np.sqrt(2 * np.pi) * R4[j]
                    )
                h_x[i] = -np.trapezoid(
                    np.where(py > 0, py * np.log(np.where(py > 0, py, 1)), 0), ys
                )
            exact += p_s * np.trapezoid(p_x * h_x, xs)
        assert float(leaf.lower) - 1e-5 <= exact <= float(leaf.upper) + 1e-5
        if not mask[1]:  # b, an own parent, unselected: the guaranteed bracket's floor
            np.testing.assert_allclose(float(leaf.lower), want, rtol=0, atol=TOL)


def test_the_planner_scores_the_banked_predictive():
    """One planning step on the sticky model, ``y`` switching on ``a`` with a Gaussian
    preference: the utility is ``E_q(y)[log C(y)]`` under the predicted banks' pairs, and the
    information gain's bracket holds the exact ``H[q(y)] − E H[y | x, a]``."""
    model = _one_parent()
    target_m, target_s = 0.5, 0.8
    system, params, priors = _system(
        model, mixture_k=8, modalities=(("y", (1, 0), _y_model(2)),), policy_len=1
    )
    system = dataclasses.replace(system, epistemic=("obs:y",))
    params = dataclasses.replace(
        params,
        obs_targets={"y": Gaussian(loc=jnp.asarray([target_m]), chol=jnp.asarray([[target_s]]))},
    )
    tree = system.score_policies(params, priors, jnp.zeros((1, 0), jnp.int32))
    exact = _exact_predict(model)
    pairs = []
    for c2, wt, m, s in exact:
        pairs.append((wt, HJ[c2] * m[0] + CJ[c2], HJ[c2] ** 2 * s[0, 0] + RJ[c2] ** 2, c2))
    utility = sum(
        wt
        * (-0.5 * np.log(2 * np.pi * target_s**2) - 0.5 * ((m - target_m) ** 2 + v) / target_s**2)
        for wt, m, v, _ in pairs
    )
    leaf = tree["utility"]["y"]
    np.testing.assert_allclose(float(leaf.lower), utility, rtol=0, atol=TOL)
    p_j = np.zeros(2)
    for wt, _, _, j in pairs:
        p_j[j] += wt
    cond = sum(p_j[j] * 0.5 * np.log(2 * np.pi * np.e * RJ[j] ** 2) for j in range(2))
    gain = _entropy(pairs) - cond
    ig = tree["infogain"]["y"]
    assert float(ig.lower) - 1e-6 <= gain <= float(ig.upper) + 1e-6


# ------------------------------------------------------------ dead banks, float32 and jit


def test_a_dead_bank_predicts_finite_values_and_gradients():
    """Bank ``a = 1`` holds no components: it enters at zero, the prediction is the live bank's
    growth, and the gradient through the prediction and the banked predictive is finite."""
    model = _one_parent(w=(0.6, 0.4, 0.0, 0.0))
    system, params, priors = _system(model, mixture_k=8, modalities=(("y", (1, 0), _y_model(2)),))
    pred = system.update_empirical_prior(params, priors, {})
    _check_prediction(model, pred, _exact_predict(model), _points(1))

    def loss(means):
        x = ModeMixtureGaussian.from_banks(
            MixtureGaussian(
                log_weights=priors["x"].log_weights, means=means, chols=priors["x"].chols
            ),
            (2,),
        )
        out = system.update_empirical_prior(params, {**priors, "x": x}, {})
        modes = continuous.switching_modes((out["a"], out["x"]), (1, 0), (0,))
        q_y = continuous.predictive_obs(out["x"], _y_model(2), modes)
        w = jax.nn.softmax(out["x"].log_weights)
        return jnp.sum(w[:, None] * out["x"].means) + q_y.log_prob(jnp.asarray([0.3]))

    grad = jax.grad(loss)(priors["x"].means)
    assert np.all(np.isfinite(np.asarray(grad)))


def test_float32_stays_float32_under_jit():
    with jax.enable_x64(False):
        model = _two_parents(deps=[(0, 1), (1,)])
        y = LinearGaussianObservation(
            H=jnp.ones((2, 1, 1)), c=jnp.zeros((2, 1)), noise=jnp.full((2, 1, 1), 0.3)
        )
        system, params, priors = _system(model, mixture_k=32, modalities=(("y", (2, 0), y),))
        pred = jax.jit(lambda p, b: system.update_empirical_prior(p, b, {}))(params, priors)
        for leaf in jax.tree.leaves(pred):
            assert leaf.dtype == jnp.float32
        modes = continuous.switching_modes((pred["a"], pred["b"], pred["x"]), (2, 0), (0, 1))
        assert modes.log_pairs.dtype == jnp.float32
        h = continuous.predictive_entropy(pred["x"], y, modes)
        assert h.lower.dtype == jnp.float32
        tree = system.score_policies(params, priors, jnp.zeros((1, 0), jnp.int32))
        for leaf in jax.tree.leaves(tree):
            assert leaf.dtype == jnp.float32
