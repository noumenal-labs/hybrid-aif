"""Bayes on a mixture whose components carry mode tables, against enumeration and the library.

A :class:`~hybrid_aif.distributions.mode_mixture.ModeMixtureGaussian` holds a mixture-carried factor
``x`` jointly with the configuration ``c`` of its own categorical mode parents and a component
index ``z``, ``q(z, c, x) = q(z) q(c | z) q(x | z)``. The updates of
:mod:`hybrid_aif.inference.mode_mixture` (Gaussian evidence, discrete evidence over the
configurations, the switching grow, the prediction grow, a parent appended to the tables and
summed out) are pinned against the NumPy enumerations of ``tests/test_mode_aligned_switching.py``
and ``tests/test_mode_aligned_prediction.py`` on their models: one and two own parents, a
correlated mode joint, a switching modality sharing all, some or none of the parents, discrete
evidence on one parent and jointly on two, a parent outside the own set kept through a later
non-switching modality, sticky and action-dependent prediction, a parent whose transition reads
another own parent, and a three-tick filter. Where the mode-aligned banks of the library give
the exact joint, the two agree; tables that are not one-hot entering each grow, and a prior
independent of the modes, are checked against their own enumerations. Nothing live is merged
here, so every comparison is exact up to rounding (1e-12 under 64-bit mode).
"""

import copy
import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrid_aif.distributions import ConditionalCategorical, Gaussian, MixtureGaussian
from hybrid_aif.distributions.mode_mixture import (
    ModeMixtureGaussian,
    compact_mode_mixture,
    reduce_mode_mixture,
)
from hybrid_aif.factors import LinearGaussianObservation
from hybrid_aif.inference.mode_mixture import (
    condition_mode_mixture,
    condition_mode_mixture_discrete,
    configuration_moments,
    extend_mode_mixture,
    grow_mode_mixture_prediction,
    grow_mode_mixture_switching,
    mode_joint_log_probs,
    mode_marginals,
    sum_out_parent,
)
from tests.test_mode_aligned_prediction import (
    STICKY,
    Model,
    _exact_filter,
    _exact_predict,
    _library_bank_density,
    _mode_prior,
    _mode_transition,
    _one_parent,
    _points,
    _two_parents,
)
from tests.test_mode_aligned_prediction import _mvn as _mvn_pdf
from tests.test_mode_aligned_prediction import _system as _prediction_system
from tests.test_mode_aligned_switching import (
    CORRELATED,
    FULL,
    NAMES,
    R2,
    Y2,
    _exact,
    _extra,
    _full,
    _moments,
    _orders,
    _partial,
    _three_levels,
    _two_dimensional,
)
from tests.test_mode_aligned_switching import _system as _switching_system

TOL = 1e-12
#: the largest discrepancy each family of checks has seen in this session
WORST: dict[str, float] = {}


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


def _close(got, want, family):
    got, want = np.asarray(got, float), np.asarray(want, float)
    err = float(np.max(np.abs(got - want))) if got.size else 0.0
    WORST[family] = max(WORST.get(family, 0.0), err)
    np.testing.assert_allclose(got, want, rtol=0, atol=TOL)


def _density(q, x):
    """``p(c, x)`` per configuration at a point, by direct summation over the components."""
    w = np.asarray(jax.nn.softmax(q.log_weights))
    table = np.exp(np.asarray(q.mode_log_probs))
    means, chols = np.asarray(q.means), np.asarray(q.chols)
    out = np.zeros(table.shape[-1])
    for k in range(len(w)):
        if w[k] > 0:
            out += w[k] * table[k] * _mvn_pdf(x, means[k], chols[k] @ chols[k].T)
    return out


def _x_moments(q):
    w = np.asarray(jax.nn.softmax(q.log_weights))
    means, chols = np.asarray(q.means), np.asarray(q.chols)
    mean = w @ means
    dev = means - mean
    covs = chols @ np.swapaxes(chols, -1, -2)
    return mean, np.einsum("k,kij->ij", w, covs) + np.einsum("k,ki,kj->ij", w, dev, dev)


# ------------------------------------------------------------------- switching, one tick


def _union(case):
    extras = tuple(g for g in case.reads if g not in case.own)
    return case.own + extras, extras


def _from_case(case):
    own_sizes = tuple(case.sizes[g] for g in case.own)
    banked = MixtureGaussian(
        log_weights=jnp.log(jnp.asarray(case.w)),
        means=jnp.asarray(case.mu),
        chols=jnp.asarray(case.chol),
    )
    return ModeMixtureGaussian.from_banks(banked, own_sizes)


def _live_per_configuration(q):
    live = np.isfinite(np.asarray(q.log_weights)).reshape(-1, q.num_configurations)
    return int(live.sum(0).max()), int(live.sum())


def _update(case, second=False, pre=None, through=None):
    """The belief after ``pre`` (discrete evidence on the own configurations), ``y`` (switching
    or not) and with ``second`` the non-switching ``z``. ``through`` routes a switching grow
    through the reduction with nothing live merged: ``"compact"`` keeps each configuration's
    live candidates (stage one and two then have nothing to do), ``"dead"`` lets stage two merge
    dead candidates only. Returns the belief, the parents' order in its tables, the total log
    evidence, ``y``'s own log evidence and its per-mode evidence (``None`` when ``y`` does not
    switch)."""
    q = _from_case(case)
    log_ev_pre = 0.0
    if pre is not None:
        q, log_ev_pre = condition_mode_mixture_discrete(q, jnp.asarray(pre))
    union, extras = _union(case)
    for g in extras:
        q = extend_mode_mixture(q, jnp.log(jnp.asarray(case.beliefs[g])))
    mode_ev = None
    if case.reads:
        digits = np.stack(np.unravel_index(np.arange(q.num_configurations), q.parent_sizes), -1)
        digits = digits.reshape(q.num_configurations, len(union))
        obs_sizes = tuple(case.sizes[g] for g in case.reads)
        mode_of = np.ravel_multi_index(
            tuple(digits[:, union.index(g)] for g in case.reads), obs_sizes
        )
        q, log_ev, mode_ev = grow_mode_mixture_switching(
            q,
            jnp.asarray(case.gain),
            jnp.asarray(case.offset),
            jnp.asarray(case.noise),
            jnp.asarray(case.y),
            mode_of,
        )
        if through is not None:
            keep, total = _live_per_configuration(q)
            if through == "compact":
                q, dropped = reduce_mode_mixture(q, q.num_configurations * keep, keep, keep=keep)
            else:
                q, dropped = reduce_mode_mixture(q, total, q.num_components // q.num_configurations)
            assert float(dropped) == 0.0
    else:
        q, log_ev = condition_mode_mixture(
            q,
            jnp.asarray(case.gain[0]),
            jnp.asarray(case.offset[0]),
            jnp.asarray(case.noise[0]),
            jnp.asarray(case.y),
        )
    total = float(log_ev) + float(log_ev_pre)
    if second:
        d = case.mu.shape[-1]
        q, ev2 = condition_mode_mixture(
            q, jnp.ones((1, d)), jnp.zeros(1), jnp.full((1, 1), R2), jnp.asarray([Y2])
        )
        total += float(ev2)
    return q, union, total, float(log_ev), mode_ev


def _own_only(q, case, union):
    for _ in range(len(union) - len(case.own)):
        q = sum_out_parent(q, len(q.parent_sizes) - 1)
    return q


def _check_against_exact(case, exact, q, union, mode_ev=None, outside=True):
    for i, g in enumerate(union):
        if outside or g in case.own:
            _close(mode_marginals(q)[i].probs, exact["marginals"][g], "marginals")
    mean, cov = _x_moments(q)
    _close(mean, exact["mean"], "x moments")
    _close(cov, exact["cov"], "x moments")
    mass, bank_mean, bank_cov = configuration_moments(_own_only(q, case, union))
    _close(mass, exact["bank_mass"], "configuration mass")
    for b, (m, c) in exact["bank_moments"].items():
        _close(bank_mean[b], m, "configuration moments")
        _close(bank_cov[b], c, "configuration moments")
    if mode_ev is not None:
        defined = ~np.isnan(exact["mode_log_ev"])
        _close(np.asarray(mode_ev)[defined], exact["mode_log_ev"][defined], "mode evidence")


def _corr(read):
    case = _partial(read, bank_mass=CORRELATED)
    case.beliefs = [np.array([0.5, 0.5]), np.array([0.5, 0.5])]
    return case


SWITCHING = {
    "full": FULL,
    "full, non-switching": _full(reads=()),
    "two own, reads a": _partial(0),
    "two own, reads b": _partial(1),
    "two own, non-switching": _partial(None),
    "three levels": _three_levels(),
    "own (b, a), reads (a, b)": _orders((1, 0), (0, 1)),
    "own (a, b), reads (b, a)": _orders((0, 1), (1, 0)),
    "own (b, a), reads a": _orders((1, 0), (0,)),
    "reads own a and outside b": _extra((0, 1)),
    "reads outside b and own a": _extra((1, 0)),
    "reads outside b only": _extra((1,)),
    "2-D, reads a": _two_dimensional((0,)),
    "2-D, reads b, a": _two_dimensional((1, 0)),
    "correlated, non-switching": _corr(None),
    "correlated, reads a": _corr(0),
}


@pytest.mark.parametrize("through", [None, "compact", "dead"])
@pytest.mark.parametrize("name", list(SWITCHING))
def test_one_update_gives_the_exact_joint(name, through):
    """One Gaussian modality, switching on all, some or none of the own parents or on a parent
    outside them (appended to the tables first): every parent's posterior, the log evidence, the
    per-mode evidence, the state's moments and each own configuration's mass, mean and
    covariance are the exact joint's, also after a reduction that merges nothing live."""
    case = SWITCHING[name]
    exact = _exact(case)
    q, union, total, _, mode_ev = _update(case, through=through)
    _check_against_exact(case, exact, q, union, mode_ev)
    _close(total, exact["log_ev"], "log evidence")


def _library(case, second=False):
    reads_outside = any(g not in case.own for g in case.reads)
    k = 2 * len(case.w) if reads_outside else len(case.w)
    system, params, priors = _switching_system(case, mixture_k=k, second=second)
    obs = {"y": jnp.asarray(case.y)}
    if second:
        obs["z"] = jnp.asarray([Y2])
    return system.infer_states(params, obs, priors=priors, detail=True)


@pytest.mark.parametrize("name", list(SWITCHING))
def test_one_update_equals_the_mode_aligned_library(name):
    """The library's mode-aligned banks give the exact joint on these models: the parents'
    posteriors, the state's moments, each bank's mass, the log evidence and the per-mode
    evidence agree with the belief's."""
    case = SWITCHING[name]
    q, union, _, log_ev, mode_ev = _update(case)
    post, detail = _library(case)
    for i, g in enumerate(union):
        _close(post[NAMES[g]].probs, mode_marginals(q)[i].probs, "library")
    lib_mean, lib_cov = _moments(post["x"])
    mean, cov = _x_moments(q)
    _close(lib_mean, mean, "library")
    _close(lib_cov, cov, "library")
    _close(detail.log_evidence["y"], log_ev, "library")
    mass, _, _ = configuration_moments(_own_only(q, case, union))
    lib_mass = np.asarray(jax.nn.softmax(post["x"].log_weights)).reshape(case.n_banks, -1).sum(-1)
    _close(lib_mass, mass, "library")
    if mode_ev is not None:
        got = np.asarray(detail.mode_log_evidence["y"])
        finite = np.isfinite(got)
        _close(got[finite], np.asarray(mode_ev)[finite], "library")


SECOND = {"full": FULL, "partial": _partial(0), "extra": _extra((0, 1)), "disjoint": _extra((1,))}


@pytest.mark.parametrize("name", list(SECOND))
def test_a_later_non_switching_modality_keeps_an_outside_parent_in_the_joint(name):
    """``y`` then a non-switching ``z``: the outside parent ``y`` read stays in the tables, so
    its posterior carries ``z``'s evidence too and every parent is the exact two-observation
    joint's; the library's own parents, state and total evidence agree."""
    case = SECOND[name]
    both = _exact(case, second=True)
    q, union, total, _, _ = _update(case, second=True)
    _check_against_exact(case, both, q, union)
    _close(total, both["log_ev"], "log evidence")
    post, detail = _library(case, second=True)
    for i, g in enumerate(union):
        if g in case.own:
            _close(post[NAMES[g]].probs, mode_marginals(q)[i].probs, "library")
    _close(_moments(post["x"])[0], _x_moments(q)[0], "library")
    _close(_moments(post["x"])[1], _x_moments(q)[1], "library")
    lib_total = float(detail.log_evidence["y"]) + float(detail.log_evidence["z"])
    _close(lib_total, total, "library")


# --------------------------------------------------------------------- discrete evidence

L_O = np.array([[0.8, 0.3], [0.2, 0.7]])  # L(o | a), o = 1 observed
L_O_AB = np.array([[[0.1, 0.8], [0.6, 0.3]], [[0.9, 0.2], [0.4, 0.7]]])  # L(o | a, b)

ONE_PARENT_EVIDENCE = {
    "one parent": _full(),
    "a of (a, b), y reads b": _partial(1),
    "a of (a, b), non-switching": _partial(None),
}


@pytest.mark.parametrize("name", list(ONE_PARENT_EVIDENCE))
def test_discrete_evidence_on_one_parent_then_y(name):
    """Discrete evidence on ``a`` (one line of Bayes over the configurations), then ``y``: the
    joint of both observations, its log evidence split as the two updates report it; the
    library, exact for one tabular modality on one parent, agrees."""
    case = ONE_PARENT_EVIDENCE[name]
    own_sizes = tuple(case.sizes[g] for g in case.own)
    ell = np.broadcast_to(
        np.log(L_O[1]).reshape((2,) + (1,) * (len(own_sizes) - 1)), own_sizes
    ).reshape(-1)
    moved = copy.copy(case)
    given_o = case.beliefs[0] * L_O[1]
    moved.beliefs = [given_o / given_o.sum(), *case.beliefs[1:]]
    exact = _exact(moved)
    q, union, total, log_ev_y, mode_ev = _update(case, pre=ell)
    _check_against_exact(case, exact, q, union, mode_ev)
    _close(log_ev_y, exact["log_ev"], "log evidence")
    _close(total - log_ev_y, np.log(case.beliefs[0] @ L_O[1]), "log evidence")
    # the library: a tabular modality on a, then y
    system, params, priors = _switching_system(case)
    system = dataclasses.replace(
        system, A_deps=(*system.A_deps, (0,)), modality_names=(*system.modality_names, "o")
    )
    lik = {
        **params.likelihood,
        "o": ConditionalCategorical(log_table=jnp.log(jnp.asarray(L_O)), parent_ndims=1),
    }
    params = dataclasses.replace(params, likelihood=lik)
    post, detail = system.infer_states(
        params, {"y": jnp.asarray(case.y), "o": jnp.asarray(1)}, priors=priors, detail=True
    )
    for i, g in enumerate(union):
        _close(post[NAMES[g]].probs, mode_marginals(q)[i].probs, "library")
    _close(detail.log_evidence["y"], log_ev_y, "library")
    _close(_moments(post["x"])[0], _x_moments(q)[0], "library")
    _close(_moments(post["x"])[1], _x_moments(q)[1], "library")


JOINT_EVIDENCE = {
    "independent banks, y reads b": _partial(1),
    "correlated, y reads a": _corr(0),
    "correlated, non-switching": _corr(None),
}


@pytest.mark.parametrize("name", list(JOINT_EVIDENCE))
def test_discrete_evidence_on_two_parents_jointly_then_y(name):
    """Evidence ``L(o | a, b)`` coupling the two own parents, then ``y``: the tables hold the
    coupled joint, so both parents, the state and the evidence are the exact joint's (the
    library, which keeps the parents' beliefs as marginals, is not exact here)."""
    case = JOINT_EVIDENCE[name]
    ell = np.log(L_O_AB[1]).reshape(-1)
    bank = case.w.reshape(case.n_banks, -1).sum(-1)
    new_bank = bank * L_O_AB[1].reshape(-1)
    log_ev_o = np.log(new_bank.sum())
    new_bank = new_bank / new_bank.sum()
    within = case.w.reshape(case.n_banks, -1) / bank[:, None]
    exact_case = copy.copy(case)
    exact_case.w = (new_bank[:, None] * within).reshape(-1)
    nb = new_bank.reshape(2, 2)
    exact_case.beliefs = [nb.sum(1), nb.sum(0)]
    exact = _exact(exact_case)
    q, union, total, log_ev_y, mode_ev = _update(case, pre=ell)
    _check_against_exact(case, exact, q, union, mode_ev)
    _close(log_ev_y, exact["log_ev"], "log evidence")
    _close(total - log_ev_y, log_ev_o, "log evidence")


# ------------------------------------------------------------------------- prediction


def _predict(model, action=None, from_beliefs=True):
    q = ModeMixtureGaussian.from_banks(
        MixtureGaussian(
            log_weights=jnp.log(jnp.asarray(model.w)),
            means=jnp.asarray(model.mu),
            chols=jnp.asarray(model.chol),
        ),
        model.own_sizes,
    )
    if from_beliefs:  # beliefs apart from the banks: one line of Bayes, l(c) = W'(c) / W(c)
        bank = model.w.reshape(model.n_banks, -1).sum(-1)
        ratio = np.divide(_mode_prior(model), bank, out=np.zeros_like(bank), where=bank > 0)
        with np.errstate(divide="ignore"):
            q, _ = condition_mode_mixture_discrete(q, jnp.asarray(np.log(ratio)))
    T = _mode_transition(model, action=action)  # T[c, c']
    with np.errstate(divide="ignore"):
        log_t = jnp.asarray(np.log(T.T))
    return grow_mode_mixture_prediction(
        q, log_t, jnp.asarray(model.F), jnp.asarray(model.b), jnp.asarray(model.Q)
    )


def _check_predicted(model, q, exact, points):
    masses = np.zeros(model.n_banks)
    for c, wt, *_ in exact:
        masses[c] += wt
    _close(np.exp(mode_joint_log_probs(q)), masses, "prediction")
    joint = masses.reshape(model.own_sizes)
    for a in range(len(model.own)):
        want = joint.sum(axis=tuple(i for i in range(len(model.own)) if i != a))
        _close(mode_marginals(q)[a].probs, want, "prediction")
    for x in points:
        got = _density(q, x)
        for c in range(model.n_banks):
            want = sum(wt * _mvn_pdf(x, m, s) for cc, wt, m, s in exact if cc == c)
            _close(got[c], want, "prediction")


def _action_model(level):
    table = np.stack([[[0.9, 0.1], [0.1, 0.9]], [[0.2, 0.8], [0.8, 0.2]]], axis=-1)
    base = _one_parent(table=table)
    model = Model(
        sizes=(2,), beliefs=base.beliefs, deps=[(0,)], tables=[table], own=(0,), w=base.w,
        mu=base.mu, chol=base.chol, F=base.F, b=base.b, Q=base.Q, controlled=(True,),
    )  # fmt: skip
    return model, {0: level}


PREDICTION = {
    "one parent, sticky": (_one_parent(), None),
    "one parent, belief moved from the banks": (_one_parent(beliefs=(0.2, 0.8)), None),
    "two parents, each sticky": (_two_parents(deps=[(0,), (1,)]), None),
    "two parents, correlated": (
        _two_parents(deps=[(0,), (1,)], bank_mass=[0.4, 0.05, 0.1, 0.45]),
        None,
    ),
    "a reads (a, b), correlated": (
        _two_parents(deps=[(0, 1), (1,)], bank_mass=[0.4, 0.05, 0.1, 0.45]),
        None,
    ),
    "a reads (a, b), 4-D": (_two_parents(deps=[(0, 1), (1,)], d=4, seed=11), None),
    "action 0": _action_model(0),
    "action 1": _action_model(1),
}


@pytest.mark.parametrize("name", list(PREDICTION))
def test_prediction_gives_the_exact_step_and_equals_the_library(name):
    """One step of prediction: each new configuration's density ``p(c', x')`` at points, the
    joint and each parent's predicted belief are the exact step's, and the library's banks
    (budget for every component, nothing merged) agree configuration by configuration."""
    model, action = PREDICTION[name]
    q = _predict(model, action)
    exact = _exact_predict(model, action=action)
    points = _points(model.d, n=4)
    _check_predicted(model, q, exact, points)
    system, params, priors = _prediction_system(model, mixture_k=len(model.w) * model.n_banks)
    acts = {}
    if action is not None:
        (aname,) = system.action_names
        acts = {aname: jnp.asarray(action[0])}
    pred = system.update_empirical_prior(params, priors, acts)
    for x in points:
        got = _density(q, x)
        for c in range(model.n_banks):
            want = _library_bank_density(pred["x"], model.n_banks, c, x)
            _close(want, got[c], "library")


@pytest.mark.parametrize("reads", [(), (0,)], ids=["non-switching", "switching"])
def test_a_three_tick_filter_gives_the_exact_filter(reads):
    """Infer, predict, infer, predict, infer on a sticky parent with one component per
    configuration: each tick's log evidence, mode joint and per-configuration density are the
    exact filter's, with each grow compacted to its live candidates (dropping nothing) and the
    library filter (budget for every mode history) agreeing."""
    model = Model(
        sizes=(2,), beliefs=[[0.6, 0.4]], deps=[(0,)],
        tables=[np.array([[0.8, 0.3], [0.2, 0.7]])[..., None]], own=(0,), w=[0.6, 0.4],
        mu=[[-0.8], [0.9]], chol=np.array([0.5, 0.6])[:, None, None],
        F=np.array([0.9, 1.1])[:, None, None], b=[[-0.4], [0.5]],
        Q=np.array([0.3, 0.25])[:, None, None],
    )  # fmt: skip
    n_obs = 2 if reads else 1
    H = np.array([1.0, 0.6])[:n_obs, None, None]
    c = np.array([0.0, 0.3])[:n_obs, None]
    R = np.array([0.4, 0.7])[:n_obs, None, None]
    ys = [np.array([0.3]), np.array([-0.9]), np.array([1.4])]
    exact = _exact_filter(model, ys, H, c, R, reads)
    shape = (2,) if reads else ()
    y_model = LinearGaussianObservation(
        H=jnp.asarray(H).reshape(*shape, 1, 1),
        c=jnp.asarray(c).reshape(*shape, 1),
        noise=jnp.asarray(R).reshape(*shape, 1, 1),
    )
    system, params, beliefs = _prediction_system(
        model, mixture_k=8, modalities=(("y", (1, *reads), y_model),)
    )
    q = ModeMixtureGaussian.from_banks(beliefs["x"], (2,))
    log_t = jnp.asarray(np.log(_mode_transition(model).T))

    def compact(g):
        keep, _ = _live_per_configuration(g)
        g, dropped = compact_mode_mixture(g, keep)
        assert float(dropped) == 0.0
        return g

    for t, y in enumerate(ys):
        if t > 0:
            q = compact(
                grow_mode_mixture_prediction(
                    q, log_t, jnp.asarray(model.F), jnp.asarray(model.b), jnp.asarray(model.Q)
                )
            )
            beliefs = system.update_empirical_prior(params, beliefs, {})
        if reads:
            q, ev, _ = grow_mode_mixture_switching(
                q, jnp.asarray(H), jnp.asarray(c), jnp.asarray(R), jnp.asarray(y), np.arange(2)
            )
            q = compact(q)
        else:
            q, ev = condition_mode_mixture(
                q, jnp.asarray(H[0]), jnp.asarray(c[0]), jnp.asarray(R[0]), jnp.asarray(y)
            )
        beliefs, detail = system.infer_states(
            params, {"y": jnp.asarray(y)}, priors=beliefs, detail=True
        )
        comps, log_ev = exact[t]
        _close(ev, log_ev, "filter")
        _close(detail.log_evidence["y"], ev, "library")
        mass = np.zeros(2)
        for cfg, wt, *_ in comps:
            mass[cfg] += wt
        _close(np.exp(mode_joint_log_probs(q)), mass, "filter")
        for x in _points(1, n=3, seed=t):
            got = _density(q, x)
            for bank in range(2):
                want = sum(wt * _mvn_pdf(x, m, s) for cfg, wt, m, s in comps if cfg == bank)
                _close(got[bank], want, "filter")
                _close(_library_bank_density(beliefs["x"], 2, bank, x), got[bank], "library")


# ----------------------------------------------------------------- soft tables, one slot


def _soft_belief(rng, K=3, M=4, d=2):
    w = rng.dirichlet(np.ones(K))
    table = rng.dirichlet(np.ones(M) * 0.7, size=K)
    mu = rng.normal(size=(K, d))
    a = rng.normal(size=(K, d, d)) * 0.4
    cov = a @ np.swapaxes(a, -1, -2) + 0.2 * np.eye(d)
    q = ModeMixtureGaussian(
        log_weights=jnp.log(jnp.asarray(w)),
        means=jnp.asarray(mu),
        chols=jnp.linalg.cholesky(jnp.asarray(cov)),
        mode_log_probs=jnp.log(jnp.asarray(table)),
        parent_sizes=(2, 2),
    )
    return q, w, table, mu, cov


def test_soft_tables_entering_the_prediction_grow():
    """Tables that are not one-hot: the predicted ``p(c', x')`` is
    ``Σ_z Σ_c q(z) q(c | z) T(c' | c) N(x'; F_c' μ_z + b_c', F_c' Σ_z F_c'ᵀ + Q_c')``, also after
    a reduction that merges nothing live."""
    rng = np.random.default_rng(0)
    q, w, table, mu, cov = _soft_belief(rng)
    K, M, d = 3, 4, 2
    T = rng.dirichlet(np.ones(M), size=M)  # T[c, c']
    F = np.eye(d) + rng.normal(size=(M, d, d)) * 0.2
    b = rng.normal(size=(M, d))
    Q = np.broadcast_to(0.3 * np.eye(d), (M, d, d)).copy()
    g = grow_mode_mixture_prediction(
        q, jnp.asarray(np.log(T.T)), jnp.asarray(F), jnp.asarray(b), jnp.asarray(Q)
    )
    g2, dropped = reduce_mode_mixture(g, g.num_components, K)
    assert float(dropped) == 0.0
    for x in rng.normal(size=(5, d)):
        want = np.zeros(M)
        for z, c, c2 in itertools.product(range(K), range(M), range(M)):
            m = F[c2] @ mu[z] + b[c2]
            s = F[c2] @ cov[z] @ F[c2].T + Q[c2] @ Q[c2].T
            want[c2] += w[z] * table[z, c] * T[c, c2] * _mvn_pdf(x, m, s)
        _close(_density(g, x), want, "soft tables")
        _close(_density(g2, x), want, "soft tables")


def test_soft_tables_entering_the_switching_grow():
    """Tables that are not one-hot, a modality reading the first parent: the evidence is
    ``Σ_z Σ_c q(z) q(c | z) N(y; H_j μ_z + c_j, S_zj)`` and the posterior mode joint and
    per-model evidence follow, also after a reduction that merges nothing live."""
    rng = np.random.default_rng(1)
    q, w, table, mu, cov = _soft_belief(rng)
    K, M, d = 3, 4, 2
    H = rng.normal(size=(2, 1, d))
    cc = rng.normal(size=(2, 1)) * 0.3
    R = np.full((2, 1, 1), 0.5)
    y = np.array([0.4])
    mode_of = np.array([0, 0, 1, 1])  # the first parent's level
    g, ev, mode_ev = grow_mode_mixture_switching(
        q, jnp.asarray(H), jnp.asarray(cc), jnp.asarray(R), jnp.asarray(y), mode_of
    )
    g2, _ = reduce_mode_mixture(g, g.num_components, K)
    joint = np.zeros(M)
    for z, c in itertools.product(range(K), range(M)):
        j = mode_of[c]
        s = H[j] @ cov[z] @ H[j].T + R[j] @ R[j].T
        joint[c] += w[z] * table[z, c] * _mvn_pdf(y, H[j] @ mu[z] + cc[j], s)
    prior = w @ table
    _close(ev, np.log(joint.sum()), "soft tables")
    for out in (g, g2):
        _close(np.exp(mode_joint_log_probs(out)), joint / joint.sum(), "soft tables")
    for j in range(2):
        sel = mode_of == j
        _close(mode_ev[j], np.log(joint[sel].sum() / prior[sel].sum()), "soft tables")


def test_soft_tables_under_discrete_evidence():
    """``q(z) ∝ q(z) Σ_c q(c | z) ℓ(c)`` and ``q(c | z) ∝ q(c | z) ℓ(c)``, with a configuration
    ruled out (``ℓ = 0``) and a component whose table it rules out entirely."""
    rng = np.random.default_rng(2)
    q, w, table, mu, cov = _soft_belief(rng)
    table = table.copy()
    table[2] = [0.0, 0.0, 0.0, 1.0]
    q = dataclasses.replace(q, mode_log_probs=jnp.log(jnp.asarray(table)))
    lik = np.array([0.3, 0.9, 0.5, 0.0])
    with np.errstate(divide="ignore"):
        post, log_ev = condition_mode_mixture_discrete(q, jnp.asarray(np.log(lik)))
    per_slot = table @ lik
    _close(log_ev, np.log(w @ per_slot), "discrete")
    _close(np.exp(post.log_weights), w * per_slot / (w @ per_slot), "discrete")
    _close(np.exp(post.mode_log_probs[:2]), table[:2] * lik / per_slot[:2, None], "discrete")
    _close(np.exp(post.mode_log_probs[2]), table[2], "discrete")  # ruled out: table kept
    _close(np.exp(mode_joint_log_probs(post)), (w @ (table * lik)) / (w @ per_slot), "discrete")


def test_a_prior_independent_of_the_modes_in_one_slot():
    """A Gaussian prior held with the mode belief as its table: predicted, each configuration
    takes the whole Gaussian at its predicted belief (the library's Gaussian prior gives the
    same); updated by a switching modality, the result is the exact joint with ``x``
    independent of the modes a priori (the library's ``"runnalls"`` schedule)."""
    model = _one_parent()
    prior = Gaussian(loc=jnp.asarray([0.2]), chol=jnp.asarray([[0.6]]))
    belief = jnp.log(jnp.asarray([0.6, 0.4]))
    q = ModeMixtureGaussian.independent(prior, belief, (2,))
    assert q.num_components == 1
    g = grow_mode_mixture_prediction(
        q,
        jnp.asarray(np.log(STICKY[..., 0])),
        jnp.asarray(model.F),
        jnp.asarray(model.b),
        jnp.asarray(model.Q),
    )
    q_next = STICKY[..., 0] @ np.array([0.6, 0.4])
    exact = [
        (c2, q_next[c2], np.array([0.2]) + model.b[c2], np.array([[0.36 + 0.01]])) for c2 in (0, 1)
    ]
    _check_predicted(model, g, exact, _points(1))
    system, params, priors = _prediction_system(model, mixture_k=4)
    pred = system.update_empirical_prior(params, {**priors, "x": prior}, {})
    for x in _points(1):
        for c in range(2):
            _close(_library_bank_density(pred["x"], 2, c, x), _density(g, x)[c], "library")
    # a switching modality on a mixture independent of the modes
    m = MixtureGaussian(
        log_weights=jnp.log(jnp.asarray(FULL.w)),
        means=jnp.asarray(FULL.mu),
        chols=jnp.asarray(FULL.chol),
    )
    q = ModeMixtureGaussian.independent(m, jnp.log(jnp.asarray(FULL.beliefs[0])), (2,))
    post, ev, _ = grow_mode_mixture_switching(
        q,
        jnp.asarray(FULL.gain),
        jnp.asarray(FULL.offset),
        jnp.asarray(FULL.noise),
        jnp.asarray(FULL.y),
        np.arange(2),
    )
    exact = _exact(FULL, banked=False)
    _close(mode_marginals(post)[0].probs, exact["marginals"][0], "independent prior")
    _close(ev, exact["log_ev"], "independent prior")
    _close(_x_moments(post)[0], exact["mean"], "independent prior")
    _close(_x_moments(post)[1], exact["cov"], "independent prior")


def test_an_outside_parent_appended_and_summed_out_leaves_the_belief():
    """Appending a parent independent of the rest and summing it out again returns the tables;
    the appended parent's marginal is its belief."""
    rng = np.random.default_rng(4)
    q, *_ = _soft_belief(rng)
    e = jnp.log(jnp.asarray([0.2, 0.5, 0.3]))
    ext = extend_mode_mixture(q, e)
    assert ext.parent_sizes == (2, 2, 3)
    _close(mode_marginals(ext)[2].probs, [0.2, 0.5, 0.3], "extend")
    for got, want in zip(mode_marginals(ext)[:2], mode_marginals(q), strict=True):
        _close(got.probs, want.probs, "extend")
    _close(np.exp(sum_out_parent(ext, 2).mode_log_probs), np.exp(q.mode_log_probs), "extend")
    # summing out the first parent
    t = np.exp(np.asarray(q.mode_log_probs)).reshape(3, 2, 2)
    _close(np.exp(sum_out_parent(q, 0).mode_log_probs), t.sum(1), "extend")
    assert sum_out_parent(q, 0).parent_sizes == (2,)


def test_from_banks_and_back():
    """A banked mixture as one-hot tables reads the banks' joint, and converts back slot for
    slot; a parent's marginal is the bank masses'."""
    case = _partial(0, bank_mass=[0.1, 0.2, 0.3, 0.4])
    q = _from_case(case)
    _close(np.exp(mode_joint_log_probs(q)), [0.1, 0.2, 0.3, 0.4], "banks")
    _close(mode_marginals(q)[0].probs, [0.3, 0.7], "banks")
    _close(mode_marginals(q)[1].probs, [0.4, 0.6], "banks")
    back = q.to_banks()
    for a, b in zip(jax.tree.leaves(back), jax.tree.leaves(q.mixture), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert isinstance(q, MixtureGaussian)
    assert q.parent_sizes == (2, 2) and q.num_configurations == 4
