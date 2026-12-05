"""A mixture factor held jointly with its own mode parents, through ``System``, against enumeration.

Under ``mixture_schedule="mode_aligned"`` a mixture-carried factor ``x`` whose transition switches
on categorical factors ``O`` (its own mode parents) is a cluster: its belief is a
:class:`~hybrid_aif.distributions.ModeMixtureGaussian` ``q(z) q(c | z) q(x | z)`` over a component
index ``z``, the joint configuration ``c`` of ``O`` and ``x``, and each own parent keeps a
categorical belief that agrees with the cluster's marginal once the messages between them are
delivered (``docs/design/mixture-filtering.md`` D3 and its notes). Every reference here is a
NumPy enumeration of the exact joint over ``(z, every categorical factor, x)``, written without the
library's code paths: Gaussian modalities (switching or not, reading parents in ``O`` or outside
it), discrete evidence on own parents (tabular, Gaussian emissions with a known or a learned
noise, a neural table), two clusters sharing a parent, a prior independent of the modes, a
multi-tick predict and update filter, the planner's switching predictive, the surplus setting,
gradients at dead components, float32 under ``jit``, and an eight-dimensional state. Nothing live
is merged unless a test says so, so the comparisons hold at 1e-9 under 64-bit mode.
"""

import dataclasses
import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from hybrid_aif.distributions import (
    Categorical,
    ConditionalCategorical,
    ConditionalDirichlet,
    ConditionalGaussian,
    Gaussian,
    MixtureGaussian,
    MLPConditional,
)
from hybrid_aif.distributions.mode_mixture import ModeMixtureGaussian
from hybrid_aif.factors import (
    LinearGaussianObservation,
    LinearGaussianObservationMNIW,
    LinearGaussianTransition,
    Recognition,
)
from hybrid_aif.inference.mode_mixture import configuration_moments, mode_joint_log_probs
from hybrid_aif.objectives import continuous
from hybrid_aif.system import System, SystemParams

TOL = 1e-9
NAMES = "abcdefg"


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


def _mvn(y, m, s):
    e = y - m
    return np.exp(-0.5 * e @ np.linalg.solve(s, e)) / np.sqrt(np.linalg.det(2 * np.pi * s))


def _configs(sizes):
    return list(itertools.product(*(range(s) for s in sizes)))


# ------------------------------------------------------------------------------- the models


@dataclasses.dataclass
class Model:
    """Categorical factors of ``sizes`` at prior beliefs ``beliefs``; ``x`` switches on ``own``.

    ``x``'s prior holds ``w`` ``(K,)``, ``tables`` ``(K, M_O)`` (each component's distribution
    over the joint configuration of ``own``, row-major), ``mu`` ``(K, d)`` and ``chol`` ``(K, d,
    d)``. ``modalities`` are dicts in declaration order:

    - ``lg``: ``reads`` (categorical parents), ``H`` ``(M_P, o, d)``, ``c`` ``(M_P, o)``, ``R``
      ``(M_P, o, o)`` (a Cholesky factor), datum ``y``;
    - ``tab``: ``deps``, ``table`` ``(n_obs, *sizes)`` of probabilities, observed level ``o``;
    - ``emission``: ``deps``, ``c`` ``(*sizes, o)``, ``R`` ``(*sizes, o, o)``, datum ``y``; with
      ``mniw`` (``(m, v_inv, psi, nu)``, one-dimensional, per configuration) its noise is learned
      and it scores the Student-t predictive;
    - ``neural``: ``deps``, a frozen ``decl``, datum ``y``.
    """

    sizes: tuple
    beliefs: list
    own: tuple
    w: np.ndarray
    tables: np.ndarray
    mu: np.ndarray
    chol: np.ndarray
    modalities: list = dataclasses.field(default_factory=list)


def _prior(model: Model, dtype=jnp.float64) -> ModeMixtureGaussian:
    def arr(a):
        return jnp.asarray(a, dtype)

    with np.errstate(divide="ignore"):
        return ModeMixtureGaussian(
            log_weights=arr(np.log(model.w)),
            means=arr(model.mu),
            chols=arr(model.chol),
            mode_log_probs=arr(np.log(model.tables)),
            parent_sizes=tuple(model.sizes[g] for g in model.own),
        )


def _system(model: Model, mixture_k=None, dtype=jnp.float64, surplus=0, prior=None):
    n = len(model.sizes)
    x = n
    d = model.mu.shape[-1]
    names = tuple(NAMES[:n])
    a_deps, likelihood, mods = [], {}, []

    def arr(a):
        return jnp.asarray(a, dtype)

    for i, mod in enumerate(model.modalities):
        name = f"m{i}"
        mods.append(name)
        kind = mod["kind"]
        if kind == "lg":
            sizes = tuple(model.sizes[g] for g in mod["reads"])
            o = mod["c"].shape[-1]
            a_deps.append((x, *mod["reads"]))
            likelihood[name] = LinearGaussianObservation(
                H=arr(mod["H"]).reshape(*sizes, o, d),
                c=arr(mod["c"]).reshape(*sizes, o),
                noise=arr(mod["R"]).reshape(*sizes, o, o),
            )
        elif kind == "tab":
            a_deps.append(tuple(mod["deps"]))
            likelihood[name] = ConditionalCategorical(
                log_table=jnp.log(arr(mod["table"])), parent_ndims=len(mod["deps"])
            )
        elif kind == "emission":
            a_deps.append(tuple(mod["deps"]))
            sizes = tuple(model.sizes[g] for g in mod["deps"])
            if "mniw" in mod:
                m, v_inv, psi, nu = (np.asarray(a, float) for a in mod["mniw"])
                likelihood[name] = LinearGaussianObservationMNIW(
                    M=arr(m.reshape(*sizes, 1, 1)),
                    V_inv=arr(v_inv.reshape(*sizes, 1, 1)),
                    Psi=arr(psi.reshape(*sizes, 1, 1)),
                    nu=arr(nu.reshape(sizes)),
                )
            else:
                o = mod["c"].shape[-1]
                likelihood[name] = LinearGaussianObservation(
                    H=arr(np.zeros((*sizes, o, 0))), c=arr(mod["c"]), noise=arr(mod["R"])
                )
        else:
            a_deps.append(tuple(mod["deps"]))
            likelihood[name] = mod["decl"]
    system = System(
        A_deps=tuple(a_deps),
        B_deps=(*((),) * n, tuple(model.own)),
        controlled=(False,) * (n + 1),
        policy_len=1,
        mixture_k=len(model.w) if mixture_k is None else mixture_k,
        mixture_schedule="mode_aligned",
        mixture_surplus=surplus,
        modality_names=tuple(mods),
        state_names=(*names, "x"),
    )
    own_sizes = tuple(model.sizes[g] for g in model.own)
    transition = {
        name: ConditionalCategorical(
            log_table=jnp.log(arr(np.full((size, 1), 1.0 / size))), parent_ndims=1
        )
        for name, size in zip(names, model.sizes, strict=True)
    }
    transition["x"] = LinearGaussianTransition(
        F=arr(np.eye(d)),
        innovations=ConditionalGaussian(
            loc=arr(np.zeros((*own_sizes, d))),
            chol=arr(np.broadcast_to(0.1 * np.eye(d), (*own_sizes, d, d))),
            parent_ndims=len(own_sizes),
        ),
    )
    priors = {
        name: Categorical.from_probs(arr(b)) for name, b in zip(names, model.beliefs, strict=True)
    }
    priors["x"] = _prior(model, dtype) if prior is None else prior
    params = SystemParams(
        likelihood=likelihood,
        transition=transition,
        initial_state_prior=priors,
        obs_targets={},
        state_targets={},
        terminal_targets={},
    )
    return system, params, priors


def _observations(model: Model, dtype=jnp.float64):
    out = {}
    for i, mod in enumerate(model.modalities):
        if mod["kind"] == "tab":
            out[f"m{i}"] = jnp.asarray(mod["o"], jnp.int32)
        else:
            out[f"m{i}"] = jnp.asarray(np.atleast_1d(mod["y"]), dtype)
    return out


# ---------------------------------------------------------------------- the exact joint


def _discrete_likelihood(mod, cfg):
    """``p(o | parents at cfg)`` of a discrete modality."""
    levels = tuple(cfg[g] for g in mod["deps"])
    if mod["kind"] == "tab":
        return mod["table"][(mod["o"], *levels)]
    if mod["kind"] == "emission":
        y = np.atleast_1d(mod["y"])
        if "mniw" in mod:
            m, v_inv, psi, nu = (np.asarray(a, float)[levels] for a in mod["mniw"])
            scale = np.sqrt(psi * (1.0 + 1.0 / v_inv) / nu)
            return stats.t.pdf(y[0], df=nu, loc=m, scale=scale)
        r = mod["R"][levels]
        return _mvn(y, mod["c"][levels], r @ r.T)
    sizes = [mod["decl"].parent_dims[i] for i in range(len(mod["deps"]))]
    parents = tuple(jax.nn.one_hot(lv, n) for lv, n in zip(levels, sizes, strict=True))
    return float(np.exp(mod["decl"].log_prob(jnp.asarray(np.atleast_1d(mod["y"])), parents)))


def _exact(model: Model, modalities=None):
    """The exact posterior by enumeration over (component ``z``, every categorical factor's
    level): each branch a Gaussian over ``x``, conditioned by every Gaussian modality under the
    model its configuration reads and weighed by every discrete one. Returns each factor's
    marginal, the log evidence, ``x``'s mean and covariance, per configuration of ``own`` its
    mass, mean and covariance, and the joint posterior over each Gaussian modality's parents."""
    modalities = model.modalities if modalities is None else modalities
    sizes = model.sizes
    own_sizes = tuple(sizes[g] for g in model.own)
    branches = []
    for z in range(len(model.w)):
        for cfg in _configs(sizes):
            o = int(np.ravel_multi_index(tuple(cfg[g] for g in model.own), own_sizes))
            weight = model.w[z] * model.tables[z, o]
            for g in range(len(sizes)):
                if g not in model.own:
                    weight *= model.beliefs[g][cfg[g]]
            if weight == 0.0:
                continue
            m, v = model.mu[z].copy(), model.chol[z] @ model.chol[z].T
            for mod in modalities:
                if mod["kind"] != "lg":
                    weight *= _discrete_likelihood(mod, cfg)
                    continue
                rs = tuple(sizes[g] for g in mod["reads"])
                j = int(np.ravel_multi_index(tuple(cfg[g] for g in mod["reads"]), rs)) if rs else 0
                h, c, r = mod["H"][j], mod["c"][j], mod["R"][j]
                y = np.atleast_1d(mod["y"])
                s = h @ v @ h.T + r @ r.T
                weight *= _mvn(y, h @ m + c, s)
                gain = v @ h.T @ np.linalg.inv(s)
                m, v = m + gain @ (y - h @ m - c), v - gain @ h @ v
            branches.append((weight, cfg, o, m, v))
    w = np.array([b[0] for b in branches])
    ev = w.sum()
    p = w / ev
    marginals = []
    for g, size in enumerate(sizes):
        marginals.append(
            np.array([p[[b[1][g] == lv for b in branches]].sum() for lv in range(size)])
        )

    def moments(sel):
        ws = p[sel] / p[sel].sum()
        means = np.array([b[3] for b in branches])[sel]
        covs = np.array([b[4] for b in branches])[sel]
        mean = ws @ means
        dev = means - mean
        return mean, np.einsum("k,kij->ij", ws, covs) + np.einsum("k,ki,kj->ij", ws, dev, dev)

    mean, cov = moments(np.ones(len(branches), bool))
    by_conf = {}
    for o in range(int(np.prod(own_sizes))):
        sel = np.array([b[2] == o for b in branches])
        if sel.any() and p[sel].sum() > 0:
            by_conf[o] = (p[sel].sum(), *moments(sel))
    reads = {}
    for i, mod in enumerate(modalities):
        if mod["kind"] == "lg" and mod["reads"]:
            rs = tuple(sizes[g] for g in mod["reads"])
            joint = np.zeros(int(np.prod(rs)))
            for pb, b in zip(p, branches, strict=True):
                joint[np.ravel_multi_index(tuple(b[1][g] for g in mod["reads"]), rs)] += pb
            reads[i] = joint
    return {
        "marginals": marginals,
        "log_ev": np.log(ev),
        "mean": mean,
        "cov": cov,
        "by_conf": by_conf,
        "reads": reads,
    }


def _moments(x):
    w = np.asarray(jax.nn.softmax(x.log_weights))
    means, chols = np.asarray(x.means), np.asarray(x.chols)
    mean = w @ means
    dev = means - mean
    covs = chols @ np.swapaxes(chols, -1, -2)
    return mean, np.einsum("k,kij->ij", w, covs) + np.einsum("k,ki,kj->ij", w, dev, dev)


def _worst(post, detail, exact, model, names=None):
    """The largest discrepancy against the enumeration: every factor's marginal, the total log
    evidence, ``x``'s moments, and per own configuration its mass, mean and covariance."""
    names = NAMES[: len(model.sizes)] if names is None else names
    errs = [
        np.max(np.abs(np.asarray(post[n].probs) - want))
        for n, want in zip(names, exact["marginals"], strict=True)
    ]
    total = sum(float(v) for v in detail.log_evidence.values() if v is not None)
    errs.append(abs(total - exact["log_ev"]))
    errs.append(abs(float(-detail.free_energy) - exact["log_ev"]))
    mean, cov = _moments(post["x"])
    errs += [np.max(np.abs(mean - exact["mean"])), np.max(np.abs(cov - exact["cov"]))]
    mass, cmean, ccov = (np.asarray(a) for a in configuration_moments(post["x"]))
    for o, (want_mass, want_mean, want_cov) in exact["by_conf"].items():
        errs += [
            abs(mass[o] - want_mass),
            np.max(np.abs(cmean[o] - want_mean)),
            np.max(np.abs(ccov[o] - want_cov)),
        ]
    return max(errs)


def _infer(model, **kw):
    system, params, priors = _system(model, **kw)
    return system.infer_states(params, _observations(model), priors=priors, detail=True)


def _check(model, atol=TOL, **kw):
    post, detail = _infer(model, **kw)
    assert isinstance(post["x"], ModeMixtureGaussian)
    worst = _worst(post, detail, _exact(model), model)
    assert worst < atol, worst
    return post, detail


# --------------------------------------------------------------------------- the cases

RNG = np.random.default_rng(20261203)


def _lg(reads, sizes, d, rng, o=1, y=None):
    m_p = int(np.prod([sizes[g] for g in reads])) if reads else 1
    return {
        "kind": "lg",
        "reads": tuple(reads),
        "H": rng.normal(size=(m_p, o, d)) * 0.6 + np.eye(o, d),
        "c": rng.normal(size=(m_p, o)) * 0.5,
        "R": np.stack([np.diag(rng.uniform(0.3, 0.8, size=o)) for _ in range(m_p)]),
        "y": rng.normal(size=o) * 0.7 if y is None else y,
    }


def _model(sizes, own, k_per, d=1, correlated=True, beliefs=None, rng=None, dead=()):
    """``k_per`` components per own configuration, each table one-hot (``correlated``: the
    configuration's masses a joint that is not the product of the beliefs) or every table the
    beliefs' product (``correlated=False``, a prior independent of the modes)."""
    rng = np.random.default_rng(len(sizes) * 7 + d) if rng is None else rng
    if beliefs is None:
        beliefs = [rng.dirichlet(np.full(s, 3.0)) for s in sizes]
    own_sizes = tuple(sizes[g] for g in own)
    m_o = int(np.prod(own_sizes))
    k = k_per * m_o
    if correlated:
        mass = rng.dirichlet(np.full(m_o, 2.0))
        tables = np.repeat(np.eye(m_o), k_per, axis=0)
        w = np.repeat(mass, k_per) * rng.dirichlet(np.full(k_per, 3.0), size=m_o).reshape(-1)
    else:
        joint = np.ones(1)
        for g in own:
            joint = np.outer(joint, beliefs[g]).reshape(-1)
        tables = np.broadcast_to(joint, (k, m_o)).copy()
        w = rng.dirichlet(np.full(k, 3.0))
    w[list(dead)] = 0.0
    w = w / w.sum()
    # the own parents' beliefs agree with the prior's joint: its marginals
    joint = (w @ tables).reshape(own_sizes)
    beliefs = list(beliefs)
    for i, g in enumerate(own):
        beliefs[g] = joint.sum(axis=tuple(j for j in range(len(own)) if j != i))
    a = rng.normal(size=(k, d, d)) * 0.3
    chol = np.linalg.cholesky(a @ np.swapaxes(a, -1, -2) + 0.2 * np.eye(d))
    return Model(
        sizes=tuple(sizes),
        beliefs=[np.asarray(b, float) for b in beliefs],
        own=tuple(own),
        w=w,
        tables=tables,
        mu=rng.normal(size=(k, d)) * 1.2,
        chol=chol,
    )


# ------------------------------------------------- A1: the posterior and the supplied prior


def test_the_posterior_is_the_mode_joint_belief_and_a_supplied_one_is_used_as_it_is():
    """A non-switching then a switching modality on a factor with two own parents whose prior
    joint is correlated: the factor posterior is a ModeMixtureGaussian and every quantity is the
    exact joint's (A1, A2)."""
    model = _model((2, 3), (0, 1), 2)
    model.modalities = [_lg((), model.sizes, 1, RNG), _lg((1,), model.sizes, 1, RNG)]
    k = 2 * 6 * 3  # every pair of the switching grow keeps a slot
    _check(model, mixture_k=k)


@pytest.mark.parametrize("as_gaussian", [False, True], ids=["mixture", "gaussian"])
def test_a_plain_prior_whose_count_matches_is_independent_of_the_modes(as_gaussian):
    """A plain mixture of four components over two configurations, its slots laid out as banks
    would be: it is read as independent of the modes, each component holding the parents' joint
    belief, whatever its count; a Gaussian likewise (A1). With four slots per configuration every
    (component, configuration) pair keeps one, so the entry is exact."""
    model = _model((2,), (0,), 2)
    model.modalities = [_lg((0,), model.sizes, 1, RNG)]
    independent = dataclasses.replace(
        model, tables=np.broadcast_to(model.beliefs[0], model.tables.shape).copy()
    )
    plain = MixtureGaussian(
        log_weights=jnp.log(jnp.asarray(model.w)),
        means=jnp.asarray(model.mu),
        chols=jnp.asarray(model.chol),
    )
    if as_gaussian:
        independent = dataclasses.replace(
            independent,
            w=np.ones(1),
            tables=independent.tables[:1],
            mu=model.mu[:1],
            chol=model.chol[:1],
        )
        plain = Gaussian(loc=jnp.asarray(model.mu[0]), chol=jnp.asarray(model.chol[0]))
    system, params, priors = _system(model, mixture_k=8, prior=plain)
    post, detail = system.infer_states(params, _observations(model), priors=priors, detail=True)
    assert isinstance(post["x"], ModeMixtureGaussian)
    assert _worst(post, detail, _exact(independent), independent) < TOL


# ------------------------------------------ A3: switching modalities and outside parents


@pytest.mark.parametrize(
    "reads",
    [(0,), (1,), (0, 2), (2,), (2, 1, 0)],
    ids=["own", "other own", "own and outside", "outside", "all, reordered"],
)
def test_a_switching_modality_then_a_gaussian_one_reaches_every_parent(reads):
    """``x`` switches on ``a`` and ``b``; ``y`` switches on ``reads`` (``c`` outside the
    cluster), then a non-switching ``z``: an outside parent stays in the cluster's table for the
    rest of the tick, so ``z``'s evidence reaches it, and every marginal, the evidence and the
    factor posterior are the exact joint's (A3)."""
    model = _model((2, 2, 3), (0, 1), 2)
    model.modalities = [_lg(reads, model.sizes, 1, RNG), _lg((), model.sizes, 1, RNG)]
    m_p = int(np.prod([model.sizes[g] for g in reads]))
    _check(model, mixture_k=len(model.w) * m_p * 3)


def test_the_learning_statistics_read_the_modality_parents_joint_posterior():
    """The ``pre_reduce`` detail of a switching modality holds ``(K, M_P)`` pairs whose weights
    sum over the components to the joint posterior of the modality's parents given that
    modality's datum; ``mode_log_evidence`` is ``log p(y | j)`` (A3)."""
    model = _model((2, 3), (0,), 2)
    model.modalities = [_lg((1, 0), model.sizes, 1, RNG)]
    post, detail = _infer(model, mixture_k=len(model.w) * 6)
    exact = _exact(model)
    grown = detail.pre_reduce["m0"]
    w = np.asarray(jax.nn.softmax(grown.log_weights)).reshape(len(model.w), 6)
    np.testing.assert_allclose(w.sum(0), exact["reads"][0], rtol=0, atol=TOL)
    # p(y | j) = p(y, j) / p(j): the joint over the reads divided by its prior
    prior_j = np.zeros(6)
    joint_o = model.w @ model.tables
    for b, a in itertools.product(range(3), range(2)):
        prior_j[b * 2 + a] = model.beliefs[1][b] * joint_o[a]
    want = np.log(exact["reads"][0] * np.exp(exact["log_ev"]) / prior_j)
    np.testing.assert_allclose(np.asarray(detail.mode_log_evidence["m0"]), want, atol=TOL)
    assert float(detail.folded_mass["m0"]) == 0.0


def test_a_high_dimensional_state_with_a_three_level_outside_parent():
    """An eight-dimensional ``x`` switching on ``a``; ``y`` (three-dimensional) switches on the
    three-level ``c`` outside the cluster, then ``z`` reads ``x`` again (A3)."""
    rng = np.random.default_rng(8)
    model = _model((2, 3), (0,), 2, d=8, rng=rng)
    model.modalities = [_lg((1,), model.sizes, 8, rng, o=3), _lg((), model.sizes, 8, rng, o=2)]
    _check(model, mixture_k=len(model.w) * 3, atol=1e-8)


# -------------------------------------------------- A4: discrete evidence on own parents


def _tab(deps, sizes, strength, rng, o=1):
    shape = tuple(sizes[g] for g in deps)
    table = rng.dirichlet(np.full(3, 1.0), size=shape)  # (*shape, n_obs)
    table = table**strength
    table = table / table.sum(-1, keepdims=True)
    return {"kind": "tab", "deps": tuple(deps), "table": np.moveaxis(table, -1, 0), "o": o}


@pytest.mark.parametrize("strength", [0.3, 4.0], ids=["weak", "strong"])
@pytest.mark.parametrize("correlated", [False, True], ids=["independent", "correlated"])
@pytest.mark.parametrize("then", [False, True], ids=["alone", "then gaussian"])
def test_tabular_evidence_tying_two_own_parents_is_written_into_the_cluster(
    strength, correlated, then
):
    """A tabular modality reading both own parents ``a`` and ``b``: it leaves the mean-field
    sweep and conditions the cluster's joint, so the parents' posteriors, the evidence (the
    detail's and ``-free_energy``) and the factor posterior are the exact joint's, alone or
    followed by Gaussian modalities (A4)."""
    rng = np.random.default_rng(int(strength * 10) + correlated)
    model = _model((2, 3), (0, 1), 2, correlated=correlated, rng=rng)
    model.modalities = [_tab((1, 0), model.sizes, strength, rng)]
    if then:
        model.modalities += [_lg((0,), model.sizes, 1, rng), _lg((), model.sizes, 1, rng)]
    # soft tables put every component in every configuration: a slot for each
    _check(model, mixture_k=len(model.w) * (2 if correlated else 6))


@pytest.mark.parametrize("outside", [False, True], ids=["own parents", "and an outside parent"])
def test_a_tabular_modality_learns_from_the_joint_of_its_own_parents(outside):
    """A learnable tabular modality reading both own parents ``a`` and ``b``: its count statistic
    is the observed level's slice at the joint posterior of ``(a, b)`` the factor holds, which
    with ``a`` and ``b`` alone is the exact joint's by enumeration (at the table's expected log,
    which inference scores) and is not the product of their marginals. An outside parent ``c``
    enters by its own belief."""
    rng = np.random.default_rng(17)
    sizes = (2, 3, 2) if outside else (2, 3)
    deps = (1, 2, 0) if outside else (1, 0)
    model = _model(sizes, (0, 1), 2, rng=rng)
    model.modalities = [
        _tab(deps, sizes, 2.0, rng),
        _lg((0,), sizes, 1, rng),
        _lg((), sizes, 1, rng),
    ]
    system, params, priors = _system(model, mixture_k=len(model.w) * 2)
    before = ConditionalDirichlet.from_table(
        jnp.asarray(model.modalities[0]["table"]), parent_ndims=len(deps), strength=40.0
    )
    params = dataclasses.replace(params, likelihood={**params.likelihood, "m0": before})
    obs = _observations(model)
    post, detail = system.infer_states(params, obs, priors=priors, detail=True)
    learned = system.learn(params, obs, post, detail=detail, priors=priors)
    learned = learned[0] if isinstance(learned, tuple) else learned
    counts = np.asarray(learned.likelihood["m0"].concentration - before.concentration)

    joint = np.exp(np.asarray(mode_joint_log_probs(post["x"]))).reshape(2, 3)
    if outside:
        parents = np.einsum("ab,c->bca", joint, np.asarray(post["c"].probs))
    else:
        # inference scores a Dirichlet table by its expected log, so the enumeration does
        model.modalities[0]["table"] = np.exp(np.asarray(before.expected_log_params()))
        exact = _exact(model)
        want = np.zeros(6)
        for o, (mass, _, _) in exact["by_conf"].items():
            want[o] = mass
        np.testing.assert_allclose(joint, want.reshape(2, 3), rtol=0, atol=TOL)
        parents = joint.T
    want_counts = np.zeros_like(counts)
    want_counts[model.modalities[0]["o"]] = parents
    np.testing.assert_allclose(counts, want_counts, rtol=0, atol=TOL)
    product = np.outer(np.asarray(post["a"].probs), np.asarray(post["b"].probs))
    assert np.abs(joint - product).max() > 1e-2


@pytest.mark.parametrize("learned", [False, True], ids=["point noise", "learned noise"])
@pytest.mark.parametrize("then", [False, True], ids=["alone", "then gaussian"])
def test_an_emission_on_two_own_parents_is_written_into_the_cluster(learned, then):
    """A Gaussian emission over ``a`` and ``b``, with a point noise or a learned one (its
    Student-t predictive): written into the cluster, the exact joint (A4)."""
    rng = np.random.default_rng(31 + learned)
    model = _model((2, 2), (0, 1), 2, rng=rng)
    if learned:
        mod = {
            "kind": "emission",
            "deps": (0, 1),
            "mniw": (
                rng.normal(size=(2, 2)),
                rng.uniform(1.0, 3.0, size=(2, 2)),
                rng.uniform(0.5, 2.0, size=(2, 2)),
                rng.uniform(3.0, 6.0, size=(2, 2)),
            ),
            "y": 0.4,
        }
    else:
        mod = {
            "kind": "emission",
            "deps": (0, 1),
            "c": rng.normal(size=(2, 2, 1)),
            "R": rng.uniform(0.3, 0.9, size=(2, 2, 1, 1)),
            "y": 0.4,
        }
    model.modalities = [mod]
    if then:
        model.modalities.append(_lg((1,), model.sizes, 1, rng))
    _check(model, mixture_k=len(model.w) * 2)


def test_a_neural_table_on_two_own_parents_is_written_into_the_cluster():
    """A frozen neural likelihood over ``a`` and ``b`` alone: its log-density table conditions
    the cluster's joint (A4)."""
    rng = np.random.default_rng(5)
    model = _model((2, 3), (0, 1), 1, rng=rng)
    decl = MLPConditional.from_shapes((2, 3), 1, key=jax.random.PRNGKey(4), depth=1, frozen=True)
    model.modalities = [
        {"kind": "neural", "deps": (0, 1), "decl": decl, "y": 0.3},
        _lg((0,), model.sizes, 1, rng),
    ]
    _check(model, mixture_k=len(model.w) * 2)


def test_a_tabular_modality_with_an_outside_parent_stays_in_the_sweep():
    """A tabular modality reading the own ``a`` and the outside ``c`` stays in the mean-field
    sweep: the cluster absorbs ``a``'s belief from it, and with ``a`` alone carrying the
    evidence to the cluster and no other evidence the result is the sweep's, the factor
    agreeing with ``a``'s belief."""
    rng = np.random.default_rng(6)
    model = _model((2, 2), (0,), 2, rng=rng)
    model.modalities = [_tab((0, 1), model.sizes, 2.0, rng)]
    post, _ = _infer(model)
    joint = np.exp(np.asarray(mode_joint_log_probs(post["x"])))
    np.testing.assert_allclose(joint, np.asarray(post["a"].probs), rtol=0, atol=TOL)


def test_presence_flags_and_support_of_cluster_evidence():
    """A tabular modality on two own parents is skipped when statically absent, selected under a
    traced flag, and flags its parents unsupported when its datum rules out every configuration
    with prior mass."""
    rng = np.random.default_rng(9)
    model = _model((2, 2), (0, 1), 1, rng=rng)
    model.modalities = [_tab((0, 1), model.sizes, 1.0, rng)]
    system, params, priors = _system(model)
    obs = _observations(model)
    absent, _ = system.infer_states(params, obs, priors=priors, present={"m0": False})
    for name in "ab":
        np.testing.assert_allclose(absent[name].probs, priors[name].probs, atol=TOL)

    run = jax.jit(
        lambda flag: system.infer_states(
            params, obs, priors=priors, present={"m0": flag}, detail=True
        )
    )
    on, detail_on = run(jnp.asarray(True))
    off, detail_off = run(jnp.asarray(False))
    assert _worst(on, detail_on, _exact(model), model) < TOL
    np.testing.assert_allclose(off["a"].probs, priors["a"].probs, atol=TOL)
    assert float(detail_off.log_evidence["m0"]) == 0.0
    # a datum no configuration with mass explains: its parents are flagged
    impossible = dataclasses.replace(model)
    table = model.modalities[0]["table"].copy()
    table[1] = 0.0
    table[0] = 1.0 - table[2]
    impossible.modalities = [{**model.modalities[0], "table": table}]
    system, params, priors = _system(impossible)
    _, detail = system.infer_states(params, obs, priors=priors, detail=True)
    assert bool(detail.unsupported["a"]) and bool(detail.unsupported["b"])
    system, params, priors = _system(model)
    _, detail = system.infer_states(params, obs, priors=priors, detail=True)
    assert not bool(detail.unsupported["a"]) and not bool(detail.unsupported["b"])


# ------------------------------------------------- A5: two clusters sharing one parent


def test_two_clusters_sharing_one_mode_parent_are_exact():
    """``x`` switches on ``g`` and ``a``, ``w`` on ``g`` and ``b``: a tree ``x - g - w``. A
    switching modality on each, then one on ``x`` again; every marginal, both factors and the
    total evidence are the exact joint's (A5), and the closing pass leaves each cluster's
    marginal for ``g`` equal to ``g``'s belief."""
    rng = np.random.default_rng(11)
    sizes = (2, 2, 2)  # g, a, b
    p_g = rng.dirichlet(np.full(2, 3.0))
    beliefs = [p_g]
    k = 2
    tables = {}
    priors_x = {}
    for name in ("x", "w"):
        m_o = 4
        given_g = rng.dirichlet(np.full(2, 2.0), size=2)  # p(a | g) or p(b | g)
        mass = (p_g[:, None] * given_g).reshape(-1)
        beliefs.append(mass.reshape(2, 2).sum(0))
        w = np.repeat(mass, k) * rng.dirichlet(np.full(k, 3.0), size=m_o).reshape(-1)
        tables[name] = np.repeat(np.eye(m_o), k, axis=0)
        priors_x[name] = (
            w / w.sum(),
            rng.normal(size=(m_o * k, 1)),
            rng.uniform(0.3, 0.6, size=(m_o * k, 1, 1)),
        )
    ys = {"y1": (0, 0.4), "y2": (2, -0.3), "y3": (1, 0.8)}  # (read parent, datum)
    heads = {
        n: (rng.normal(size=2) * 0.5 + 1.0, rng.normal(size=2) * 0.3, rng.uniform(0.3, 0.7, size=2))
        for n in ys
    }
    factor_of = {"y1": "x", "y2": "w", "y3": "x"}
    own_of = {"x": (0, 1), "w": (0, 2)}
    system = System(
        A_deps=((3, 0), (4, 2), (3, 1)),
        B_deps=((), (), (), (0, 1), (0, 2)),
        controlled=(False,) * 5,
        policy_len=1,
        mixture_k=k * 4 * 2,
        mixture_schedule="mode_aligned",
        modality_names=tuple(ys),
        state_names=("g", "a", "b", "x", "w"),
    )

    def lg(n):
        h, c, r = heads[n]
        return LinearGaussianObservation(
            H=jnp.asarray(h).reshape(2, 1, 1),
            c=jnp.asarray(c).reshape(2, 1),
            noise=jnp.asarray(r).reshape(2, 1, 1),
        )

    def innov(n_parents):
        return ConditionalGaussian(
            loc=jnp.zeros((2,) * n_parents + (1,)),
            chol=jnp.broadcast_to(0.1 * jnp.eye(1), (2,) * n_parents + (1, 1)),
            parent_ndims=n_parents,
        )

    flat = {
        n: ConditionalCategorical(log_table=jnp.log(jnp.full((2, 1), 0.5)), parent_ndims=1)
        for n in "gab"
    }
    priors = {
        n: Categorical.from_probs(jnp.asarray(b)) for n, b in zip("gab", beliefs, strict=True)
    }
    for name in ("x", "w"):
        w, mu, sd = priors_x[name]
        priors[name] = ModeMixtureGaussian(
            log_weights=jnp.log(jnp.asarray(w)),
            means=jnp.asarray(mu),
            chols=jnp.asarray(sd),
            mode_log_probs=jnp.log(jnp.asarray(tables[name])),
            parent_sizes=(2, 2),
        )
    params = SystemParams(
        likelihood={n: lg(n) for n in ys},
        transition={
            **flat,
            "x": LinearGaussianTransition(F=jnp.eye(1), innovations=innov(2)),
            "w": LinearGaussianTransition(F=jnp.eye(1), innovations=innov(2)),
        },
        initial_state_prior=priors,
        obs_targets={},
        state_targets={},
        terminal_targets={},
    )
    post, detail = system.infer_states(
        params, {n: jnp.asarray([v[1]]) for n, v in ys.items()}, priors=priors, detail=True
    )
    # enumeration over (z_x, z_w, g, a, b)
    total = 0.0
    marg = [np.zeros(2) for _ in range(3)]
    for zx, zw in itertools.product(range(8), range(8)):
        for cfg in _configs(sizes):
            p = 1.0
            branch = {}
            for name in ("x", "w"):
                w, mu, sd = priors_x[name]
                z = zx if name == "x" else zw
                o = np.ravel_multi_index(tuple(cfg[g] for g in own_of[name]), (2, 2))
                p *= w[z] * tables[name][z, o]
                branch[name] = [mu[z, 0], sd[z, 0, 0] ** 2]
            p /= p_g[cfg[0]]  # p(g) p(z_x, a | g) p(z_w, b | g)
            if p == 0.0:
                continue
            for n, (read, y) in ys.items():
                h, c, r = (a[cfg[read]] for a in heads[n])
                m, v = branch[factor_of[n]]
                s = h * h * v + r * r
                p *= stats.norm.pdf(y, h * m + c, np.sqrt(s))
                gain = v * h / s
                branch[factor_of[n]] = [m + gain * (y - h * m - c), v - gain * h * v]
            total += p
            for g in range(3):
                marg[g][cfg[g]] += p
    for g, name in enumerate("gab"):
        np.testing.assert_allclose(post[name].probs, marg[g] / total, rtol=0, atol=TOL)
    got = sum(float(v) for v in detail.log_evidence.values())
    np.testing.assert_allclose(got, np.log(total), rtol=0, atol=TOL)
    for name in ("x", "w"):
        joint = np.exp(np.asarray(mode_joint_log_probs(post[name]))).reshape(2, 2)
        np.testing.assert_allclose(joint.sum(1), post["g"].probs, rtol=0, atol=TOL)


# --------------------------------------------- A6, B: the multi-tick filter by enumeration


STICKY = np.array([[0.8, 0.3], [0.2, 0.7]])  # T[a', a]


def _filter_system(mixture_k, reads):
    d = 1
    system = System(
        A_deps=((1, *reads),),
        B_deps=((0,), (0,)),
        controlled=(False, False),
        policy_len=1,
        mixture_k=mixture_k,
        mixture_schedule="mode_aligned",
        modality_names=("y",),
        state_names=("a", "x"),
    )
    m_p = 2 if reads else 1
    params = SystemParams(
        likelihood={
            "y": LinearGaussianObservation(
                H=jnp.asarray([1.0, 0.6][:m_p]).reshape(*((2,) if reads else ()), 1, d),
                c=jnp.asarray([0.0, 0.3][:m_p]).reshape(*((2,) if reads else ()), 1),
                noise=jnp.asarray([0.3, 0.7][:m_p]).reshape(*((2,) if reads else ()), 1, 1),
            )
        },
        transition={
            "a": ConditionalCategorical(
                log_table=jnp.log(jnp.asarray(STICKY))[:, :, None], parent_ndims=2
            ),
            "x": LinearGaussianTransition(
                F=jnp.asarray([[[0.9]], [[1.1]]]),
                innovations=ConditionalGaussian(
                    loc=jnp.asarray([[-0.5], [0.6]]),
                    chol=jnp.asarray([[[0.3]], [[0.2]]]),
                    parent_ndims=1,
                ),
            ),
        },
        initial_state_prior={
            "a": Categorical.from_probs(jnp.asarray([0.5, 0.5])),
            "x": Gaussian(loc=jnp.zeros(1), chol=jnp.eye(1)),
        },
        obs_targets={},
        state_targets={},
        terminal_targets={},
    )
    return system, params


@pytest.mark.parametrize("mixture_k", [32, 33])
@pytest.mark.parametrize("reads", [(), (0,)], ids=["non-switching", "switching"])
def test_a_multi_tick_filter_matches_the_exact_filter(reads, mixture_k):
    """Three ticks of infer and predict from a correlated mode-joint prior, ``mixture_k`` large
    enough that nothing live merges (a multiple of the two configurations or not): the parent's
    beliefs, the factor's moments and every tick's evidence are the exact filter's (A6, B)."""
    system, params = _filter_system(mixture_k, reads)
    prior_x = ModeMixtureGaussian(
        log_weights=jnp.log(jnp.asarray([0.5, 0.2, 0.3])),
        means=jnp.asarray([[-0.5], [0.4], [1.0]]),
        chols=jnp.asarray([[[0.4]], [[0.3]], [[0.5]]]),
        mode_log_probs=jnp.log(jnp.asarray([[0.9, 0.1], [0.4, 0.6], [0.0, 1.0]])),
        parent_sizes=(2,),
    )
    joint = np.array([0.5, 0.2, 0.3]) @ np.array([[0.9, 0.1], [0.4, 0.6], [0.0, 1.0]])
    beliefs = {"a": Categorical.from_probs(jnp.asarray(joint)), "x": prior_x}
    # the exact filter: branches (weight, a, mean, var)
    branches = []
    for z, (w, t) in enumerate(
        zip([0.5, 0.2, 0.3], [[0.9, 0.1], [0.4, 0.6], [0.0, 1.0]], strict=True)
    ):
        for a in range(2):
            if w * t[a] > 0:
                branches.append((w * t[a], a, [-0.5, 0.4, 1.0][z], [0.4, 0.3, 0.5][z] ** 2))
    data = [0.3, -0.4, 1.1]
    h_, c_, r_ = [1.0, 0.6], [0.0, 0.3], [0.3, 0.7]
    worst = 0.0
    for t, y in enumerate(data):
        if t:
            beliefs = system.update_empirical_prior(params, beliefs, {})
            assert isinstance(beliefs["x"], ModeMixtureGaussian)
            grown = []
            for w, a, m, v in branches:
                for a2 in range(2):
                    f = [0.9, 1.1][a2]
                    grown.append(
                        (
                            w * STICKY[a2, a],
                            a2,
                            f * m + [-0.5, 0.6][a2],
                            f * f * v + [0.3, 0.2][a2] ** 2,
                        )
                    )
            branches = grown
        beliefs, detail = system.infer_states(
            params, {"y": jnp.asarray([y])}, priors=beliefs, detail=True
        )
        new, ev = [], 0.0
        for w, a, m, v in branches:
            j = a if reads else 0
            s = h_[j] ** 2 * v + r_[j] ** 2
            lik = stats.norm.pdf(y, h_[j] * m + c_[j], np.sqrt(s))
            gain = v * h_[j] / s
            new.append((w * lik, a, m + gain * (y - h_[j] * m - c_[j]), v - gain * h_[j] * v))
            ev += w * lik
        total = sum(b[0] for b in branches)
        branches = [(w / ev, a, m, v) for w, a, m, v in new]
        worst = max(worst, abs(float(detail.log_evidence["y"]) - np.log(ev / total)))
        pa = np.array([sum(b[0] for b in branches if b[1] == lv) for lv in range(2)])
        worst = max(worst, np.max(np.abs(np.asarray(beliefs["a"].probs) - pa)))
        mean = sum(w * m for w, _, m, _ in branches)
        var = sum(w * (v + m * m) for w, _, m, v in branches) - mean**2
        got_mean, got_cov = _moments(beliefs["x"])
        worst = max(worst, abs(got_mean[0] - mean), abs(got_cov[0, 0] - var))
    assert worst < TOL, worst


def test_prediction_of_a_soft_table_and_its_parents_marginal():
    """One prediction from tables that are not one-hot: component ``z`` grows into ``a'`` at
    ``q(z) Σ_a q(a | z) T(a' | a)``, and ``a``'s predicted belief is the predicted cluster's
    marginal (B)."""
    system, params = _filter_system(8, ())
    w = np.array([0.6, 0.4])
    t = np.array([[0.7, 0.3], [0.2, 0.8]])
    prior_x = ModeMixtureGaussian(
        log_weights=jnp.log(jnp.asarray(w)),
        means=jnp.asarray([[-0.5], [0.4]]),
        chols=jnp.asarray([[[0.4]], [[0.3]]]),
        mode_log_probs=jnp.log(jnp.asarray(t)),
        parent_sizes=(2,),
    )
    joint = w @ t
    beliefs = {"a": Categorical.from_probs(jnp.asarray(joint)), "x": prior_x}
    pred = system.update_empirical_prior(params, beliefs, {})
    want = (w[:, None] * (t @ STICKY.T)).sum(0)
    np.testing.assert_allclose(pred["a"].probs, want, rtol=0, atol=TOL)
    mass, mean, cov = (np.asarray(a) for a in configuration_moments(pred["x"]))
    np.testing.assert_allclose(mass, want, rtol=0, atol=TOL)
    for a2 in range(2):
        f, b, q = [0.9, 1.1][a2], [-0.5, 0.6][a2], [0.3, 0.2][a2]
        wz = w * (t @ STICKY.T)[:, a2]
        wz = wz / wz.sum()
        m = f * np.array([-0.5, 0.4]) + b
        v = f * f * np.array([0.16, 0.09]) + q * q
        np.testing.assert_allclose(mean[a2, 0], wz @ m, rtol=0, atol=TOL)
        np.testing.assert_allclose(cov[a2, 0, 0], wz @ (v + m * m) - (wz @ m) ** 2, atol=TOL)


# -------------------------------------------------------------- C: the planner's predictive


def test_the_switching_predictive_reads_the_mode_joint():
    """The planner's predictive of a modality switching on the own ``a`` and the outside ``c``,
    on a factor with soft tables: its pair weights are ``q(z) Σ_{c ⊇ j} q(c | z)`` times the
    outside belief, so its density at a point and its conditional entropy are the
    enumeration's (C); the planner's carry holds the posterior as it is."""
    rng = np.random.default_rng(13)
    tables = rng.dirichlet(np.full(4, 1.5), size=3)  # over (a, b)
    w = rng.dirichlet(np.full(3, 2.0))
    mu, sd = rng.normal(size=(3, 1)), rng.uniform(0.3, 0.7, size=(3, 1, 1))
    q = ModeMixtureGaussian(
        log_weights=jnp.log(jnp.asarray(w)),
        means=jnp.asarray(mu),
        chols=jnp.asarray(sd),
        mode_log_probs=jnp.log(jnp.asarray(tables)),
        parent_sizes=(2, 2),
    )
    joint = (w @ tables).reshape(2, 2)
    q_c = np.array([0.3, 0.5, 0.2])
    qs = (
        Categorical.from_probs(jnp.asarray(joint.sum(1))),
        Categorical.from_probs(jnp.asarray(joint.sum(0))),
        Categorical.from_probs(jnp.asarray(q_c)),
        q,
    )
    H = rng.normal(size=(2, 3, 1, 1)) + 1.0
    c = rng.normal(size=(2, 3, 1))
    R = rng.uniform(0.2, 0.6, size=(2, 3, 1, 1))
    model = LinearGaussianObservation(H=jnp.asarray(H), c=jnp.asarray(c), noise=jnp.asarray(R))
    modes = continuous.switching_modes(qs, (3, 0, 2), (0, 1))
    pred = continuous.predictive_obs(q, model, modes)
    for y in (-0.7, 0.2, 1.3):
        want = 0.0
        for z, a, b, cc in itertools.product(range(3), range(2), range(2), range(3)):
            p = w[z] * tables[z, a * 2 + b] * q_c[cc]
            s = H[a, cc, 0, 0] ** 2 * sd[z, 0, 0] ** 2 + R[a, cc, 0, 0] ** 2
            want += p * stats.norm.pdf(y, H[a, cc, 0, 0] * mu[z, 0] + c[a, cc, 0], np.sqrt(s))
        np.testing.assert_allclose(float(jnp.exp(pred.log_prob(jnp.asarray([y])))), want, atol=TOL)
    h = 0.5 * np.log(2 * np.pi * np.e * R[..., 0, 0] ** 2)  # (a, c)
    want = sum(joint[a].sum() * q_c[cc] * h[a, cc] for a in range(2) for cc in range(3))
    got = continuous.conditional_obs_entropy(model, modes, q=q)
    np.testing.assert_allclose(float(got), want, rtol=0, atol=TOL)


def test_the_planner_carry_is_the_posterior_at_the_budget():
    """``planner_context`` carries a cluster factor's posterior as it is when it holds
    ``mixture_k`` components (C)."""
    model = _model((2,), (0,), 2)
    model.modalities = [_lg((0,), model.sizes, 1, RNG)]
    system, params, priors = _system(model)
    post, _ = system.infer_states(params, _observations(model), priors=priors)
    ctx = system.planner_context(params, post)
    carried = ctx.init_beliefs[system.state_names.index("x")]
    assert isinstance(carried, ModeMixtureGaussian)
    for a, b in zip(jax.tree.leaves(carried), jax.tree.leaves(post["x"]), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ------------------------------------------------------------------------ D: the surplus


def test_the_surplus_changes_results_only_when_raised():
    """A switching modality on a factor whose grown pairs exceed the budget: the default and an
    explicit zero surplus agree bit for bit, a surplus of one merges across configurations
    instead and gives a different factor (its moments and the evidence unchanged); a negative
    surplus is refused (D)."""
    rng = np.random.default_rng(17)
    model = _model((2, 3), (0,), 3, rng=rng)
    model.modalities = [_lg((1,), model.sizes, 1, rng), _lg((), model.sizes, 1, rng)]
    system, params, priors = _system(model, mixture_k=4)
    obs = _observations(model)
    base, d0 = system.infer_states(params, obs, priors=priors, detail=True)
    zero, _ = dataclasses.replace(system, mixture_surplus=0).infer_states(
        params, obs, priors=priors
    )
    one, d1 = dataclasses.replace(system, mixture_surplus=1).infer_states(
        params, obs, priors=priors, detail=True
    )
    for a, b in zip(jax.tree.leaves(base), jax.tree.leaves(zero), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert not np.allclose(np.asarray(one["x"].means), np.asarray(base["x"].means))
    np.testing.assert_allclose(float(d1.log_evidence["m0"]), float(d0.log_evidence["m0"]), atol=TOL)
    assert float(d0.folded_mass["m0"]) == 0.0 and float(d1.folded_mass["m0"]) == 0.0
    with pytest.raises(ValueError, match="mixture_surplus"):
        dataclasses.replace(system, mixture_surplus=-1)


# -------------------------------------------------------- gradients, float32 and jit


def test_gradients_are_finite_at_dead_components_and_zero_table_entries():
    """A dead component and table entries of zero, a switching modality with an outside parent
    and a tabular one on two own parents: the loss's gradients with respect to the datum and the
    prior's arrays are finite."""
    rng = np.random.default_rng(19)
    model = _model((2, 2, 2), (0, 1), 1, rng=rng, dead=(1,))
    model.modalities = [_tab((0, 1), model.sizes, 1.0, rng), _lg((0, 2), model.sizes, 1, rng)]
    system, params, priors = _system(model, mixture_k=8)

    def loss(prior, y):
        obs = {**_observations(model), "m1": y}
        post, detail = system.infer_states(params, obs, priors={**priors, "x": prior}, detail=True)
        mean, _ = post["x"].mixture.mean(), None
        return detail.free_energy + jnp.sum(mean) + jnp.sum(post["c"].probs * jnp.arange(2.0))

    grads = jax.grad(loss, argnums=(0, 1))(priors["x"], jnp.asarray([0.3]))
    for leaf in jax.tree.leaves(grads):
        assert np.all(np.isfinite(np.asarray(leaf)))


def test_float32_under_jit_stays_float32():
    """A float32 model under 64-bit mode, inferred and predicted under ``jit``: every floating
    leaf is float32, and the values agree with the float64 run to float32 precision."""
    rng = np.random.default_rng(23)
    model = _model((2, 2), (0, 1), 1, rng=rng)
    model.modalities = [_tab((0, 1), model.sizes, 1.0, rng), _lg((1,), model.sizes, 1, rng)]
    system, params, priors = _system(model, dtype=jnp.float32)
    obs = {
        k: v.astype(jnp.float32) if v.dtype.kind == "f" else v
        for k, v in _observations(model).items()
    }

    @jax.jit
    def run(p, b, o):
        post, detail = system.infer_states(p, o, priors=b, detail=True)
        return post, detail, system.update_empirical_prior(p, post, {})

    post, detail, pred = run(params, priors, obs)
    for leaf in jax.tree.leaves((post, detail, pred)):
        a = np.asarray(leaf)
        if a.dtype.kind == "f":
            assert a.dtype == np.float32
    assert _worst(post, detail, _exact(model), model) < 1e-5


def test_a_sampled_posterior_draws_the_cluster_and_its_parents_jointly():
    """``infer_states(key=)`` collapses a cluster factor onto one draw of (component,
    configuration, state), kept a ModeMixtureGaussian, and each own parent onto the drawn
    configuration's level; over many keys the drawn configurations follow the joint posterior."""
    model = _model((2, 2), (0, 1), 2, rng=np.random.default_rng(29))
    model.modalities = [_lg((0,), model.sizes, 1, np.random.default_rng(30))]
    system, params, priors = _system(model, mixture_k=len(model.w) * 2)
    obs = _observations(model)
    post, _ = system.infer_states(params, obs, priors=priors)
    joint = np.exp(np.asarray(mode_joint_log_probs(post["x"])))

    def draw(key):
        b, _ = system.infer_states(params, obs, priors=priors, key=key)
        return b["x"], b["a"].probs, b["b"].probs

    xs, a, b = jax.vmap(draw)(jax.random.split(jax.random.PRNGKey(0), 4000))
    assert isinstance(xs, ModeMixtureGaussian)
    conf = np.argmax(np.asarray(xs.mode_log_probs)[:, 0, :], axis=-1)
    np.testing.assert_array_equal(np.argmax(np.asarray(a), -1), conf // 2)
    np.testing.assert_array_equal(np.argmax(np.asarray(b), -1), conf % 2)
    freq = np.bincount(conf, minlength=4) / len(conf)
    np.testing.assert_allclose(freq, joint, atol=0.03)


def test_in_order_keeps_slot_order_and_falls_back_to_the_same_merge():
    """``reduce_mode_mixture(in_order=True)``: when every configuration's live candidates fit its
    slots, they keep their slot order with the dead ones after, whatever their weights; when one
    does not, each configuration's slots are the default reduction's (Runnalls within the
    configuration), in slot order rather than descending weight."""
    from hybrid_aif.distributions import reduce_mode_mixture
    from hybrid_aif.inference.mode_mixture import grown_mode_mixture

    rng = np.random.default_rng(37)
    k, m, d = 4, 2, 2
    lw = np.log(rng.dirichlet(np.ones(k * m)))
    lw[[2, 3, 4, 5]] = -np.inf  # configuration 0 keeps slots 0, 6; configuration 1 slots 1, 7
    lw[[0, 1]] = np.log([0.01, 0.02])  # light candidates first in slot order
    grown = grown_mode_mixture(
        MixtureGaussian(
            log_weights=jnp.asarray(lw),
            means=jnp.asarray(rng.normal(size=(k * m, d))),
            chols=jnp.asarray(np.broadcast_to(0.4 * np.eye(d), (k * m, d, d)).copy()),
        ),
        (m,),
    )
    red, dropped = reduce_mode_mixture(grown, k, in_order=True)
    np.testing.assert_array_equal(np.asarray(red.means), np.asarray(grown.means)[[0, 6, 1, 7]])
    assert float(dropped) == 0.0
    full = grown_mode_mixture(
        MixtureGaussian(
            log_weights=jnp.asarray(np.log(rng.dirichlet(np.ones(k * m)))),
            means=grown.means,
            chols=grown.chols,
        ),
        (m,),
    )
    got, _ = reduce_mode_mixture(full, k, in_order=True)
    want, _ = reduce_mode_mixture(full, k)

    def by_weight(q):  # each configuration's slots, heaviest first
        lw = np.asarray(q.log_weights).reshape(m, -1)
        order = np.argsort(-lw, axis=1, kind="stable") + np.arange(m)[:, None] * (k // m)
        return [np.asarray(a)[order.reshape(-1)] for a in jax.tree.leaves(q)]

    for a, b in zip(by_weight(got), by_weight(want), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


# ------------------------------------------------------- the bank layout and the folded mass


def test_an_independent_prior_beyond_the_slots_is_reduced_within_each_configuration():
    """Four components independent of a two-level ``a`` with ``mixture_k`` 4 (two slots per
    configuration) under a switching modality: the prior is not known to lie in banks, so every
    configuration's four live pairs are reduced by Runnalls within the configuration, which keeps
    its mass, mean and covariance; the parents, the evidence and each configuration's moments are
    the enumeration's, nothing is folded, and the posterior lies in banks over ``a``."""
    model = _model((2,), (0,), 2, correlated=False, rng=np.random.default_rng(41))
    model.modalities = [_lg((0,), model.sizes, 1, np.random.default_rng(42))]
    system, params, priors = _system(model, mixture_k=4)
    assert priors["x"].banked_parents == 0
    post, detail = system.infer_states(params, _observations(model), priors=priors, detail=True)
    exact = _exact(model)
    np.testing.assert_allclose(post["a"].probs, exact["marginals"][0], rtol=0, atol=TOL)
    np.testing.assert_allclose(float(detail.log_evidence["m0"]), exact["log_ev"], atol=TOL)
    mass, mean, cov = (np.asarray(a) for a in configuration_moments(post["x"]))
    for o, (want_mass, want_mean, want_cov) in exact["by_conf"].items():
        np.testing.assert_allclose(mass[o], want_mass, rtol=0, atol=TOL)
        np.testing.assert_allclose(mean[o], want_mean, rtol=0, atol=TOL)
        np.testing.assert_allclose(cov[o], want_cov, rtol=0, atol=TOL)
    assert float(detail.folded_mass["m0"]) == 0.0
    assert post["x"].banked_parents == 1 and post["x"].num_components == 4


def test_the_carried_form_and_every_step_keep_the_bank_layout():
    """The planning carry and the initial priors hold a cluster factor in banks over its own
    parents; a switching update, a non-switching one and a prediction keep that, and the
    folded mass stays zero."""
    model = _model((2, 2), (0, 1), 2, correlated=False, rng=np.random.default_rng(43))
    model.modalities = [_lg((0,), model.sizes, 1, RNG), _lg((), model.sizes, 1, RNG)]
    system, params, priors = _system(model, mixture_k=8)
    ctx = system.planner_context(params, priors)
    assert ctx.init_beliefs[2].banked_parents == 2
    start = system.initial_priors(params)["x"]
    assert start.banked_parents == 2 and start.num_components == 8
    post, detail = system.infer_states(
        params, _observations(model), priors={**priors, "x": start}, detail=True
    )
    assert post["x"].banked_parents == 2 and float(detail.folded_mass["m0"]) == 0.0
    assert system.update_empirical_prior(params, post, {})["x"].banked_parents == 2


def test_a_belief_wrongly_recorded_in_banks_is_folded_and_the_mass_reported():
    """A belief recorded as lying in banks over ``a`` while every component's table is soft:
    the update keeps the slots' worth of candidates per configuration and folds the rest, mass
    preserving, and reports the mass it folded; the evidence, the parents' posteriors and each
    configuration's mass, mean and covariance are still the enumeration's."""
    model = _model((2,), (0,), 2, correlated=False, rng=np.random.default_rng(44))
    model.modalities = [_lg((0,), model.sizes, 1, np.random.default_rng(45))]
    honest = _prior(model)
    wrong = ModeMixtureGaussian(
        log_weights=honest.log_weights,
        means=honest.means,
        chols=honest.chols,
        mode_log_probs=honest.mode_log_probs,
        parent_sizes=honest.parent_sizes,
        banked_parents=1,
    )
    system, params, priors = _system(model, mixture_k=4, prior=wrong)
    post, detail = system.infer_states(params, _observations(model), priors=priors, detail=True)
    folded = float(detail.folded_mass["m0"])
    assert folded > 0.01
    exact = _exact(model)
    np.testing.assert_allclose(float(detail.log_evidence["m0"]), exact["log_ev"], atol=TOL)
    np.testing.assert_allclose(post["a"].probs, exact["marginals"][0], rtol=0, atol=TOL)
    mass, mean, cov = (np.asarray(a) for a in configuration_moments(post["x"]))
    for o, (want_mass, want_mean, want_cov) in exact["by_conf"].items():
        np.testing.assert_allclose(mass[o], want_mass, rtol=0, atol=TOL)
        np.testing.assert_allclose(mean[o], want_mean, rtol=0, atol=TOL)
        np.testing.assert_allclose(cov[o], want_cov, rtol=0, atol=TOL)


# ------------------------------------------------- agreement at the end of the tick, and order


def _agreement(system, post):
    """The largest gap between a cluster's marginal for a parent and that parent's belief."""
    from hybrid_aif.objectives.hybrid import mode_cluster_parents

    families = system._families(system._p(system._params_in(_PARAMS[0], "t")))
    clusters = mode_cluster_parents(system._B, families, system.mixture_schedule)
    names = system.state_names
    gap = 0.0
    for f, own in enumerate(clusters):
        if not own:
            continue
        sizes = post[names[f]].parent_sizes
        joint = np.exp(np.asarray(mode_joint_log_probs(post[names[f]]))).reshape(sizes)
        for i, g in enumerate(own):
            marginal = joint.sum(axis=tuple(j for j in range(len(own)) if j != i))
            gap = max(gap, np.max(np.abs(marginal - np.asarray(post[names[g]].probs))))
    return gap


_PARAMS = [None]


def _infer_with(system, params, obs, priors, **kw):
    _PARAMS[0] = params
    return system.infer_states(params, obs, priors=priors, detail=True, **kw)


def _single_tabs_model(lg_present):
    rng = np.random.default_rng(51)
    model = _model((2, 3), (0, 1), 2, rng=rng)
    model.modalities = [_tab((0,), model.sizes, 2.0, rng), _tab((1,), model.sizes, 2.0, rng)]
    model.modalities.append(_lg((), model.sizes, 1, rng))
    return model, lg_present


@pytest.mark.parametrize("how", ["static", "traced"])
def test_a_cluster_with_no_update_absorbs_evidence_on_two_parents_at_the_end(how):
    """Tabular evidence on ``a`` and on ``b`` separately (the sweep), ``x``'s own modality absent
    (statically or under a run-time flag): at the end of the tick the cluster absorbs both
    parents' beliefs; every parent then equals the cluster's marginal, and the parents, the
    factor and the tick's total evidence (``-free_energy``) are the exact joint's."""
    model, _ = _single_tabs_model(False)
    system, params, priors = _system(model)
    obs = _observations(model)
    if how == "static":
        post, detail = _infer_with(system, params, obs, priors, present={"m2": False})
    else:
        post, detail = jax.jit(
            lambda flag: _infer_with(system, params, obs, priors, present={"m2": flag})
        )(jnp.asarray(False))
    exact = _exact(model, model.modalities[:2])
    for name, want in zip("ab", exact["marginals"], strict=True):
        np.testing.assert_allclose(post[name].probs, want, rtol=0, atol=TOL)
    np.testing.assert_allclose(float(-detail.free_energy), exact["log_ev"], rtol=0, atol=TOL)
    mean, cov = _moments(post["x"])
    np.testing.assert_allclose(mean, exact["mean"], rtol=0, atol=TOL)
    np.testing.assert_allclose(cov, exact["cov"], rtol=0, atol=TOL)
    assert _agreement(system, post) < 1e-12


def _two_clusters(seq, seed, outside=False):
    """``x`` holds (g, a), ``w`` holds (g, b); ``c`` (3 levels) is outside both. ``seq`` lists the
    modalities as (factor, reads). Returns the system, params, priors, data and an exact
    enumeration closure ``exact(present)``."""
    from scipy import stats as st

    rng = np.random.default_rng(seed)
    sizes = (2, 2, 2, 3)
    p_g = rng.dirichlet(np.ones(2) * 3)
    beliefs = [p_g, None, None, rng.dirichlet(np.ones(3) * 2)]
    pri = {}
    for name, own in (("x", (0, 1)), ("w", (0, 2))):
        mass = (p_g[:, None] * rng.dirichlet(np.ones(2) * 2, size=2)).reshape(-1)
        w = np.repeat(mass, 2) * rng.dirichlet(np.ones(2) * 3, size=4).reshape(-1)
        pri[name] = (w / w.sum(), np.repeat(np.eye(4), 2, axis=0), rng.normal(size=8),
                     rng.uniform(0.3, 0.6, size=8), own)  # fmt: skip
        beliefs[own[1]] = mass.reshape(2, 2).sum(0)
    mods = []
    for fac, reads in seq:
        mp = int(np.prod([sizes[r] for r in reads])) if reads else 1
        mods.append((fac, reads, rng.normal(size=mp) * 0.4 + 1, rng.normal(size=mp) * 0.3,
                     rng.uniform(0.3, 0.7, size=mp), rng.normal() * 0.8))  # fmt: skip
    idx = {"x": 4, "w": 5}
    system = System(
        A_deps=tuple((idx[f], *r) for f, r, *_ in mods),
        B_deps=((), (), (), (), (0, 1), (0, 2)),
        controlled=(False,) * 6,
        policy_len=1,
        mixture_k=48,
        mixture_schedule="mode_aligned",
        modality_names=tuple(f"m{i}" for i in range(len(mods))),
        state_names=("g", "a", "b", "c", "x", "w"),
    )
    lik = {
        f"m{i}": LinearGaussianObservation(
            H=jnp.asarray(h).reshape(*(sizes[q] for q in r), 1, 1),
            c=jnp.asarray(c).reshape(*(sizes[q] for q in r), 1),
            noise=jnp.asarray(rr).reshape(*(sizes[q] for q in r), 1, 1),
        )
        for i, (_, r, h, c, rr, _) in enumerate(mods)
    }
    flat = {
        n: ConditionalCategorical(log_table=jnp.log(jnp.full((k, 1), 1.0 / k)), parent_ndims=1)
        for n, k in zip("gabc", sizes, strict=True)
    }
    innov = ConditionalGaussian(
        loc=jnp.zeros((2, 2, 1)), chol=jnp.broadcast_to(0.1 * jnp.eye(1), (2, 2, 1, 1)),
        parent_ndims=2,
    )  # fmt: skip
    priors = {
        n: Categorical.from_probs(jnp.asarray(b)) for n, b in zip("gabc", beliefs, strict=True)
    }
    for name in ("x", "w"):
        w, t, mu, v, _ = pri[name]
        with np.errstate(divide="ignore"):
            priors[name] = ModeMixtureGaussian(
                log_weights=jnp.log(jnp.asarray(w)), means=jnp.asarray(mu)[:, None],
                chols=jnp.asarray(np.sqrt(v))[:, None, None],
                mode_log_probs=jnp.log(jnp.asarray(t)), parent_sizes=(2, 2), banked_parents=2,
            )  # fmt: skip
    params = SystemParams(
        likelihood=lik,
        transition={**flat, "x": LinearGaussianTransition(F=jnp.eye(1), innovations=innov),
                    "w": LinearGaussianTransition(F=jnp.eye(1), innovations=innov)},
        initial_state_prior=priors, obs_targets={}, state_targets={}, terminal_targets={},
    )  # fmt: skip
    obs = {f"m{i}": jnp.asarray([m[5]]) for i, m in enumerate(mods)}

    def exact(present):
        total, marg, joint = 0.0, [np.zeros(k) for k in sizes], np.zeros((2, 2, 2))
        for zx, zw in itertools.product(range(8), range(8)):
            for cfg in _configs(sizes):
                p, br = beliefs[3][cfg[3]] / p_g[cfg[0]], {}
                for name, z in (("x", zx), ("w", zw)):
                    w, t, mu, v, own = pri[name]
                    p *= w[z] * t[z, np.ravel_multi_index(tuple(cfg[g] for g in own), (2, 2))]
                    br[name] = [mu[z], v[z]]
                if p == 0:
                    continue
                for (fac, r, h, c, rr, y), on in zip(mods, present, strict=True):
                    if not on:
                        continue
                    j = (
                        int(
                            np.ravel_multi_index(
                                tuple(cfg[q] for q in r), tuple(sizes[q] for q in r)
                            )
                        )
                        if r
                        else 0
                    )  # noqa: E501
                    m_, v_ = br[fac]
                    sv = h[j] ** 2 * v_ + rr[j] ** 2
                    p *= st.norm.pdf(y, h[j] * m_ + c[j], np.sqrt(sv))
                    gain = v_ * h[j] / sv
                    br[fac] = [m_ + gain * (y - h[j] * m_ - c[j]), v_ - gain * h[j] * v_]
                total += p
                joint[cfg[0], cfg[1], cfg[2]] += p
                for g in range(4):
                    marg[g][cfg[g]] += p
        exact.joint = joint / total
        return [mg / total for mg in marg], np.log(total)

    return system, params, priors, obs, exact


@pytest.mark.parametrize(
    ("seq", "off"),
    [
        ((("x", (0,)), ("w", (2,))), 1),
        ((("x", (1,)), ("w", (0,))), 1),
        ((("x", (1,)), ("w", (2,))), 0),
    ],
    ids=["x reads g, w reads b", "x reads a, w reads g", "x reads a, w reads b"],
)
def test_two_clusters_sharing_a_parent_agree_and_traced_absence_equals_static(seq, off):
    """Two clusters sharing ``g``, one modality absent statically or under a run-time flag: the
    two give the same numbers, which are the exact joint's, and every parent agrees with every
    cluster holding it."""
    system, params, priors, obs, exact = _two_clusters(seq, 30 + off)
    static, d_static = _infer_with(system, params, obs, priors, present={f"m{off}": False})
    traced, d_traced = jax.jit(
        lambda flag: _infer_with(system, params, obs, priors, present={f"m{off}": flag})
    )(jnp.asarray(False))
    marg, log_ev = exact([i != off for i in range(len(seq))])
    for post, det in ((static, d_static), (traced, d_traced)):
        for g, name in enumerate("gabc"):
            np.testing.assert_allclose(post[name].probs, marg[g], rtol=0, atol=TOL)
        np.testing.assert_allclose(float(-det.free_energy), log_ev, rtol=0, atol=TOL)
        assert _agreement(system, post) < 1e-12
    for name in "gabc":
        np.testing.assert_allclose(static[name].probs, traced[name].probs, rtol=0, atol=1e-12)


@pytest.mark.parametrize("traced", [False, True], ids=["eager", "traced"])
def test_clusters_joined_in_a_loop_still_agree(traced):
    """``x`` reads (g, c) and ``w`` reads c: both clusters append ``c`` and share ``g``, a loop.
    The posterior is an approximation there, but at the end of the tick every parent's belief
    equals every cluster's marginal for it."""
    system, params, priors, obs, _ = _two_clusters(((("x", (0, 3)), ("w", (3,)))), 60)
    if traced:
        post, _ = jax.jit(
            lambda flag: _infer_with(system, params, obs, priors, present={"m0": flag})
        )(jnp.asarray(True))
    else:
        post, _ = _infer_with(system, params, obs, priors)
    assert _agreement(system, post) < 1e-12


def _frustrated_ring(num_iters):
    """Three clusters in a ring over three binary parents, each holding two of them: two prior
    joints put nearly all their mass on equal levels, the third on unequal ones, so no
    assignment satisfies all three; one linear-Gaussian modality per cluster reads one parent."""
    rng = np.random.default_rng(3)
    cats, own = "gab", ((0, 1), (1, 2), (2, 0))
    names = ("x", "w", "v")
    d, o = (1 + 0.999) / 4, (1 - 0.999) / 4
    equal = np.array([[d, o], [o, d]])
    half = Categorical.from_probs(jnp.full(2, 0.5))
    priors = {n: half for n in cats}
    for name, joint in zip(names, (equal, equal, equal[:, ::-1]), strict=True):
        weights = np.repeat(joint.reshape(-1), 2) * rng.dirichlet(np.ones(2) * 3, size=4).reshape(
            -1
        )
        priors[name] = ModeMixtureGaussian(
            log_weights=jnp.log(jnp.asarray(weights / weights.sum())),
            means=jnp.asarray(rng.normal(size=(8, 1))),
            chols=jnp.asarray(np.sqrt(rng.uniform(0.3, 0.6, size=(8, 1, 1)))),
            mode_log_probs=jnp.asarray(np.where(np.repeat(np.eye(4), 2, axis=0) > 0, 0.0, -np.inf)),
            parent_sizes=(2, 2),
            banked_parents=2,
        )
    likelihood = {
        f"m{i}": LinearGaussianObservation(
            H=jnp.asarray(rng.normal(size=(2, 1, 1)) * 0.3 + 1),
            c=jnp.asarray(rng.normal(size=(2, 1)) * 1.5),
            noise=jnp.asarray(rng.uniform(0.2, 0.4, size=(2, 1, 1))),
        )
        for i in range(3)
    }
    transition = {
        n: ConditionalCategorical(log_table=jnp.log(jnp.full((2, 1), 0.5)), parent_ndims=1)
        for n in cats
    }
    innovations = ConditionalGaussian(
        loc=jnp.zeros((2, 2, 1)),
        chol=jnp.broadcast_to(0.1 * jnp.eye(1), (2, 2, 1, 1)),
        parent_ndims=2,
    )
    for name in names:
        transition[name] = LinearGaussianTransition(F=jnp.eye(1), innovations=innovations)
    system = System(
        A_deps=((3, 0), (4, 1), (5, 2)),
        B_deps=((), (), (), *own),
        controlled=(False,) * 6,
        policy_len=1,
        mixture_k=8,
        mixture_schedule="mode_aligned",
        num_iters=num_iters,
        modality_names=("m0", "m1", "m2"),
        state_names=(*cats, *names),
    )
    params = SystemParams(
        likelihood=likelihood,
        transition=transition,
        initial_state_prior=priors,
        obs_targets={},
        state_targets={},
        terminal_targets={},
    )
    obs = {f"m{i}": jnp.asarray([rng.normal() * 0.8]) for i in range(3)}
    return system, params, priors, obs


def test_the_rounds_on_a_loop_enter_the_free_energy_and_it_settles_with_them():
    """A ring whose prior joints contradict each other has not converged after 16 rounds: the
    free energy counts the rounds' normalisers, so it still moves with their number, and no
    longer does once the beliefs have stopped moving."""
    free_energy = {}
    for rounds in (16, 1500, 3000):
        system, params, priors, obs = _frustrated_ring(rounds)
        post, detail = _infer_with(system, params, obs, priors)
        free_energy[rounds] = float(detail.free_energy)
    assert _agreement(system, post) < 1e-10
    assert abs(free_energy[16] - free_energy[1500]) > 1e-3
    assert abs(free_energy[1500] - free_energy[3000]) < 1e-9


def test_a_tick_on_clusters_joined_in_a_loop_is_differentiable():
    """The settling rounds are a fixed count, so a posterior probability on a loop of clusters,
    which they set, has a finite gradient that matches a central difference; so has the free
    energy, which their normalisers enter."""
    system, params, priors, obs, _ = _two_clusters(((("x", (0, 3)), ("w", (3,)))), 60)

    def tick(shift):
        moved = jax.tree.map(
            lambda v: v + shift if jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating) else v, obs
        )
        post, detail = _infer_with(system, params, moved, priors)
        return jnp.stack([post["g"].probs[0], detail.free_energy])

    grad = np.asarray(jax.jacrev(tick)(jnp.asarray(0.0)))
    h = 1e-5
    central = np.asarray((tick(jnp.asarray(h)) - tick(jnp.asarray(-h))) / (2 * h))
    assert np.isfinite(grad).all() and abs(grad[0]) > 1e-3
    np.testing.assert_allclose(grad, central, rtol=1e-5, atol=1e-7)


def test_a_switching_modality_off_the_cluster_sends_its_message_into_the_cluster():
    """``x`` holds (a, b) and is observed first; ``w``, a mixture with no own parents, is then
    read by a modality switching on (a, b): its mode prior is ``x``'s joint and its message goes
    back into ``x``, so the parents, both factors' moments and the evidence are the exact
    joint's, and the parents agree with ``x``."""
    from scipy import stats as st

    rng = np.random.default_rng(71)
    model = _model((2, 2), (0, 1), 2, rng=rng)
    lg_x = _lg((), model.sizes, 1, rng)
    h2, c2, r2 = rng.normal(size=4) * 0.4 + 1, rng.normal(size=4) * 0.5, rng.uniform(0.3, 0.6, 4)
    ww, mw, vw = np.array([0.6, 0.4]), np.array([-0.4, 0.7]), np.array([0.3, 0.5])
    y1, y2 = 0.3, -0.5
    system = System(
        A_deps=((2,), (3, 0, 1)), B_deps=((), (), (0, 1), ()), controlled=(False,) * 4,
        policy_len=1, mixture_k=16, mixture_schedule="mode_aligned",
        modality_names=("y1", "y2"), state_names=("a", "b", "x", "w"),
    )  # fmt: skip
    params = SystemParams(
        likelihood={
            "y1": LinearGaussianObservation(H=jnp.asarray(lg_x["H"][0]), c=jnp.asarray(lg_x["c"][0]), noise=jnp.asarray(lg_x["R"][0])),  # noqa: E501
            "y2": LinearGaussianObservation(H=jnp.asarray(h2).reshape(2, 2, 1, 1), c=jnp.asarray(c2).reshape(2, 2, 1), noise=jnp.asarray(r2).reshape(2, 2, 1, 1)),  # noqa: E501
        },
        transition={
            "a": ConditionalCategorical(log_table=jnp.log(jnp.full((2, 1), 0.5)), parent_ndims=1),
            "b": ConditionalCategorical(log_table=jnp.log(jnp.full((2, 1), 0.5)), parent_ndims=1),
            "x": LinearGaussianTransition(F=jnp.eye(1), innovations=ConditionalGaussian(loc=jnp.zeros((2, 2, 1)), chol=jnp.broadcast_to(0.1 * jnp.eye(1), (2, 2, 1, 1)), parent_ndims=2)),  # noqa: E501
            "w": LinearGaussianTransition(F=jnp.eye(1), innovations=ConditionalGaussian(loc=jnp.zeros((1, 1)), chol=0.1 * jnp.eye(1)[None], parent_ndims=1)),  # noqa: E501
        },
        initial_state_prior={}, obs_targets={}, state_targets={}, terminal_targets={},
    )  # fmt: skip
    priors = {
        "a": Categorical.from_probs(jnp.asarray(model.beliefs[0])),
        "b": Categorical.from_probs(jnp.asarray(model.beliefs[1])),
        "x": _prior(model),
        "w": MixtureGaussian(
            log_weights=jnp.log(jnp.asarray(ww)),
            means=jnp.asarray(mw)[:, None],
            chols=jnp.asarray(np.sqrt(vw))[:, None, None],
        ),  # noqa: E501
    }
    params = dataclasses.replace(params, initial_state_prior=priors)
    post, detail = _infer_with(
        system, params, {"y1": jnp.asarray([y1]), "y2": jnp.asarray([y2])}, priors
    )
    total, marg = 0.0, [np.zeros(2), np.zeros(2)]
    for zx, (a, b), zw in itertools.product(range(len(model.w)), _configs((2, 2)), range(2)):
        p = model.w[zx] * model.tables[zx, a * 2 + b] * ww[zw]
        v = model.chol[zx, 0, 0] ** 2
        s1 = lg_x["H"][0, 0, 0] ** 2 * v + lg_x["R"][0, 0, 0] ** 2
        p *= st.norm.pdf(y1, lg_x["H"][0, 0, 0] * model.mu[zx, 0] + lg_x["c"][0, 0], np.sqrt(s1))
        j = a * 2 + b
        p *= st.norm.pdf(y2, h2[j] * mw[zw] + c2[j], np.sqrt(h2[j] ** 2 * vw[zw] + r2[j] ** 2))
        total += p
        marg[0][a] += p
        marg[1][b] += p
    np.testing.assert_allclose(post["a"].probs, marg[0] / total, rtol=0, atol=TOL)
    np.testing.assert_allclose(post["b"].probs, marg[1] / total, rtol=0, atol=TOL)
    np.testing.assert_allclose(float(-detail.free_energy), np.log(total), rtol=0, atol=TOL)
    assert _agreement(system, post) < 1e-12


def test_evidence_tying_an_own_parent_to_an_outside_one_is_exact_on_a_tree():
    """Tabular evidence on the own (a, b) and on (b, c), ``c`` outside the cluster: both are
    written into the cluster's joint (``c`` appended for the tick), so on this tree every
    parent, the factor and the tick's evidence are the exact joint's."""
    rng = np.random.default_rng(2)
    model = _model((2, 3, 2), (0, 1), 2, rng=rng)
    model.modalities = [_tab((0, 1), model.sizes, 1.0, rng), _tab((1, 2), model.sizes, 3.0, rng)]
    post, detail = _infer(model, mixture_k=len(model.w) * 12)
    assert _worst(post, detail, _exact(model), model) < TOL


def test_the_bank_record_follows_the_input_and_is_validated():
    """``reduce_mode_mixture`` records banks only when the input records them and the caller
    vouches for the grow layout: soft tables in, nothing recorded out. A record over more parents
    than the belief has, or over configurations the component count cannot share equally, is
    refused at construction."""
    from hybrid_aif.distributions import reduce_mode_mixture
    from hybrid_aif.inference.mode_mixture import grown_mode_mixture

    rng = np.random.default_rng(81)
    soft = ModeMixtureGaussian(
        log_weights=jnp.log(jnp.ones(8) / 8),
        means=jnp.asarray(rng.normal(size=(8, 1))),
        chols=jnp.ones((8, 1, 1)) * 0.5,
        mode_log_probs=jnp.log(jnp.asarray(rng.dirichlet(np.ones(2), size=8))),
        parent_sizes=(2,),
    )
    assert reduce_mode_mixture(soft, 4)[0].banked_parents == 0
    assert reduce_mode_mixture(soft, 4, grow_layout=True)[0].banked_parents == 0
    grown = grown_mode_mixture(soft.mixture, (2,))
    assert reduce_mode_mixture(grown, 4)[0].banked_parents == 0
    assert reduce_mode_mixture(grown, 4, grow_layout=True)[0].banked_parents == 1
    fields = dict(
        log_weights=jnp.zeros(3),
        means=jnp.zeros((3, 1)),
        chols=jnp.ones((3, 1, 1)),
        mode_log_probs=jnp.log(jnp.full((3, 2), 0.5)),
        parent_sizes=(2,),
    )
    with pytest.raises(ValueError, match="banked_parents"):
        ModeMixtureGaussian(**fields, banked_parents=2)
    with pytest.raises(ValueError, match="share equally"):
        ModeMixtureGaussian(**fields, banked_parents=1)


def test_a_sampled_draw_is_joint_across_two_clusters_sharing_a_parent():
    """Two clusters sharing ``g``: the later one draws given the level the earlier one drew, so
    no draw contradicts itself (each cluster's drawn configuration, read on ``g``, is ``g``'s
    drawn level), and over many draws the levels of (g, a, b) follow the exact joint
    posterior."""
    system, params, priors, obs, exact = _two_clusters(((("x", (0,)), ("w", (2,)))), 90)
    exact([True, True])

    def draw(key):
        b, _ = system.infer_states(params, obs, priors=priors, key=key)
        return (
            b["g"].probs,
            b["a"].probs,
            b["b"].probs,
            b["x"].mode_log_probs[0],
            b["w"].mode_log_probs[0],
        )

    g, a, b, tx, tw = jax.vmap(draw)(jax.random.split(jax.random.PRNGKey(1), 6000))
    g, a, b = (np.argmax(np.asarray(v), -1) for v in (g, a, b))
    cx, cw = (np.argmax(np.asarray(t), -1) for t in (tx, tw))
    np.testing.assert_array_equal(cx // 2, g)
    np.testing.assert_array_equal(cx % 2, a)
    np.testing.assert_array_equal(cw // 2, g)
    np.testing.assert_array_equal(cw % 2, b)
    freq = np.zeros((2, 2, 2))
    np.add.at(freq, (g, a, b), 1.0)
    np.testing.assert_allclose(freq / len(g), exact.joint, atol=0.025)


def test_a_plain_prior_beyond_the_slots_enters_reduced_within_each_configuration():
    """Three plain components over a two-level ``a`` with ``mixture_k`` 2 (one slot per
    configuration): the prior enters in the carried form, each configuration's three pairs
    merged by Runnalls within the configuration into one slot holding that configuration's
    mass, mean and covariance of the independent prior (enumerated), recorded in banks; the tick
    is the one a caller gets by supplying that carried form, bit for bit."""
    from hybrid_aif.objectives.hybrid import canonical_cluster

    rng = np.random.default_rng(91)
    model = _model((2,), (0,), 1, correlated=False, rng=rng)
    w = rng.dirichlet(np.ones(3))
    mu, sd = rng.normal(size=(3, 1)), rng.uniform(0.3, 0.7, size=(3, 1, 1))
    plain = MixtureGaussian(
        log_weights=jnp.log(jnp.asarray(w)), means=jnp.asarray(mu), chols=jnp.asarray(sd)
    )
    model.modalities = [_lg((0,), model.sizes, 1, rng)]
    system, params, priors = _system(model, mixture_k=2, prior=plain)
    entered = canonical_cluster(plain, (priors["a"],), 2)
    assert entered.banked_parents == 1 and entered.num_components == 2
    mass, mean, cov = (np.asarray(v) for v in configuration_moments(entered))
    q_a = model.beliefs[0]
    m = (w * mu[:, 0]).sum()
    v = (w * (sd[:, 0, 0] ** 2 + mu[:, 0] ** 2)).sum() - m**2
    np.testing.assert_allclose(mass, q_a, rtol=0, atol=TOL)
    np.testing.assert_allclose(mean[:, 0], [m, m], rtol=0, atol=TOL)
    np.testing.assert_allclose(cov[:, 0, 0], [v, v], rtol=0, atol=TOL)
    obs = _observations(model)
    got, d_got = system.infer_states(params, obs, priors=priors, detail=True)
    want, d_want = system.infer_states(params, obs, priors={**priors, "x": entered}, detail=True)
    for a, b in zip(jax.tree.leaves((got, d_got)), jax.tree.leaves((want, d_want)), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert float(d_got.folded_mass["m0"]) == 0.0


# ------------------------------------------------- a budget the configurations do not divide


def _kept(post, detail, model):
    """The quantities every reduction keeps, against the enumeration: every factor's marginal,
    the total log evidence and ``-free_energy``, ``x``'s mean and covariance, and each own
    configuration's mass (the parents' joint)."""
    exact = _exact(model)
    for name, want in zip(NAMES, exact["marginals"], strict=False):
        np.testing.assert_allclose(post[name].probs, want, rtol=0, atol=TOL)
    total = sum(float(v) for v in detail.log_evidence.values() if v is not None)
    np.testing.assert_allclose(total, exact["log_ev"], rtol=0, atol=TOL)
    np.testing.assert_allclose(float(-detail.free_energy), exact["log_ev"], rtol=0, atol=TOL)
    mean, cov = _moments(post["x"])
    np.testing.assert_allclose(mean, exact["mean"], rtol=0, atol=TOL)
    np.testing.assert_allclose(cov, exact["cov"], rtol=0, atol=TOL)
    mass = np.asarray(configuration_moments(post["x"])[0])
    for o, (want_mass, _, _) in exact["by_conf"].items():
        np.testing.assert_allclose(mass[o], want_mass, rtol=0, atol=TOL)
    for leaf in jax.tree.leaves(post):
        assert not np.any(np.isnan(np.asarray(leaf)))


def test_a_gaussian_prior_with_three_slots_over_two_configurations_is_exact():
    """A Gaussian prior, a two-level own parent and ``mixture_k`` 3: the configurations cannot
    each own an equal block of slots, so no banks are recorded, and with nothing to merge every
    quantity is the enumeration's; an absent modality leaves the parent at its prior."""
    rng = np.random.default_rng(51)
    q_a = np.array([0.35, 0.65])
    model = Model(
        sizes=(2,),
        beliefs=[q_a],
        own=(0,),
        w=np.ones(1),
        tables=q_a[None],
        mu=np.array([[0.4]]),
        chol=np.array([[[0.8]]]),
    )
    model.modalities = [_lg((0,), model.sizes, 1, rng)]
    prior = Gaussian(loc=jnp.asarray([0.4]), chol=jnp.asarray([[0.8]]))
    post, _ = _check(model, mixture_k=3, prior=prior)
    assert post["x"].num_components == 3 and post["x"].banked_parents == 0
    system, params, priors = _system(model, mixture_k=3, prior=prior)
    absent, _ = system.infer_states(
        params, _observations(model), priors=priors, present={"m0": jnp.asarray(False)}
    )
    np.testing.assert_allclose(absent["a"].probs, q_a, rtol=0, atol=TOL)


@pytest.mark.parametrize("k", [13, 37])
def test_two_own_parents_with_a_budget_they_do_not_divide_and_room_to_spare(k):
    """Two own parents (six configurations), a non-switching then a switching modality, and a
    budget that is not a multiple of six but leaves every live candidate a slot: every quantity,
    each configuration's moments included, is the enumeration's."""
    model = _model((2, 3), (0, 1), 2, rng=np.random.default_rng(7))
    model.modalities = [
        _lg((), model.sizes, 1, np.random.default_rng(8)),
        _lg((1,), model.sizes, 1, np.random.default_rng(9)),
    ]
    post, _ = _check(model, mixture_k=k)
    assert post["x"].num_components == k


@pytest.mark.parametrize(
    ("sizes", "own", "k"), [((2,), (0,), 1), ((2, 3), (0, 1), 4), ((2, 3), (0, 1), 7)]
)
def test_a_budget_that_merges_across_configurations_keeps_what_merges_keep(sizes, own, k):
    """Fewer slots than configurations, or a budget off their multiple with more live candidates
    than slots: the merge across configurations keeps the parents' posteriors, the evidence, the
    mean and covariance of ``x`` and each configuration's mass, all the enumeration's."""
    if len(sizes) == 1:
        model = _model(sizes, own, 2, rng=np.random.default_rng(41))
        model.modalities = [_lg((0,), model.sizes, 1, np.random.default_rng(42))]
    else:
        model = _model(sizes, own, 2, rng=np.random.default_rng(7))
        model.modalities = [
            _lg((), model.sizes, 1, np.random.default_rng(8)),
            _lg((1,), model.sizes, 1, np.random.default_rng(9)),
        ]
    post, detail = _infer(model, mixture_k=k)
    assert post["x"].num_components == k and post["x"].banked_parents == 0
    _kept(post, detail, model)


@pytest.mark.parametrize("k", [3, 7])
def test_a_budget_off_the_multiple_under_jit_then_predicted_and_updated_again(k):
    """Two own parents and a budget off their multiple: the tick under ``jit`` is the eager one,
    and a prediction then a second tick from it hold ``k`` components with finite moments and
    each parent's belief normalised."""
    model = _model((2, 3), (0, 1), 2, rng=np.random.default_rng(7))
    model.modalities = [
        _lg((), model.sizes, 1, np.random.default_rng(8)),
        _lg((1,), model.sizes, 1, np.random.default_rng(9)),
    ]
    system, params, priors = _system(model, mixture_k=k)
    obs = _observations(model)
    eager = system.infer_states(params, obs, priors=priors, detail=True)
    traced = jax.jit(lambda o: system.infer_states(params, o, priors=priors, detail=True))(obs)
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(traced), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-12)
    pred = system.update_empirical_prior(params, eager[0], {})
    again, _ = system.infer_states(params, obs, priors=pred, detail=True)
    for belief in (pred, again):
        assert belief["x"].num_components == k
        mean, cov = _moments(belief["x"])
        assert np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))
        for name in "ab":
            np.testing.assert_allclose(float(belief[name].probs.sum()), 1.0, atol=TOL)


# ------------------------------------------ a mixture factor read through a cluster's parents


def _linear_head(reads, sizes, rng):
    """A frozen ``MLPConditional`` over the factor and the categorical parents ``reads`` whose
    head is linear in its inputs with a constant scale (no hidden layer, the scale's weights
    zero), and the same model in :func:`_lg`'s form: ``H`` one gain for every configuration, ``c``
    the bias plus the one-hot weights of the configuration, ``R`` the scale."""
    dims = (1, *(sizes[g] for g in reads))
    net = MLPConditional.from_shapes(
        dims, 1, key=jax.random.PRNGKey(3), depth=0, frozen=True, dtype=jnp.float64
    )
    w = rng.normal(size=sum(dims)) * 0.6
    w[0] += 1.0
    bias = np.array([rng.normal() * 0.5, rng.uniform(-1.0, 0.0)])
    net = eqx.tree_at(lambda n: n.layers[0].weight, net, jnp.asarray(np.stack([w, 0 * w])))
    net = eqx.tree_at(lambda n: n.layers[0].bias, net, jnp.asarray(bias))
    offsets = np.cumsum(dims)[:-1]
    cfgs = _configs(tuple(sizes[g] for g in reads))
    c = np.array(
        [[bias[0] + sum(w[o + k] for o, k in zip(offsets, cfg, strict=True))] for cfg in cfgs]
    )
    scale = net.min_scale + np.log1p(np.exp(bias[1]))
    return net, {
        "reads": tuple(reads),
        "H": np.full((len(cfgs), 1, 1), w[0]),
        "c": c,
        "R": np.full((len(cfgs), 1, 1), scale),
        "y": rng.normal(size=1) * 0.7,
    }


def _rec_module():
    """A frozen recognition module from a four-wide datum to a one-dimensional state."""
    return MLPConditional.from_shapes(
        (4,), 1, key=jax.random.PRNGKey(5), width=6, depth=1, frozen=True, init_scale=0.5
    )


def _leaf_case(seq, seed, kv=2, mixture_k=24, sizes=(2, 2, 3), recognition=False):
    """``x`` holds its own parents (a, b); ``c`` (3 levels) is outside it; ``v`` is a mixture of
    ``kv`` components with no mode parents of its own. ``seq`` lists modalities as (factor,
    reads), linear-Gaussian, or (factor, reads, "neural"), a linear neural head
    (:func:`_linear_head`), in declaration order. With ``recognition`` a modality ``img`` on
    ``v`` is covered by a recognition entry measuring ``v``, which the enumeration takes as a last
    linear-Gaussian modality on ``v`` with the module's mean as datum and its scale as noise.
    Returns the system, params, priors, data and an exact enumeration over (``x``'s component,
    ``v``'s component, every categorical level), ``exact(present)``: each categorical marginal,
    the log evidence, and the mean and variance of ``x`` and of ``v``."""
    rng = np.random.default_rng(seed)
    model = _model(sizes, (0, 1), 2, rng=rng)
    wv, mv, vv = rng.dirichlet(np.full(kv, 3.0)), rng.normal(size=kv), rng.uniform(0.3, 0.6, kv)
    mods, nets = [], {}
    for i, (fac, reads, *kind) in enumerate(seq):
        if kind == ["neural"]:
            nets[i], m = _linear_head(reads, sizes, rng)
        else:
            m = _lg(reads, sizes, 1, rng)
        mods.append((fac, m))
    idx = {"x": 3, "v": 4}
    names = [f"m{i}" for i in range(len(mods))]
    deps = [(idx[f], *m["reads"]) for f, m in mods]
    img = jnp.asarray(rng.normal(size=4))
    if recognition:
        names.append("img")
        deps.append((4,))
    system = System(
        A_deps=tuple(deps),
        B_deps=((), (), (), (0, 1), ()),
        controlled=(False,) * 5,
        policy_len=1,
        mixture_k=mixture_k,
        mixture_schedule="mode_aligned",
        modality_names=tuple(names),
        state_names=("a", "b", "c", "x", "v"),
        recognition=(Recognition("v", ("obs:img",)),) if recognition else (),
    )
    likelihood = {}
    for i, (_, m) in enumerate(mods):
        if i in nets:
            likelihood[f"m{i}"] = nets[i]
            continue
        rs = tuple(sizes[g] for g in m["reads"])
        likelihood[f"m{i}"] = LinearGaussianObservation(
            H=jnp.asarray(m["H"]).reshape(*rs, 1, 1),
            c=jnp.asarray(m["c"]).reshape(*rs, 1),
            noise=jnp.asarray(m["R"]).reshape(*rs, 1, 1),
        )
    enumerated = list(mods)
    if recognition:
        likelihood["img"] = MLPConditional.from_shapes(
            (1,), 4, key=jax.random.PRNGKey(6), width=6, depth=1, frozen=True, dtype=jnp.float64
        )
        loc, scale = (np.asarray(a) for a in _rec_module().diag_moments((img,)))
        rec = {
            "reads": (),
            "H": np.ones((1, 1, 1)),
            "c": np.zeros((1, 1)),
            "R": scale[None, :, None],
        }
        enumerated.append(("v", {**rec, "y": loc}))

    def innovations(shape):
        return ConditionalGaussian(
            loc=jnp.zeros((*shape, 1)),
            chol=jnp.broadcast_to(0.1 * jnp.eye(1), (*shape, 1, 1)),
            parent_ndims=len(shape),
        )

    transition = {
        n: ConditionalCategorical(log_table=jnp.log(jnp.full((k, 1), 1.0 / k)), parent_ndims=1)
        for n, k in zip("abc", sizes, strict=True)
    }
    transition["x"] = LinearGaussianTransition(F=jnp.eye(1), innovations=innovations((2, 2)))
    transition["v"] = LinearGaussianTransition(F=jnp.eye(1), innovations=innovations((1,)))
    priors = {
        n: Categorical.from_probs(jnp.asarray(b)) for n, b in zip("abc", model.beliefs, strict=True)
    }
    priors["x"] = _prior(model)
    priors["v"] = MixtureGaussian(
        log_weights=jnp.log(jnp.asarray(wv)),
        means=jnp.asarray(mv)[:, None],
        chols=jnp.asarray(np.sqrt(vv))[:, None, None],
    )
    params = SystemParams(
        likelihood=likelihood,
        transition=transition,
        initial_state_prior=priors,
        obs_targets={},
        state_targets={},
        terminal_targets={},
        recognition={"v": _rec_module()} if recognition else {},
    )
    obs = {f"m{i}": jnp.asarray(m["y"]) for i, (_, m) in enumerate(mods)}
    if recognition:
        obs["img"] = img

    def exact(present=None):
        present = [True] * len(mods) if present is None else present
        present = [*present, *([True] * (len(enumerated) - len(mods)))]
        total, marg = 0.0, [np.zeros(s) for s in sizes]
        moments = {"x": np.zeros(2), "v": np.zeros(2)}
        for zx, zv, cfg in itertools.product(range(len(model.w)), range(kv), _configs(sizes)):
            p = model.w[zx] * model.tables[zx, cfg[0] * sizes[1] + cfg[1]]
            p *= model.beliefs[2][cfg[2]] * wv[zv]
            if p == 0:
                continue
            branch = {"x": [model.mu[zx, 0], model.chol[zx, 0, 0] ** 2], "v": [mv[zv], vv[zv]]}
            for (fac, m), on in zip(enumerated, present, strict=True):
                if not on:
                    continue
                rs = tuple(sizes[g] for g in m["reads"])
                j = int(np.ravel_multi_index(tuple(cfg[g] for g in m["reads"]), rs)) if rs else 0
                h, c, r, y = m["H"][j, 0, 0], m["c"][j, 0], m["R"][j, 0, 0], m["y"][0]
                mu, v = branch[fac]
                s = h * h * v + r * r
                p *= np.exp(-0.5 * (y - h * mu - c) ** 2 / s) / np.sqrt(2 * np.pi * s)
                gain = v * h / s
                branch[fac] = [mu + gain * (y - h * mu - c), v - gain * h * v]
            total += p
            for g in range(len(sizes)):
                marg[g][cfg[g]] += p
            for f in "xv":
                moments[f] += p * np.array([branch[f][0], branch[f][1] + branch[f][0] ** 2])
        out = {"marginals": [mg / total for mg in marg], "log_ev": np.log(total)}
        for f in "xv":
            mean = moments[f][0] / total
            out[f] = (mean, moments[f][1] / total - mean**2)
        return out

    return system, params, priors, obs, exact


def _leaf_errors(system, post, detail, exact):
    """Each discrepancy against the enumeration, by name: every categorical marginal,
    ``-free_energy``, the mean and variance of ``x`` and of ``v``, and the largest gap between
    ``x``'s marginal for a parent and that parent's belief (``agree``)."""
    errs = {
        n: float(np.max(np.abs(np.asarray(post[n].probs) - want)))
        for n, want in zip("abc", exact["marginals"], strict=True)
    }
    errs["-F"] = abs(float(-detail.free_energy) - exact["log_ev"])
    for f in "xv":
        mean, cov = _moments(post[f])
        errs[f"{f} mean"] = abs(mean[0] - exact[f][0])
        errs[f"{f} var"] = abs(cov[0, 0] - exact[f][1])
    errs["agree"] = _agreement(system, post)
    return errs


def _leaf_check(seq, seed, present=None, **kw):
    system, params, priors, obs, exact = _leaf_case(seq, seed, **kw)
    post, detail = _infer_with(system, params, obs, priors, present=present)
    errs = _leaf_errors(system, post, detail, exact())
    assert type(post["v"]) is MixtureGaussian
    assert post["v"].num_components == system.mixture_k
    return errs


@pytest.mark.parametrize(
    "seq",
    [
        (("v", (0,)), ("x", (1,))),
        (("v", (0,)), ("x", ())),
        (("v", (0, 2)), ("x", (1,))),
        (("v", (0, 1)), ("x", ())),
        (("v", (1, 0)), ("x", (0,))),
    ],
    ids=["v~a then x~b", "v~a then x", "v~(a,c) then x~b", "v~(a,b) then x", "v~(b,a) then x~a"],
)
def test_later_evidence_on_the_cluster_reaches_a_factor_read_through_its_parents(seq):
    """``v``, with no mode parents of its own, is read by a modality switching on parents ``x``
    holds (one own parent, an own and an outside one, or both own parents in either order), and
    a later modality on ``x`` moves them: ``v`` stays held with the modality's parents for the
    rest of the tick and takes ``x``'s joint over them at the end, so ``v``'s mean and variance,
    every parent, ``x``'s moments and ``-free_energy`` are the exact joint's, and ``x``'s
    marginals agree with the parents' beliefs."""
    errs = _leaf_check(seq, 20 + len(seq[0][1]) + 3 * len(seq[1][1]))
    assert max(errs.values()) < TOL, errs


@pytest.mark.parametrize(
    "seq",
    [
        (("v", (0,)), ("v", ())),
        (("v", (0,)), ("x", (1,)), ("v", ())),
        (("x", ()), ("v", (0, 2)), ("x", (1,)), ("v", ())),
    ],
    ids=["v~a then v", "v~a, x~b, then v", "x, v~(a,c), x~b, then v"],
)
def test_later_evidence_on_the_factor_reaches_the_cluster_parents(seq):
    """A plain linear-Gaussian modality on ``v`` after the switching one (with evidence on ``x``
    before and in between, in two cases): ``v`` first takes ``x``'s joint over the switching
    modality's parents, then ``x`` takes ``v``'s, so the parents, both factors' moments and
    ``-free_energy`` are the exact joint's."""
    errs = _leaf_check(seq, 40 + len(seq))
    assert max(errs.values()) < TOL, errs


def test_traced_presence_of_the_switching_and_the_later_modality_on_the_factor():
    """The switching modality on ``v`` and the later plain one on it, each present or absent
    under a run-time flag inside ``jit``, with a modality on ``x`` between: every combination is
    the exact joint of the modalities present, and the absent switching modality under a flag
    gives the statically absent one's numbers."""
    seq = (("v", (0,)), ("x", (1,)), ("v", ()))
    system, params, priors, obs, exact = _leaf_case(seq, 61)
    run = jax.jit(
        lambda f0, f2: _infer_with(system, params, obs, priors, present={"m0": f0, "m2": f2})
    )
    for f0, f2 in itertools.product((True, False), repeat=2):
        post, detail = run(jnp.asarray(f0), jnp.asarray(f2))
        errs = _leaf_errors(system, post, detail, exact([f0, True, f2]))
        assert max(errs.values()) < TOL, (f0, f2, errs)
    static, _ = _infer_with(system, params, obs, priors, present={"m0": False})
    traced, _ = run(jnp.asarray(False), jnp.asarray(True))
    for name in ("a", "b", "c"):
        np.testing.assert_allclose(static[name].probs, traced[name].probs, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_moments(static["v"])[0], _moments(traced["v"])[0], atol=1e-12)


@pytest.mark.parametrize(
    "seq",
    [
        (("v", (0,)), ("v", (0,))),
        (("v", (0,)), ("v", (0,)), ("x", (1,)), ("v", ())),
        (("v", (0,)), ("v", (0, 1))),
        (("v", (1, 0)), ("v", (0, 2)), ("x", ())),
        (("v", (0,)), ("v", (1,))),
        (("v", (0,)), ("x", (1,)), ("v", (1,)), ("v", ())),
        (("v", (0,)), ("v", (2,))),
        (("v", (0,)), ("v", (2,)), ("x", (1,)), ("v", ())),
        (("v", (0,)), ("v", (0, 1)), ("v", (2,)), ("x", ()), ("v", ())),
        (("v", (0,)), ("x", (1,)), ("v", (1, 0)), ("v", (2, 1)), ("v", ())),
        (("v", (0,)), ("v", (1,), "neural"), ("x", ()), ("v", ())),
        (("v", (0,), "neural"), ("v", (0, 2), "neural"), ("x", (1,))),
    ],
    ids=[
        "v~a, v~a",
        "v~a, v~a, x~b, v",
        "v~a, v~(a,b)",
        "v~(b,a), v~(a,c), x",
        "v~a, v~b",
        "v~a, x~b, v~b, v",
        "v~a, v~c",
        "v~a, v~c, x~b, v",
        "v~a, v~(a,b), v~c, x, v",
        "v~a, x~b, v~(b,a), v~(c,b), v",
        "v~a, neural v~b, x, v",
        "neural v~a, neural v~(a,c), x~b",
    ],
)
def test_further_switching_modalities_on_the_factor_keep_its_joint(seq):
    """Two or three switching modalities on ``v`` in one tick, a later one reading the same
    parents as an earlier one, overlapping ones, others ``x`` holds, or ``c``, which no cluster
    holds until a modality appends it, with plain evidence on either factor after in some cases
    and linear neural heads in two: each later modality appends the parents the leaf's table
    lacks through ``x``'s conditional and updates the joint, so every parent, both factors'
    moments and ``-free_energy`` are the exact joint's, and ``x``'s marginals agree with the
    parents' beliefs."""
    errs = _leaf_check(seq, 100 + 7 * len(seq) + sum(len(m[1]) for m in seq))
    assert max(errs.values()) < TOL, errs


def test_a_further_switching_modality_over_the_budget_keeps_what_merges_keep():
    """``v`` of three components read through ``a``, then through ``b`` (twelve pairs) with a
    budget of eight: the pairs merge with weight-averaged tables, which keeps ``v``'s mean and
    covariance and its joint over the parents. With nothing later, the parents, ``-free_energy``
    and both factors' moments are the exact joint's; with a later modality on ``x``, the
    parents, ``x``'s moments and ``-free_energy`` still are."""
    errs = _leaf_check((("v", (0,)), ("v", (1,))), 12, kv=3, mixture_k=8)
    assert max(errs.values()) < TOL, errs
    errs = _leaf_check((("v", (0,)), ("v", (1,)), ("x", ())), 12, kv=3, mixture_k=8)
    kept = ("a", "b", "c", "-F", "x mean", "x var", "agree")
    assert max(errs[k] for k in kept) < TOL, errs


def test_traced_presence_of_further_switching_modalities_on_the_factor():
    """The first and second switching modalities on ``v`` and a later plain one on it, each
    present or absent under a run-time flag inside ``jit``, with a modality on ``x`` after the
    second: every combination is the exact joint of the modalities present, and the absent
    second modality under a flag gives the statically absent one's numbers."""
    seq = (("v", (0,)), ("v", (1, 2)), ("x", ()), ("v", ()))
    system, params, priors, obs, exact = _leaf_case(seq, 62)
    run = jax.jit(
        lambda f0, f1, f3: _infer_with(
            system, params, obs, priors, present={"m0": f0, "m1": f1, "m3": f3}
        )
    )
    for f0, f1, f3 in itertools.product((True, False), repeat=3):
        post, detail = run(jnp.asarray(f0), jnp.asarray(f1), jnp.asarray(f3))
        errs = _leaf_errors(system, post, detail, exact([f0, f1, True, f3]))
        assert max(errs.values()) < TOL, (f0, f1, f3, errs)
    static, static_detail = _infer_with(system, params, obs, priors, present={"m1": False})
    traced, traced_detail = run(jnp.asarray(True), jnp.asarray(False), jnp.asarray(True))
    for name in ("a", "b", "c"):
        np.testing.assert_allclose(static[name].probs, traced[name].probs, rtol=0, atol=1e-12)
    for f in ("x", "v"):
        for a, b in zip(_moments(static[f]), _moments(traced[f]), strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        float(static_detail.free_energy), float(traced_detail.free_energy), rtol=0, atol=1e-12
    )


def test_a_tick_with_further_switching_modalities_is_differentiable_and_maps_over_a_batch():
    """Three switching modalities on ``v``, one appending ``c``, then plain evidence on ``x``
    and ``v``: ``-free_energy`` and ``v``'s mean have finite gradients with respect to the data
    that match a central difference, the tick under ``jit`` is the eager one, and the tick
    mapped over two data sets is each set's own tick."""
    seq = (("v", (0,)), ("v", (0, 1)), ("v", (2,)), ("x", ()), ("v", ()))
    system, params, priors, obs, _ = _leaf_case(seq, 92)

    def tick(shift):
        moved = {k: v + shift for k, v in obs.items()}
        post, detail = system.infer_states(params, moved, priors=priors, detail=True)
        w = jax.nn.softmax(post["v"].log_weights)
        return jnp.stack([detail.free_energy, w @ post["v"].means[:, 0]])

    grad = np.asarray(jax.jacrev(tick)(jnp.asarray(0.0)))
    h = 1e-5
    central = np.asarray((tick(jnp.asarray(h)) - tick(jnp.asarray(-h))) / (2 * h))
    assert np.isfinite(grad).all()
    np.testing.assert_allclose(grad, central, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(
        np.asarray(jax.jit(tick)(jnp.asarray(0.0))),
        np.asarray(tick(jnp.asarray(0.0))),
        rtol=0,
        atol=1e-12,
    )
    batch = {k: jnp.stack([v, v + 0.4]) for k, v in obs.items()}
    mapped = jax.vmap(lambda o: system.infer_states(params, o, priors=priors)[0])(batch)
    for i in range(2):
        one, _ = system.infer_states(params, {k: v[i] for k, v in batch.items()}, priors=priors)
        for a, b in zip(jax.tree.leaves(mapped), jax.tree.leaves(one), strict=True):
            np.testing.assert_allclose(np.asarray(a)[i], np.asarray(b), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "seq",
    [(("v", (0,)), ("v", (), "neural")), (("v", (0,)), ("x", (1,)), ("v", (), "neural"))],
    ids=["v~a, neural v", "v~a, x~b, neural v"],
)
def test_a_non_switching_neural_modality_on_the_factor_updates_the_joint(seq):
    """A neural modality on ``v`` reading no categorical parent, its head linear (so its
    linearisation is the model), after the switching one: the leaf's update, so the parents,
    both factors' moments and ``-free_energy`` are the exact joint's."""
    errs = _leaf_check(seq, 70 + len(seq))
    assert max(errs.values()) < TOL, errs


def test_a_recognition_measurement_on_the_factor_updates_the_joint():
    """A recognition entry measuring ``v`` (covering a modality on ``v``) after switching
    modalities on it and a modality on ``x``: the measurement is a linear-Gaussian update of the
    leaf at the module's mean and scale, so the parents and both factors' moments are the exact
    joint's with that update last, and the entry's log evidence is the joint's log evidence with
    it less the joint's without it. The free energy carries the covered modality's expected
    log-density and is not compared."""
    seq = (("v", (0,)), ("x", (1,)), ("v", (1,)))
    system, params, priors, obs, exact = _leaf_case(seq, 75, recognition=True)
    post, detail = _infer_with(system, params, obs, priors)
    errs = _leaf_errors(system, post, detail, exact())
    del errs["-F"]
    assert max(errs.values()) < TOL, errs
    _, _, _, _, without = _leaf_case(seq, 75)
    np.testing.assert_allclose(
        float(detail.recognition_log_evidence["recognition:v"]),
        exact()["log_ev"] - without()["log_ev"],
        rtol=0,
        atol=TOL,
    )


def test_a_factor_read_through_both_parents_over_the_budget_keeps_what_merges_keep():
    """``v`` of three components read through both own parents of ``x`` (twelve pairs) with a
    budget of eight: the pairs merge as a plain mixture's reduction merges them, each merged
    component holding its members' weight-averaged table. With nothing later, the parents,
    ``-free_energy`` and ``v``'s mean and covariance (the merge keeps them) are the exact joint's;
    with a later modality on ``x``, the parents, ``x``'s moments and ``-free_energy`` still are,
    since the merge keeps ``v``'s joint over the parents."""
    errs = _leaf_check((("v", (0, 1)),), 11, kv=3, mixture_k=8)
    assert max(errs.values()) < TOL, errs
    errs = _leaf_check((("v", (0, 1)), ("x", ())), 11, kv=3, mixture_k=8)
    kept = ("a", "b", "c", "-F", "x mean", "x var", "agree")
    assert max(errs[k] for k in kept) < TOL, errs


def test_a_tick_with_a_leaf_is_differentiable_and_maps_over_a_batch():
    """``-free_energy`` and ``v``'s mean, after a switching modality on ``v``, one on ``x`` and a
    plain one on ``v``, have finite gradients with respect to the data that match a central
    difference; and the tick mapped over two data sets is each set's own tick."""
    seq = (("v", (0,)), ("x", (1,)), ("v", ()))
    system, params, priors, obs, _ = _leaf_case(seq, 91)

    def tick(shift):
        moved = {k: v + shift for k, v in obs.items()}
        post, detail = system.infer_states(params, moved, priors=priors, detail=True)
        w = jax.nn.softmax(post["v"].log_weights)
        return jnp.stack([detail.free_energy, w @ post["v"].means[:, 0]])

    grad = np.asarray(jax.jacrev(tick)(jnp.asarray(0.0)))
    h = 1e-5
    central = np.asarray((tick(jnp.asarray(h)) - tick(jnp.asarray(-h))) / (2 * h))
    assert np.isfinite(grad).all()
    np.testing.assert_allclose(grad, central, rtol=1e-5, atol=1e-7)
    batch = {k: jnp.stack([v, v + 0.4]) for k, v in obs.items()}
    mapped = jax.vmap(lambda o: system.infer_states(params, o, priors=priors)[0])(batch)
    for i in range(2):
        one, _ = system.infer_states(params, {k: v[i] for k, v in batch.items()}, priors=priors)
        for a, b in zip(jax.tree.leaves(mapped), jax.tree.leaves(one), strict=True):
            np.testing.assert_allclose(np.asarray(a)[i], np.asarray(b), rtol=0, atol=1e-12)
