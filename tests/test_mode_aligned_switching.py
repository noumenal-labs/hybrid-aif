"""A mode-aligned mixture factor whose banks are its own mode parents, under Gaussian evidence.

Under ``mixture_schedule="mode_aligned"`` a mixture-carried factor ``x`` keeps one contiguous bank
of components per configuration of its own categorical mode parents ``O``; bank ``c`` is
``p(x | modes = c)``. The mode prior of an update is the banks' joint ``W`` brought up to date
by the parents' beliefs, ``W'(c) ∝ W(c) prod_g q_g(c_g) / W_g(c_g)``, its normaliser entering the
evidence. A switching modality with categorical parents ``P`` observes ``x``: a (component,
modality mode) pair is live when the component's bank and the mode agree on the parents ``O``
and ``P`` share, and every parent of ``O ∪ P`` takes its marginal of the joint mode posterior
(``docs/design/mixture-filtering.md`` D3 and the note on a switching modality on a mode-aligned
mixture). Pinned against a NumPy enumeration of the exact joint
``p(u, x, y) = W'(u restricted to O) · prod_{g outside O} q_g(u_g) · p(x | u restricted to O) ·
p(y | x, u restricted to P)``, for full overlap, partial overlap, a modality with a parent
outside ``O`` (and with no parent in ``O``), three-level parents, parents declared in different
orders, a two-dimensional state, budgets above and below the prior's component count, successive
modalities in one tick, tabular evidence on the parents, correlated banks, dead slots, dead
banks and levels with no components (values and gradients), bank masses apart from the beliefs,
the learning statistics' counts, a covered modality's expectation, ``jit``, presence flags,
float32, and the ``"runnalls"`` schedule (whose mixture carries no banks, so ``x`` is
independent of the modes a priori).

The carried bank masses default to the product of the mode beliefs; :class:`Case` takes them
separately. Every reference is an exact float64 computation and the library's is exact on these
models, so the comparisons hold at 1e-9 under 64-bit mode unless a test says otherwise.
"""

import copy
import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrid_aif.distributions import (
    Categorical,
    ConditionalCategorical,
    ConditionalGaussian,
    MixtureGaussian,
    ModeMixtureGaussian,
)
from hybrid_aif.factors import LinearGaussianObservation, LinearGaussianTransition
from hybrid_aif.inference.mixture_filter import condition_mixture
from hybrid_aif.system import System, SystemParams
from hybrid_aif.system.faces.infer import expected_nll

TOL = 1e-9
Y = 1.0
Y2 = 0.6
R2 = 0.5  # the second, non-switching modality's noise standard deviation
NAMES = "abc"


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


def _npdf(y, m, v):
    return np.exp(-0.5 * (y - m) ** 2 / v) / np.sqrt(2 * np.pi * v)


def _mvn_pdf(y, m, s):
    e = y - m
    return np.exp(-0.5 * e @ np.linalg.solve(s, e)) / np.sqrt(np.linalg.det(2 * np.pi * s))


# --------------------------------------------------------------------------- the models


class Case:
    """A model over mode factors ``sizes`` with beliefs ``beliefs``: ``x`` (dimension ``d``)
    switches on ``own`` (in bank order), ``y`` reads ``reads`` (in ``A_deps`` order).

    The carried weights are ``bank_mass[c] * within[c, local]``, ``bank_mass`` defaulting to the
    own parents' joint belief. ``mu`` is ``(K, d)``, ``chol`` ``(K, d, d)``; ``gain``, ``offset``
    and ``noise`` are ``y``'s ``(M_P, d_obs, d)``, ``(M_P, d_obs)`` and ``(M_P, d_obs, d_obs)``
    (a Cholesky factor). A one-dimensional state and datum may be given as scalars per entry.
    """

    def __init__(
        self, sizes, beliefs, own, reads, within, mu, sd, gain, offset, noise,
        bank_mass=None, y=Y,
    ):  # fmt: skip
        self.sizes, self.beliefs = tuple(sizes), [np.asarray(b, float) for b in beliefs]
        self.own, self.reads = tuple(own), tuple(reads)
        within = np.asarray(within, float)
        n_banks = int(np.prod([sizes[g] for g in own]))
        within = np.broadcast_to(within, (n_banks, within.shape[-1]))
        if bank_mass is None:
            bank_mass = _joint([self.beliefs[g] for g in own])
        self.w = (np.asarray(bank_mass, float)[:, None] * within).reshape(-1)
        mu, sd = np.asarray(mu, float), np.asarray(sd, float)
        self.mu = mu[:, None] if mu.ndim == 1 else mu
        self.chol = sd[:, None, None] if sd.ndim == 1 else sd
        gain, offset, noise = (np.asarray(a, float) for a in (gain, offset, noise))
        self.gain = gain[:, None, None] if gain.ndim == 1 else gain
        self.offset = offset[:, None] if offset.ndim == 1 else offset
        self.noise = noise[:, None, None] if noise.ndim == 1 else noise
        self.y = np.atleast_1d(np.asarray(y, float))

    @property
    def n_banks(self):
        return int(np.prod([self.sizes[g] for g in self.own]))


def _joint(beliefs):
    joint = np.ones(1)
    for b in beliefs:
        joint = np.outer(joint, b).reshape(-1)
    return joint


QA, QB, QC = [0.5, 0.5], [0.6, 0.4], [0.3, 0.7]
Q3 = [0.2, 0.5, 0.3]


def _full(beliefs=(0.6, 0.4), reads=(0,), **kw):
    """``x`` switches on ``a`` (two components per bank); ``y`` reads ``reads`` (``()``: a
    non-switching modality)."""
    n = 2 ** len(reads)
    return Case(
        sizes=(2,),
        beliefs=[beliefs],
        own=(0,),
        reads=reads,
        within=[[0.6, 0.4], [0.7, 0.3]],
        mu=[-1.0, -0.5, 1.0, 1.5],
        sd=[0.4, 0.3, 0.5, 0.35],
        gain=[1.0, 0.7][:n],
        offset=[0.0, 0.4][:n],
        noise=[0.2, 0.6][:n],
        **kw,
    )


FULL = _full()


def _partial(read, **kw):
    """``x`` switches on ``a`` and ``b`` (two components per bank); ``y`` reads one of them
    (``None``: a non-switching modality)."""
    n = 1 if read is None else 2
    return Case(
        sizes=(2, 2),
        beliefs=[QA, QB],
        own=(0, 1),
        reads=() if read is None else (read,),
        within=[0.7, 0.3],
        mu=[-1.5, -1.1, -0.5, -0.2, 0.5, 0.9, 1.5, 1.2],
        sd=[0.3, 0.4, 0.3, 0.25, 0.3, 0.2, 0.3, 0.35],
        gain=[1.0, 0.7][:n],
        offset=[0.0, 0.4][:n],
        noise=[0.2, 0.6][:n],
        **kw,
    )


def _extra(reads, **kw):
    """``x`` switches on ``a``; ``y`` reads ``reads`` among ``a`` and ``b``, a parent ``x`` does
    not switch on (``b`` alone: no parent shared)."""
    n = 2 ** len(reads)
    return Case(
        sizes=(2, 2),
        beliefs=[QB, QC],
        own=(0,),
        reads=reads,
        within=[0.5, 0.3, 0.2],
        mu=[-1.2, -0.6, -0.9, 0.8, 1.4, 1.1],
        sd=[0.3, 0.4, 0.5, 0.35, 0.3, 0.45],
        gain=[1.0, 0.8, 0.6, 1.2][:n],
        offset=[0.0, 0.3, -0.2, 0.1][:n],
        noise=[0.2, 0.5, 0.35, 0.8][:n],
        **kw,
    )


def _three_levels():
    """A three-level ``a`` and a two-level ``b``, both switching ``x``; ``y`` reads ``a``."""
    rng = np.random.default_rng(1)
    return Case(
        sizes=(3, 2),
        beliefs=[Q3, QB],
        own=(0, 1),
        reads=(0,),
        within=[0.55, 0.45],
        mu=rng.normal(size=12) * 1.2,
        sd=0.25 + 0.3 * rng.uniform(size=12),
        gain=[1.0, 0.6, 1.4],
        offset=[0.0, 0.5, -0.4],
        noise=[0.2, 0.5, 0.35],
    )


def _orders(own, reads):
    """``x`` switches on ``own`` and ``y`` reads ``reads``, two orders over a three-level ``a``
    and a two-level ``b``, so a bank's digits and a modality mode's are laid out differently."""
    rng = np.random.default_rng(2)
    m_p = int(np.prod([(3, 2)[g] for g in reads]))
    return Case(
        sizes=(3, 2),
        beliefs=[Q3, QB],
        own=own,
        reads=reads,
        within=[1.0],
        mu=rng.normal(size=6) * 1.2,
        sd=0.25 + 0.3 * rng.uniform(size=6),
        gain=0.5 + rng.uniform(size=m_p),
        offset=rng.normal(size=m_p) * 0.4,
        noise=0.2 + 0.4 * rng.uniform(size=m_p),
    )


def _two_dimensional(reads):
    """A two-dimensional ``x`` switching on ``a``; ``y`` is two-dimensional, reading ``reads``."""
    rng = np.random.default_rng(3)
    m_p = 2 ** len(reads)
    a = rng.normal(size=(4, 2, 2)) * 0.4
    covs = a @ np.swapaxes(a, -1, -2) + 0.1 * np.eye(2)
    return Case(
        sizes=(2, 2),
        beliefs=[QB, QC],
        own=(0,),
        reads=reads,
        within=[0.6, 0.4],
        mu=rng.normal(size=(4, 2)),
        sd=np.linalg.cholesky(covs),
        gain=rng.normal(size=(m_p, 2, 2)) + np.eye(2),
        offset=rng.normal(size=(m_p, 2)) * 0.5,
        noise=np.stack([np.diag(rng.uniform(0.2, 0.7, size=2)) for _ in range(m_p)]),
        y=[0.4, -0.3],
    )


def _system(
    case, schedule="mode_aligned", mixture_k=None, second=False, dtype=jnp.float64, z_first=False
):
    n = len(case.sizes)
    x = n
    names = tuple(NAMES[i] for i in range(n))
    d, d_obs = case.mu.shape[-1], case.gain.shape[-2]
    a_deps = ((x, *case.reads),) + (((x,),) if second else ())
    modality_names = ("y", "z")[: len(a_deps)]
    if z_first:  # the non-switching z declared, and read, before y
        a_deps, modality_names = a_deps[::-1], modality_names[::-1]
    system = System(
        A_deps=a_deps,
        B_deps=(*((),) * n, case.own),
        controlled=(False,) * (n + 1),
        policy_len=1,
        mixture_k=len(case.w) if mixture_k is None else mixture_k,
        mixture_schedule=schedule,
        modality_names=modality_names,
        state_names=(*names, "x"),
    )
    obs_sizes = tuple(case.sizes[g] for g in case.reads)
    own_sizes = tuple(case.sizes[g] for g in case.own)

    def arr(a):
        return jnp.asarray(a, dtype)

    likelihood = {
        "y": LinearGaussianObservation(
            H=arr(case.gain).reshape(*obs_sizes, d_obs, d),
            c=arr(case.offset).reshape(*obs_sizes, d_obs),
            noise=arr(case.noise).reshape(*obs_sizes, d_obs, d_obs),
        )
    }
    if second:
        likelihood["z"] = LinearGaussianObservation(
            H=arr(np.ones((1, d))), c=arr(np.zeros(1)), noise=arr(np.full((1, 1), R2))
        )
    transition = {
        name: ConditionalCategorical(
            log_table=jnp.log(arr(np.full((size, 1), 1.0 / size))), parent_ndims=1
        )
        for name, size in zip(names, case.sizes, strict=True)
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
        name: Categorical.from_probs(arr(b)) for name, b in zip(names, case.beliefs, strict=True)
    }
    priors["x"] = MixtureGaussian(
        log_weights=jnp.log(arr(case.w)), means=arr(case.mu), chols=arr(case.chol)
    )
    if schedule == "mode_aligned":  # the carried mixture's banks are over the own parents
        priors["x"] = ModeMixtureGaussian.from_banks(priors["x"], own_sizes)
    params = SystemParams(
        likelihood=likelihood,
        transition=transition,
        initial_state_prior=priors,
        obs_targets={},
        state_targets={},
        terminal_targets={},
    )
    return system, params, priors


# ----------------------------------------------------------------------- the exact joint


def _bank_mode_prior(case):
    """The mode prior over the own parents' configurations, unnormalised: the carried banks'
    joint ``W`` brought up to date by the beliefs, ``W(c) prod_g q_g(c_g) / W_g(c_g)``, a level
    whose banks hold no components at zero. Its total multiplies the evidence: a level with
    belief but no components lowers the evidence by the belief mass it holds."""
    own_sizes = tuple(case.sizes[g] for g in case.own)
    w = case.w.reshape(case.n_banks, -1).sum(-1).reshape(own_sizes)
    w = w / w.sum()
    out = w.copy()
    for i, g in enumerate(case.own):
        marginal = w.sum(axis=tuple(a for a in range(len(own_sizes)) if a != i))
        ratio = np.divide(
            case.beliefs[g], marginal, out=np.zeros_like(marginal), where=marginal > 0
        )
        shape = [1] * len(own_sizes)
        shape[i] = -1
        out = out * ratio.reshape(shape)
    return out.reshape(-1)


def _exact(case, banked=True, second=False):
    """The exact joint by enumeration over (mode configuration u, component k).

    ``banked``: bank ``c`` of the carried mixture is ``p(x | own modes = c)`` (mode-aligned),
    the within-bank weights normalised, the own parents' prior :func:`_bank_mode_prior` and the
    other parents' at their beliefs; otherwise the whole mixture is ``p(x)``, independent of the
    modes (``"runnalls"``), and the mode prior is the beliefs. Returns a dict: each parent's
    posterior (``marginals``); the log evidence (of ``y``, or of ``y`` and ``z`` with ``second``);
    ``log p(y | j)`` per modality mode with the unread own parents at the prior given the read
    ones (``mode_log_ev``); the joint posterior of the modality's parents, row-major in its
    order (``reads_posterior``); the posterior mean and covariance of ``x``; and per bank its
    joint density with the data (``bank_joint``), its posterior mass, mean and covariance.
    """
    n_banks = case.n_banks
    spb = len(case.w) // n_banks
    obs_sizes = tuple(case.sizes[g] for g in case.reads)
    own_sizes = tuple(case.sizes[g] for g in case.own)
    d = case.mu.shape[-1]
    own_prior = _bank_mode_prior(case) if banked else None
    joint = np.zeros(case.sizes)
    num, den = np.zeros(int(np.prod(obs_sizes))), np.zeros(int(np.prod(obs_sizes)))
    comps = []  # (weight, mean, covariance, bank)
    for u in itertools.product(*(range(s) for s in case.sizes)):
        bank = int(np.ravel_multi_index(tuple(u[g] for g in case.own), own_sizes))
        outside = np.prod(
            [case.beliefs[g][u[g]] for g in range(len(case.sizes)) if g not in case.own]
        )
        if banked:
            prior = own_prior[bank] * outside
        else:
            prior = np.prod([case.beliefs[g][u[g]] for g in range(len(case.sizes))])
        j = (
            int(np.ravel_multi_index(tuple(u[g] for g in case.reads), obs_sizes))
            if obs_sizes
            else 0
        )
        ks = range(bank * spb, (bank + 1) * spb) if banked else range(len(case.w))
        mass = sum(case.w[k] for k in ks)
        den[j] += prior
        for k in ks:
            if case.w[k] == 0.0:
                continue
            h, c, r = case.gain[j], case.offset[j], case.noise[j]
            p = case.chol[k] @ case.chol[k].T
            s = h @ p @ h.T + r @ r.T
            lik = _mvn_pdf(case.y, h @ case.mu[k] + c, s)
            weight = prior * case.w[k] / mass * lik
            num[j] += weight
            gain = p @ h.T @ np.linalg.inv(s)
            m = case.mu[k] + gain @ (case.y - h @ case.mu[k] - c)
            v = p - gain @ h @ p
            if second:
                h2 = np.ones((1, d))
                s2 = h2 @ v @ h2.T + R2**2
                weight *= _mvn_pdf(np.array([Y2]), h2 @ m, s2)
                g2 = v @ h2.T @ np.linalg.inv(s2)
                m, v = m + g2 @ (np.array([Y2]) - h2 @ m), v - g2 @ h2 @ v
            joint[u] += weight
            comps.append((weight, m, v, bank))
    # p(y | j) is undefined where the configuration has prior zero: NaN, not compared
    by_mode = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    with np.errstate(divide="ignore"):
        log_by_mode = np.log(by_mode)
    ev = joint.sum()
    marginals = [
        joint.sum(axis=tuple(i for i in range(joint.ndim) if i != g)) / ev
        for g in range(joint.ndim)
    ]
    w = np.array([cw for cw, *_ in comps])
    means = np.array([cm for _, cm, _, _ in comps])
    covs = np.array([cv for *_, cv, _ in comps])
    bank_of = np.array([b for *_, b in comps])

    def moments(sel):
        ws = w[sel] / w[sel].sum()
        mean = ws @ means[sel]
        dev = means[sel] - mean
        return mean, np.einsum("k,kij->ij", ws, covs[sel]) + np.einsum("k,ki,kj->ij", ws, dev, dev)

    mean, cov = moments(np.ones(len(w), bool))
    bank_joint = np.array([w[bank_of == b].sum() for b in range(n_banks)])
    live = [b for b in range(n_banks) if bank_joint[b] > 0]
    unread_axes = tuple(g for g in range(len(case.sizes)) if g not in case.reads)
    by_reads = joint.sum(axis=unread_axes) / ev
    by_reads = by_reads.transpose([sorted(case.reads).index(g) for g in case.reads])
    return {
        "reads_posterior": by_reads.reshape(-1),
        "marginals": marginals,
        "log_ev": np.log(ev),
        "mode_log_ev": log_by_mode,
        "mean": mean,
        "cov": cov,
        "bank_joint": bank_joint,
        "bank_mass": bank_joint / ev,
        "bank_moments": {b: moments(bank_of == b) for b in live},
    }


def _moments(x, sel=None):
    w = np.asarray(jax.nn.softmax(x.log_weights))
    means, chols = np.asarray(x.means), np.asarray(x.chols)
    if sel is not None:
        w, means, chols = w[sel], means[sel], chols[sel]
    w = w / w.sum()
    mean = w @ means
    dev = means - mean
    covs = chols @ np.swapaxes(chols, -1, -2)
    return mean, np.einsum("k,kij->ij", w, covs) + np.einsum("k,ki,kj->ij", w, dev, dev)


def _check_x(post, exact, n_banks):
    """The posterior's moments, and each bank's mass, mean and covariance read from its own
    slots."""
    x = post["x"]
    mean, cov = _moments(x)
    np.testing.assert_allclose(mean, exact["mean"], rtol=0, atol=TOL)
    np.testing.assert_allclose(cov, exact["cov"], rtol=0, atol=TOL)
    w = np.asarray(jax.nn.softmax(x.log_weights)).reshape(n_banks, -1)
    np.testing.assert_allclose(w.sum(-1), exact["bank_mass"], rtol=0, atol=TOL)
    slots = np.arange(x.num_components).reshape(n_banks, -1)
    for b, (bank_mean, bank_cov) in exact["bank_moments"].items():
        got_mean, got_cov = _moments(x, slots[b])
        np.testing.assert_allclose(got_mean, bank_mean, rtol=0, atol=TOL)
        np.testing.assert_allclose(got_cov, bank_cov, rtol=0, atol=TOL)


def _check_modes(post, detail, exact, atol=TOL):
    for name, want in zip(NAMES, exact["marginals"], strict=False):
        np.testing.assert_allclose(np.asarray(post[name].probs), want, rtol=0, atol=atol)
    np.testing.assert_allclose(float(detail.log_evidence["y"]), exact["log_ev"], rtol=0, atol=atol)
    got = np.asarray(detail.mode_log_evidence["y"])
    if got.shape != exact["mode_log_ev"].shape:
        return  # a non-switching modality's detail holds per-component log-likelihoods
    defined = ~np.isnan(exact["mode_log_ev"])
    np.testing.assert_allclose(
        got[defined],
        exact["mode_log_ev"][defined],
        rtol=0,
        atol=atol,
    )


def _check(case, post, detail, exact):
    _check_modes(post, detail, exact)
    _check_x(post, exact, case.n_banks)


def _infer(case, **kw):
    system, params, priors = _system(case, **kw)
    y = jnp.asarray(case.y, kw.get("dtype", jnp.float64))
    return system.infer_states(params, {"y": y}, priors=priors, detail=True)


# --------------------------------------------------------------------------------- tests


def test_a_modality_reading_the_factors_own_mode_parent_gives_the_exact_joint():
    post, detail = _infer(FULL)
    _check(FULL, post, detail, _exact(FULL))
    # with the budget equal to the prior's count, every component keeps its slot: slot k holds
    # component k's Kalman posterior under its bank's mode
    assert post["x"].num_components == 4
    for k in range(4):
        j = k // 2
        h, c, r = FULL.gain[j, 0, 0], FULL.offset[j, 0], FULL.noise[j, 0, 0]
        p = FULL.chol[k, 0, 0] ** 2
        mean = FULL.mu[k, 0] + p * h / (h**2 * p + r**2) * (Y - h * FULL.mu[k, 0] - c)
        np.testing.assert_allclose(float(post["x"].means[k, 0]), mean, rtol=0, atol=TOL)


def test_the_mode_evidence_is_each_banks_within_bank_evidence_under_its_mode():
    post, detail = _infer(FULL)
    for j in range(2):
        ks = range(2 * j, 2 * j + 2)
        mass = FULL.w[list(ks)].sum()
        want = sum(
            FULL.w[k]
            / mass
            * _npdf(
                Y,
                FULL.gain[j, 0, 0] * FULL.mu[k, 0] + FULL.offset[j, 0],
                FULL.gain[j, 0, 0] ** 2 * FULL.chol[k, 0, 0] ** 2 + FULL.noise[j, 0, 0] ** 2,
            )
            for k in ks
        )
        np.testing.assert_allclose(
            float(detail.mode_log_evidence["y"][j]), np.log(want), rtol=0, atol=TOL
        )


@pytest.mark.parametrize("read", [0, 1])
def test_a_modality_reading_one_of_two_own_parents_updates_both(read):
    case = _partial(read)
    post, detail = _infer(case)
    _check(case, post, detail, _exact(case))


def test_a_three_level_parent_is_read_through_its_banks():
    case = _three_levels()
    post, detail = _infer(case)
    _check(case, post, detail, _exact(case))


@pytest.mark.parametrize(
    ("own", "reads"), [((1, 0), (0, 1)), ((1, 0), (1, 0)), ((0, 1), (1, 0)), ((1, 0), (0,))]
)
def test_parents_declared_in_different_orders_are_matched_by_name(own, reads):
    """The banks are laid out row-major in ``B_deps`` order and the modality's modes in
    ``A_deps`` order; a pair is matched parent by parent, whatever the two orders."""
    case = _orders(own, reads)
    post, detail = _infer(case)
    _check(case, post, detail, _exact(case))


@pytest.mark.parametrize("reads", [(0, 1), (1, 0), (1,)])
def test_a_modality_with_a_parent_outside_the_factors_own_is_reduced_within_each_bank(reads):
    """Each bank holds three components and the modality two modes per bank, so the six live
    pairs of a bank are reduced to its three slots by Runnalls within the bank, which keeps each
    bank's mass, mean and covariance, so the whole mixture's moments are exact."""
    case = _extra(reads)
    post, detail = _infer(case)
    assert post["x"].num_components == 6
    _check(case, post, detail, _exact(case))


@pytest.mark.parametrize("reads", [(0, 1), (1, 0)])
def test_with_a_budget_for_every_live_pair_nothing_is_reduced(reads):
    """With ``mixture_k`` twice the prior's six components, each bank's six live pairs fit its six
    slots: the posterior is the exact pair mixture, bank by bank."""
    case = _extra(reads)
    post, detail = _infer(case, mixture_k=12)
    assert post["x"].num_components == 12
    _check(case, post, detail, _exact(case))


def test_a_budget_above_the_priors_count_pads_each_bank():
    """``mixture_k`` 8 over a four-component prior in two banks: each bank keeps its two
    components and gains two dead slots, so slots 0-3 are bank 0's and 4-7 bank 1's."""
    post, detail = _infer(FULL, mixture_k=8)
    _check(FULL, post, detail, _exact(FULL))
    dead = np.isneginf(np.asarray(post["x"].log_weights))
    np.testing.assert_array_equal(dead, [False, False, True, True] * 2)


@pytest.mark.parametrize("reads", [(0,), (1, 0)])
def test_a_two_dimensional_state_and_datum(reads):
    case = _two_dimensional(reads)
    post, detail = _infer(case, mixture_k=8 if len(reads) == 2 else None)
    _check(case, post, detail, _exact(case))


@pytest.mark.parametrize(
    "case", [FULL, _partial(0), _extra((0, 1))], ids=["full", "partial", "extra"]
)
def test_a_modality_read_afterwards_reads_the_joint_and_reaches_an_outside_parent(case):
    """A non-switching modality ``z`` read after the switching ``y`` reads the factor's joint.

    After ``y`` the factor holds the joint posterior over its state and every parent ``y`` read,
    its own mode parents and any parent outside them, so ``z``'s evidence reaches all of them:
    every parent's posterior, the factor posterior and the total evidence are the exact
    two-observation joint's. The budget leaves room for every live pair, so nothing is reduced.
    """
    reads_outside = any(g not in case.own for g in case.reads)
    k = 2 * len(case.w) if reads_outside else len(case.w)
    system, params, priors = _system(case, mixture_k=k, second=True)
    post, detail = system.infer_states(
        params, {"y": jnp.asarray([Y]), "z": jnp.asarray([Y2])}, priors=priors, detail=True
    )
    both = _exact(case, second=True)
    for g in range(len(case.sizes)):
        np.testing.assert_allclose(
            np.asarray(post[NAMES[g]].probs), both["marginals"][g], rtol=0, atol=TOL
        )
    total = float(detail.log_evidence["y"]) + float(detail.log_evidence["z"])
    np.testing.assert_allclose(total, both["log_ev"], rtol=0, atol=TOL)
    _check_x(post, both, case.n_banks)


def test_an_absent_switching_modality_leaves_the_banks_in_place_for_the_next():
    """``y`` statically absent, ``mixture_k`` 8 over a four-component prior: the prior is padded
    within each bank, so ``z`` reads the banks as it does at ``mixture_k`` 4."""
    results = []
    for k in (4, 8):
        system, params, priors = _system(FULL, mixture_k=k, second=True)
        results.append(
            system.infer_states(
                params,
                {"y": jnp.asarray([Y]), "z": jnp.asarray([Y2])},
                priors=priors,
                detail=True,
                present={"y": False},
            )
        )
    (at_k, at_k_detail), (padded, padded_detail) = results
    np.testing.assert_allclose(
        np.asarray(padded["a"].probs), np.asarray(at_k["a"].probs), rtol=0, atol=TOL
    )
    np.testing.assert_allclose(
        float(padded_detail.log_evidence["z"]), float(at_k_detail.log_evidence["z"]), atol=TOL
    )


# ------------------------------------------------------------------ dead slots and banks


def _loss(system, params, priors):
    def loss(y):
        post, det = system.infer_states(params, {"y": y}, priors=priors, detail=True)
        x = post["x"]
        pre = det.pre_reduce["y"]
        pre = x if pre is None else pre  # a non-switching modality grows nothing
        mode_ev = det.mode_log_evidence["y"]
        return (
            det.log_evidence["y"]
            + jnp.einsum("k,kd->", jax.nn.softmax(x.log_weights), x.means)
            + jnp.sum(jnp.where(post["a"].probs > 0, post["a"].probs, 0.0) ** 2)
            + jnp.einsum("k,kd->", jax.nn.softmax(pre.log_weights), pre.means)
            + jnp.sum(jnp.where(jnp.isfinite(mode_ev), mode_ev, 0.0))
        )

    return loss


def _check_gradient(case, **kw):
    """Gradients in every input finite, and the gradient in the datum against central
    differences: step 1e-5, whose truncation (1e-10) and rounding (1e-11) errors sit well
    inside the 1e-7 tolerance."""
    system, params, priors = _system(case, **kw)
    loss = _loss(system, params, priors)
    y = jnp.asarray(case.y)

    def full(p, q, y):
        return _loss(system, p, q)(y)

    for leaf in jax.tree.leaves(jax.grad(full, argnums=(0, 1, 2))(params, priors, y)):
        assert np.all(np.isfinite(np.asarray(leaf)))
    eps = 1e-5
    fd = (loss(y + eps) - loss(y - eps)) / (2 * eps)
    np.testing.assert_allclose(float(jax.grad(loss)(y)[0]), float(fd), rtol=0, atol=1e-7)


def _with_dead_slot(case_fn, *args):
    case = case_fn(*args)
    within = case.w.reshape(case.n_banks, -1).copy()
    within[0, 1] = 0.0
    within = within / within.sum(-1, keepdims=True)
    case.w = (_joint([case.beliefs[g] for g in case.own])[:, None] * within).reshape(-1)
    return case


@pytest.mark.parametrize(
    "case", [_with_dead_slot(_partial, 0), _with_dead_slot(_extra, (1, 0))], ids=["kept", "reduced"]
)
def test_a_dead_slot_in_a_bank_contributes_nothing_and_leaves_gradients_finite(case):
    """A slot of zero weight in a bank: the posteriors are the exact joint's, and with a
    modality parent outside the factor's own the within-bank reduce merges the dead pairs with
    finite gradients."""
    post, detail = _infer(case)
    _check(case, post, detail, _exact(case))
    _check_gradient(case)


@pytest.mark.parametrize("reads", [(0,), (1,), (1, 0)], ids=["full", "disjoint", "extra"])
def test_a_bank_with_no_mass_scores_zero_and_leaves_gradients_finite(reads):
    """Bank 1 carries no mass (its mode belief is not zero): its configurations score zero
    evidence, so its mode takes no posterior mass, nothing is NaN, and the gradients are
    finite. The carried bank masses differ from the beliefs here, so only the mode posteriors
    and the evidence are compared with the exact joint."""
    case = _extra(reads, bank_mass=[1.0, 0.0])
    post, detail = _infer(case)
    exact = _exact(case)
    _check_modes(post, detail, exact)
    assert float(post["a"].probs[1]) == 0.0
    for leaf in jax.tree.leaves((post, detail)):
        a = np.asarray(leaf)
        if a.dtype.kind == "f":
            assert not np.any(np.isnan(a))
    _check_gradient(case)


# ------------------------------------------- bank masses apart from the mode beliefs


MISMATCH = {
    "full": _full(bank_mass=[0.25, 0.75]),
    "partial": _partial(0, bank_mass=[0.1, 0.2, 0.3, 0.4]),
    "extra": _extra((0, 1), bank_mass=[0.85, 0.15]),
    "disjoint": _extra((1,), bank_mass=[0.85, 0.15]),
    "belief zero": _full(beliefs=(1.0, 0.0), bank_mass=[0.5, 0.5]),
}


@pytest.mark.parametrize("name", list(MISMATCH))
def test_the_banks_enter_at_their_joint_brought_up_to_date_by_the_beliefs(name):
    """The carried bank masses ``W`` differ from the mode beliefs: each bank enters at
    ``W'(c) ∝ W(c) prod_g q_g(c_g) / W_g(c_g)`` (the beliefs themselves for one own parent) with
    its within-bank weights, so the mode posteriors, the evidence and the factor posterior (each
    bank's mass, mean and covariance) are the exact joint's under that prior, and the learning
    statistics' per-mode counts (the modality configurations' mass in ``pre_reduce``) are the
    modality parents' joint posterior."""
    case = MISMATCH[name]
    reads_outside = any(g not in case.own for g in case.reads)
    post, detail = _infer(case, mixture_k=2 * len(case.w) if reads_outside else None)
    exact = _exact(case)
    _check(case, post, detail, exact)
    m_p = len(exact["reads_posterior"])
    counts = np.asarray(jax.nn.softmax(detail.pre_reduce["y"].log_weights)).reshape(-1, m_p)
    np.testing.assert_allclose(counts.sum(0), exact["reads_posterior"], rtol=0, atol=TOL)
    for leaf in jax.tree.leaves((post, detail)):
        a = np.asarray(leaf)
        if a.dtype.kind == "f":
            assert not np.any(np.isnan(a))


@pytest.mark.parametrize("bank_mass", [[0.25, 0.75], [1.0, 0.0]], ids=["apart", "dead bank"])
def test_the_non_switching_update_weighs_the_banks_by_the_mode_beliefs(bank_mass):
    """A modality with no mode parents of its own on the same factor: the posterior's bank
    masses are the mode posterior and the factor posterior is the exact joint's; a bank with no
    components scores zero."""
    case = _full(reads=(), bank_mass=bank_mass)
    post, detail = _infer(case)
    exact = _exact(case)
    np.testing.assert_allclose(np.asarray(post["a"].probs), exact["marginals"][0], atol=TOL)
    np.testing.assert_allclose(float(detail.log_evidence["y"]), exact["log_ev"], atol=TOL)
    _check_x(post, exact, case.n_banks)
    _check_gradient(case)


@pytest.mark.parametrize("name", ["full", "extra"])
def test_gradients_are_finite_when_the_bank_masses_differ_from_the_beliefs(name):
    _check_gradient(MISMATCH[name])


@pytest.mark.parametrize(
    ("case", "within_k"), [(_full(), 4), (_partial(1), 8)], ids=["full", "partial"]
)
def test_a_tabular_modality_on_the_mode_read_first_gives_the_exact_joint(case, within_k):
    """A tabular modality ``o`` on ``a`` moves its belief before ``y`` is read, so the carried
    bank masses (the prior's) differ from the beliefs ``y`` meets. The result is the exact joint
    of ``o`` and ``y``: the posterior given ``o`` (``q(a | o) ∝ q(a) L(o | a)``, exact for one
    tabular modality on one factor) conditioned on ``y``."""
    table = np.array([[0.8, 0.3], [0.2, 0.7]])  # L(o | a), one column per level of a
    system, params, priors = _system(case)
    system = dataclasses.replace(
        system, A_deps=(*system.A_deps, (0,)), modality_names=(*system.modality_names, "o")
    )
    likelihood = {
        **params.likelihood,
        "o": ConditionalCategorical(log_table=jnp.log(jnp.asarray(table)), parent_ndims=1),
    }
    params = dataclasses.replace(params, likelihood=likelihood)
    post, detail = system.infer_states(
        params, {"y": jnp.asarray(case.y), "o": jnp.asarray(1)}, priors=priors, detail=True
    )
    given_o = case.beliefs[0] * table[1]
    moved = copy.copy(case)
    moved.beliefs = [given_o / given_o.sum(), *case.beliefs[1:]]  # the carried w is unchanged
    assert post["x"].num_components == within_k
    _check(moved, post, detail, _exact(moved))


# ------------------------------------------------- several own parents, one joint


@pytest.mark.parametrize("read", [0, 1, None], ids=["switching on a", "switching on b", "plain"])
@pytest.mark.parametrize("z_first", [False, True], ids=["y then z", "z then y"])
def test_two_modalities_on_a_factor_with_two_own_parents_give_the_exact_joint(read, z_first):
    """Two own parents and two Gaussian modalities in one tick, in either order: after the first,
    the banks hold the joint mode posterior and the beliefs its marginals, so the second's mode
    prior is the banks' joint, and both parents' posteriors, the factor posterior and the total
    evidence are the exact two-observation joint's."""
    case = _partial(read)
    system, params, priors = _system(case, second=True, z_first=z_first)
    post, detail = system.infer_states(
        params, {"y": jnp.asarray([Y]), "z": jnp.asarray([Y2])}, priors=priors, detail=True
    )
    both = _exact(case, second=True)
    for g in range(2):
        want = both["marginals"][g]
        np.testing.assert_allclose(np.asarray(post[NAMES[g]].probs), want, rtol=0, atol=TOL)
    total = float(detail.log_evidence["y"]) + float(detail.log_evidence["z"])
    np.testing.assert_allclose(total, both["log_ev"], rtol=0, atol=TOL)
    _check_x(post, both, case.n_banks)


CORRELATED = [0.4, 0.1, 0.1, 0.4]  # bank masses over (a, b); marginals (0.5, 0.5) each


@pytest.mark.parametrize("read", [None, 0], ids=["plain", "switching"])
def test_beliefs_equal_to_the_bank_marginals_keep_the_banks_correlation(read):
    """Correlated banks whose marginals are the beliefs: the mode prior is the banks' joint, so a
    non-switching update is the carried mixture conditioned as it stands, and either update is
    the exact joint under the banks' prior."""
    case = _partial(read, bank_mass=CORRELATED)
    case.beliefs = [np.array([0.5, 0.5]), np.array([0.5, 0.5])]
    system, params, priors = _system(case)
    post, detail = system.infer_states(
        params, {"y": jnp.asarray(case.y)}, priors=priors, detail=True
    )
    _check(case, post, detail, _exact(case))
    if read is None:
        a = params.likelihood["y"]
        want, log_ev = condition_mixture(priors["x"], a.H, a.c, a.R_chol, jnp.asarray(case.y))
        for got, ref in zip(jax.tree.leaves(post["x"].mixture), jax.tree.leaves(want), strict=True):
            np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=0, atol=1e-12)
        np.testing.assert_allclose(float(detail.log_evidence["y"]), float(log_ev), atol=1e-12)
    _check_gradient(case)


@pytest.mark.parametrize("read", [None, 0, 1], ids=["plain", "switching on a", "switching on b"])
def test_a_parent_level_with_no_components_takes_no_mass(read):
    """Level 1 of ``a`` has no components in any bank while its belief is 0.4: the mode prior
    gives it zero mass, so its posterior is zero, nothing is NaN, the rest is the exact joint
    under that prior, and the gradients are finite."""
    case = _partial(read, bank_mass=[0.6, 0.4, 0.0, 0.0])
    case.beliefs = [np.array([0.6, 0.4]), np.array([0.6, 0.4])]
    post, detail = _infer(case)
    _check(case, post, detail, _exact(case))
    assert float(post["a"].probs[1]) == 0.0
    for leaf in jax.tree.leaves((post, detail)):
        a = np.asarray(leaf)
        if a.dtype.kind == "f":
            assert not np.any(np.isnan(a))
    _check_gradient(case)


@pytest.mark.parametrize("read", [None, 1], ids=["plain", "switching on b"])
def test_a_tabular_modality_on_one_of_two_own_parents_then_a_gaussian_one_is_exact(read):
    """A tabular modality on ``a`` moves its belief; the mode prior the Gaussian modality meets
    is the banks' joint with ``a``'s marginal brought up to date, the exact joint of both
    observations."""
    case = _partial(read)
    table = np.array([[0.8, 0.3], [0.2, 0.7]])  # L(o | a)
    system, params, priors = _system(case)
    system = dataclasses.replace(
        system, A_deps=(*system.A_deps, (0,)), modality_names=(*system.modality_names, "o")
    )
    likelihood = {
        **params.likelihood,
        "o": ConditionalCategorical(log_table=jnp.log(jnp.asarray(table)), parent_ndims=1),
    }
    params = dataclasses.replace(params, likelihood=likelihood)
    post, detail = system.infer_states(
        params, {"y": jnp.asarray(case.y), "o": jnp.asarray(1)}, priors=priors, detail=True
    )
    given_o = case.beliefs[0] * table[1]
    moved = copy.copy(case)
    moved.beliefs = [given_o / given_o.sum(), case.beliefs[1]]
    _check(moved, post, detail, _exact(moved))


# ------------------------------------------------------------------ jit, presence, dtype


@pytest.mark.parametrize(
    "case", [FULL, _partial(1), _extra((1, 0))], ids=["full", "partial", "extra"]
)
def test_the_update_is_the_same_under_jit(case):
    system, params, priors = _system(case)

    def run(p, y):
        return system.infer_states(p, {"y": y}, priors=priors, detail=True)

    eager = run(params, jnp.asarray(case.y))
    compiled = jax.jit(run)(params, jnp.asarray(case.y))
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(compiled), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=TOL)
    _check(case, *compiled, _exact(case))


@pytest.mark.parametrize("case", [FULL, _extra((1,))], ids=["full", "disjoint"])
def test_a_traced_presence_flag_selects_the_update_or_the_priors(case):
    system, params, priors = _system(case)

    @jax.jit
    def run(flag):
        return system.infer_states(
            params, {"y": jnp.asarray(case.y)}, priors=priors, detail=True, present={"y": flag}
        )

    post, detail = run(jnp.asarray(True))
    _check(case, post, detail, _exact(case))
    absent, absent_detail = run(jnp.asarray(False))
    for name, prior in priors.items():
        got = absent[name].mixture if name == "x" else absent[name]
        want = prior.mixture if name == "x" else prior
        for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert float(absent_detail.log_evidence["y"]) == 0.0


@pytest.mark.parametrize(
    "case", [FULL, _partial(1), _extra((1, 0)), _extra((1,))],
    ids=["full", "partial", "extra", "disjoint"],
)  # fmt: skip
def test_a_float32_model_stays_float32_under_64_bit_mode(case):
    """Every floating leaf of the posteriors and the detail is float32; the values agree with
    the float64 run to float32 precision (1e-5 on quantities of order one)."""
    post, detail = _infer(case, dtype=jnp.float32)
    for leaf in jax.tree.leaves((post, detail)):
        a = np.asarray(leaf)
        if a.dtype.kind == "f":
            assert a.dtype == np.float32
    _check_modes(post, detail, _exact(case), atol=1e-5)


# ------------------------------------------------------------------------------ runnalls


def test_under_runnalls_the_mixture_is_independent_of_the_modes():
    """``"runnalls"`` carries no banks: the mode posterior and evidence are the exact joint's
    with ``x`` independent of the modes a priori, and the global reduce keeps the moments."""
    post, detail = _infer(FULL, schedule="runnalls")
    exact = _exact(FULL, banked=False)
    np.testing.assert_allclose(np.asarray(post["a"].probs), exact["marginals"][0], atol=TOL)
    np.testing.assert_allclose(float(detail.log_evidence["y"]), exact["log_ev"], atol=TOL)
    mean, cov = _moments(post["x"])
    np.testing.assert_allclose(mean, exact["mean"], rtol=0, atol=TOL)
    np.testing.assert_allclose(cov, exact["cov"], rtol=0, atol=TOL)
    # the grown pairs all live, weighted by the carried weights and the mode belief
    grown_w = np.asarray(jax.nn.softmax(detail.pre_reduce["y"].log_weights)).reshape(4, 2)
    assert np.all(grown_w > 0)


# ------------------------------------------------------------ budgets and presence


@pytest.mark.parametrize("flag", [True, False], ids=["present", "absent"])
def test_a_prior_above_the_budget_is_reduced_within_each_bank_present_or_absent(flag):
    """Six prior components in two banks whose means interleave, ``mixture_k`` 2, under a traced
    presence flag and a static absence: present, each bank's pairs are reduced to its one slot
    (Runnalls keeps each bank's mass, mean and covariance, so the exact joint's hold); absent,
    each bank of the prior is reduced to its one slot the same way, where a merge across the
    banks would pair the nearest components of both, and the shapes of the two branches agree."""
    case = _extra((1, 0))
    case.mu = np.array([[-0.6], [0.9], [0.1], [-0.5], [1.0], [0.2]])  # banks interleave on x
    system, params, priors = _system(case, mixture_k=2)
    y = jnp.asarray(case.y)

    @jax.jit
    def run(present):
        return system.infer_states(
            params, {"y": y}, priors=priors, detail=True, present={"y": present}
        )

    post, detail = run(jnp.asarray(flag))
    assert post["x"].num_components == 2
    if flag:
        _check(case, post, detail, _exact(case))
        return
    static, _ = system.infer_states(params, {"y": y}, priors=priors, present={"y": False})
    prior_w = case.w.reshape(2, 3)
    for got in (post["x"], static["x"]):
        w = np.asarray(jax.nn.softmax(got.log_weights))
        np.testing.assert_allclose(w, prior_w.sum(-1) / prior_w.sum(), rtol=0, atol=TOL)
        for b in range(2):
            ws = prior_w[b] / prior_w[b].sum()
            np.testing.assert_allclose(
                float(got.means[b, 0]), ws @ case.mu[3 * b : 3 * b + 3, 0], rtol=0, atol=TOL
            )


@pytest.mark.parametrize("flag", [True, False], ids=["present", "absent"])
def test_a_traced_presence_flag_with_a_budget_above_the_prior_keeps_the_banks_for_the_next(
    flag,
):
    """``mixture_k`` 8 over a four-component prior, ``y`` under a traced flag, then ``z``: present,
    the exact two-observation joint; absent, ``z`` alone on the prior padded within each bank, the
    same as at ``mixture_k`` 4."""
    system, params, priors = _system(FULL, mixture_k=8, second=True)
    obs = {"y": jnp.asarray([Y]), "z": jnp.asarray([Y2])}

    @jax.jit
    def run(present):
        return system.infer_states(params, obs, priors=priors, detail=True, present={"y": present})

    post, detail = run(jnp.asarray(flag))
    if flag:
        both = _exact(FULL, second=True)
        np.testing.assert_allclose(np.asarray(post["a"].probs), both["marginals"][0], atol=TOL)
        total = float(detail.log_evidence["y"]) + float(detail.log_evidence["z"])
        np.testing.assert_allclose(total, both["log_ev"], rtol=0, atol=TOL)
        _check_x(post, both, FULL.n_banks)
        return
    small, _, _ = _system(FULL, mixture_k=4, second=True)
    ref, ref_detail = small.infer_states(
        params, obs, priors=priors, detail=True, present={"y": False}
    )
    np.testing.assert_allclose(np.asarray(post["a"].probs), np.asarray(ref["a"].probs), atol=TOL)
    np.testing.assert_allclose(
        float(detail.log_evidence["z"]), float(ref_detail.log_evidence["z"]), rtol=0, atol=TOL
    )
    np.testing.assert_allclose(_moments(post["x"])[0], _moments(ref["x"])[0], rtol=0, atol=TOL)


# --------------------------------------------------- a covered modality's expectation


def _expected_nll_by_enumeration(case, post):
    """``- E_q[log p(y | x, j)]`` over the consistent (component, modality mode) pairs of the
    posterior: component ``k`` at its weight, a mode outside the factor's own parents at its
    belief, a mode its bank disagrees with at zero."""
    x = post["x"]
    w = np.asarray(jax.nn.softmax(x.log_weights))
    mu, ch = np.asarray(x.means), np.asarray(x.chols)
    spb = len(w) // case.n_banks
    own_sizes = tuple(case.sizes[g] for g in case.own)
    obs_sizes = tuple(case.sizes[g] for g in case.reads)
    total = 0.0
    for k in range(len(w)):
        bank = np.unravel_index(k // spb, own_sizes)
        for j in range(int(np.prod(obs_sizes))):
            digits = np.unravel_index(j, obs_sizes)
            pairs = list(zip(case.reads, digits, strict=True))
            if any(g in case.own and dj != bank[case.own.index(g)] for g, dj in pairs):
                continue
            weight = w[k] * np.prod(
                [np.asarray(post[NAMES[g]].probs)[dj] for g, dj in pairs if g not in case.own]
            )
            h, c, r = case.gain[j], case.offset[j], case.noise[j]
            noise = r @ r.T
            inv = np.linalg.inv(noise)
            e = case.y - h @ mu[k] - c
            quad = e @ inv @ e + np.trace(h.T @ inv @ h @ ch[k] @ ch[k].T)
            total += weight * 0.5 * (quad + np.log(np.linalg.det(2 * np.pi * noise)))
    return total


@pytest.mark.parametrize(
    "case",
    [FULL, _partial(1), _extra((1, 0)), _orders((1, 0), (0, 1)), _extra((1,))],
    ids=["full", "partial", "extra", "orders", "disjoint"],
)
def test_a_covered_modalitys_expectation_weighs_only_the_consistent_pairs(case):
    """The expected negative log-likelihood a recognition-covered modality adds to the free
    energy reads the banks as the update does."""
    system, params, priors = _system(case)
    post, _ = system.infer_states(params, {"y": jnp.asarray(case.y)}, priors=priors)
    out = [post[n] for n in (*NAMES[: len(case.sizes)], "x")]
    got = expected_nll(
        system,
        params.likelihood["y"],
        0,
        jnp.asarray(case.y),
        out,
        out,
        system._families(params),
        len(out),
    )
    want = _expected_nll_by_enumeration(case, post)
    np.testing.assert_allclose(float(got), want, rtol=0, atol=TOL)
