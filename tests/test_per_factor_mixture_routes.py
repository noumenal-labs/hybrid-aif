"""Per-factor mixture settings on the routes ``tests/test_per_factor_mixture.py`` does not cover.

The strong check of that file, carried to each route: a System of two non-interacting blocks
(block A: mode -> x_a, mode_aligned, k=4, surplus 1; block B: gear -> x_b, runnalls, k=8) gives
per state factor exactly what each block gives as a standalone System with its settings as
single values. The routes: ``replay``, the planning faces (``infer_policies``, ``act``), tables
learned within the plan, a nonlinear switching transition, the recognition schedule check, the
per-component mirror, a nested ``joint_planner`` and the runner's planning carry.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrid_aif import Grid
from hybrid_aif.composition import joint_planner, merge, plan, run, sample, subsystem, with_mirror
from hybrid_aif.controls import Box, ControlStep
from hybrid_aif.distributions import (
    Categorical,
    ConditionalCategorical,
    ConditionalDirichlet,
    ConditionalGaussian,
    MixtureGaussian,
    MLPConditional,
)
from hybrid_aif.distributions.mode_mixture import ModeMixtureGaussian
from hybrid_aif.factors import (
    LinearGaussianObservation,
    LinearGaussianTransition,
    NonlinearGaussianTransition,
    Recognition,
)
from hybrid_aif.objectives import total
from hybrid_aif.replay import replay
from hybrid_aif.system import System, SystemParams
from hybrid_aif.system.mirror import mirror

TOL = 1e-12


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


# ------------------------------------------------------------------------------ the blocks
#
# Copied from tests/test_per_factor_mixture.py.

A_SETTINGS = {"mixture_k": 4, "mixture_schedule": "mode_aligned", "mixture_surplus": 1}
B_SETTINGS = {"mixture_k": 8, "mixture_schedule": "runnalls", "mixture_surplus": 0}


def _block_a(xa_transition=None):
    decl = {
        "transition": {
            "mode": ConditionalCategorical(
                log_table=jnp.log(jnp.asarray([[0.5, 0.9, 0.1], [0.5, 0.1, 0.9]])),
                parent_ndims=1,
            ),
            "xa": xa_transition
            or LinearGaussianTransition(
                F=jnp.asarray([[0.9]]),
                innovations=ConditionalGaussian(
                    loc=jnp.asarray([[-1.2], [1.2]]),
                    chol=jnp.asarray([[[0.3]], [[0.45]]]),
                    parent_ndims=1,
                ),
            ),
        },
        "prior": {
            "mode": Categorical.from_probs(jnp.asarray([0.6, 0.4])),
            "xa": MixtureGaussian(
                log_weights=jnp.log(jnp.asarray([0.36, 0.24, 0.28, 0.12])),
                means=jnp.asarray([[-1.0], [-0.5], [1.0], [1.5]]),
                chols=jnp.asarray([[[0.4]], [[0.3]], [[0.5]], [[0.35]]]),
            ),
        },
        "likelihood": {
            "ya": LinearGaussianObservation(
                H=jnp.asarray([[1.0]]), c=jnp.zeros(1), noise=jnp.asarray([[0.5]])
            ),
            "om": ConditionalCategorical(
                log_table=jnp.log(jnp.asarray([[0.8, 0.3], [0.2, 0.7]])), parent_ndims=1
            ),
        },
        "obs_targets": {"om": Categorical.from_probs(jnp.asarray([0.7, 0.3]))},
    }
    return decl, ((), (0,)), ((1,), (0,)), (True, False)


def _block_b(xb_transition=None):
    decl = {
        "transition": {
            "gear": ConditionalCategorical(
                log_table=jnp.log(jnp.asarray([[0.6, 0.1], [0.3, 0.2], [0.1, 0.7]])),
                parent_ndims=1,
            ),
            "xb": xb_transition
            or LinearGaussianTransition(
                F=jnp.asarray([[0.8, 0.1], [0.0, 0.95]]),
                innovations=ConditionalGaussian(
                    loc=jnp.asarray([[-1.0, 0.2], [0.0, 0.5], [1.5, -0.3]]),
                    chol=jnp.asarray(
                        [
                            [[0.3, 0.0], [0.05, 0.2]],
                            [[0.25, 0.0], [0.0, 0.3]],
                            [[0.4, 0.0], [-0.1, 0.35]],
                        ]
                    ),
                    parent_ndims=1,
                ),
            ),
        },
        "prior": {
            "gear": Categorical.from_probs(jnp.asarray([0.2, 0.5, 0.3])),
            "xb": MixtureGaussian(
                log_weights=jnp.log(jnp.asarray([0.55, 0.45])),
                means=jnp.asarray([[-0.4, 0.3], [0.9, -0.2]]),
                chols=jnp.asarray([[[0.5, 0.0], [0.1, 0.4]], [[0.6, 0.0], [0.0, 0.3]]]),
            ),
        },
        "likelihood": {
            "og": ConditionalCategorical(
                log_table=jnp.log(jnp.asarray([[0.7, 0.2, 0.1], [0.3, 0.8, 0.9]])),
                parent_ndims=1,
            ),
        },
        "obs_targets": {"og": Categorical.from_probs(jnp.asarray([0.4, 0.6]))},
    }
    return decl, ((), (0,)), ((0,),), (True, False)


def _build(blocks, **settings):
    """One System of ``blocks`` (each ``(decl, B_deps, A_deps, controlled)``, local indices)
    side by side, with ``settings`` as the mixture settings."""
    B_deps, A_deps, controlled, states, mods = [], [], [], [], []
    transition, prior, likelihood, obs_targets = {}, {}, {}, {}
    for decl, b_deps, a_deps, ctl in blocks:
        offset = len(B_deps)
        B_deps += [tuple(g + offset for g in deps) for deps in b_deps]
        A_deps += [tuple(g + offset for g in deps) for deps in a_deps]
        controlled += list(ctl)
        states += list(decl["transition"])
        mods += list(decl["likelihood"])
        transition.update(decl["transition"])
        prior.update(decl["prior"])
        likelihood.update(decl["likelihood"])
        obs_targets.update(decl["obs_targets"])
    system = System(
        A_deps=tuple(A_deps),
        B_deps=tuple(B_deps),
        controlled=tuple(controlled),
        policy_len=2,
        state_names=tuple(states),
        modality_names=tuple(mods),
        **settings,
    )
    params = SystemParams(
        likelihood=likelihood,
        transition=transition,
        initial_state_prior=prior,
        obs_targets=obs_targets,
        state_targets={},
        terminal_targets={},
    )
    return system, params


JOINT_SETTINGS = dict(
    mixture_k={"xa": 4, "xb": 8},
    mixture_schedule={"xa": "mode_aligned"},
    mixture_surplus={"xa": 1},
)


def _joint(block_a=None, block_b=None, **overrides):
    blocks = [block_a or _block_a(), block_b or _block_b()]
    return _build(blocks, **{**JOINT_SETTINGS, **overrides})


def _alone_a(block=None):
    return _build([block or _block_a()], **A_SETTINGS)


def _alone_b(block=None):
    return _build([block or _block_b()], **B_SETTINGS)


OBS = [
    {"ya": jnp.asarray([0.4]), "om": jnp.asarray(1), "og": jnp.asarray(0)},
    {"ya": jnp.asarray([-0.7]), "om": jnp.asarray(0), "og": jnp.asarray(1)},
    {"ya": jnp.asarray([1.1]), "om": jnp.asarray(1), "og": jnp.asarray(1)},
]
ACTIONS = [{"a_mode": 1, "a_gear": 0}, {"a_mode": 0, "a_gear": 1}, {"a_mode": 1, "a_gear": 1}]
A_MODS, B_MODS = {"ya", "om"}, {"og"}


def _same(a, b, tol=TOL):
    """Two beliefs alike: one structure (type, component count, static layout), every array
    equal to ``tol``."""
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    assert ta == tb, (ta, tb)
    for x, y in zip(la, lb, strict=True):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0, atol=tol)


def _only(d, keys):
    return {k: v for k, v in d.items() if k in keys}


def _stack(seq):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *seq)


def _product_index(policies, pa, pb):
    """For each joint policy (columns u_mode, u_gear), the index of its u_mode column among
    ``pa`` and of its u_gear column among ``pb``."""
    pol, pa, pb = (np.asarray(x) for x in (policies, pa, pb))
    ia = [int(np.flatnonzero((pa == p[..., :1]).all(axis=(1, 2)))[0]) for p in pol]
    ib = [int(np.flatnonzero((pb == p[..., 1:]).all(axis=(1, 2)))[0]) for p in pol]
    return np.asarray(ia), np.asarray(ib)


# ---------------------------------------------------------------------------------- replay


def test_replay_traces_each_factor_as_the_standalone_blocks_do():
    """``replay`` of the two-block System over three ticks: each state factor's posterior and
    prior traces equal the standalone block's replay (the carry seed is padded per factor: x_a a
    mode-joint belief of 4 components, x_b a plain mixture of 8), the free energy is the sum of
    the blocks', and the policy posterior is the product of the blocks' (each joint policy's G
    is the sum of its two columns' G)."""
    joint, jp = _joint()
    sa, pa = _alone_a()
    sb, pb = _alone_b()
    obs = _stack(OBS)
    acts = _stack([{k: jnp.asarray(v) for k, v in a.items()} for a in ACTIONS])
    rj = replay(joint, jp, obs, acts)
    ra = replay(sa, pa, _only(obs, A_MODS), _only(acts, {"a_mode"}))
    rb = replay(sb, pb, _only(obs, B_MODS), _only(acts, {"a_gear"}))
    for names, ref in ((sa.state_names, ra), (sb.state_names, rb)):
        for name in names:
            _same(rj.beliefs[name], ref.beliefs[name])
            _same(rj.priors[name], ref.priors[name])
    assert isinstance(rj.beliefs["xa"], ModeMixtureGaussian)
    assert rj.beliefs["xa"].means.shape == (3, 4, 1)
    assert not isinstance(rj.beliefs["xb"], ModeMixtureGaussian)
    assert rj.beliefs["xb"].means.shape == (3, 8, 2)
    np.testing.assert_allclose(
        np.asarray(rj.free_energy), np.asarray(ra.free_energy + rb.free_energy), atol=1e-10
    )
    ia, ib = _product_index(joint.policies(jp), sa.policies(pa), sb.policies(pb))
    want = np.asarray(ra.q_pi.probs)[:, ia] * np.asarray(rb.q_pi.probs)[:, ib]
    np.testing.assert_allclose(np.asarray(rj.q_pi.probs), want, atol=1e-10)


# ------------------------------------------------------------------------ planning faces


def test_infer_policies_is_the_product_of_the_standalone_blocks():
    """``infer_policies`` on the two-block System: the policy posterior is the product of the
    blocks' (each over its own control column), and ``act`` under deterministic selection takes
    each block's own choice."""
    joint, jp = _joint()
    sa, pa = _alone_a()
    sb, pb = _alone_b()
    q, _ = joint.infer_states(jp, OBS[0])
    qa, _ = sa.infer_states(pa, _only(OBS[0], A_MODS))
    qb, _ = sb.infer_states(pb, _only(OBS[0], B_MODS))
    qa = _only(qa, set(sa.state_names))
    qb = _only(qb, set(sb.state_names))
    q_pi, _ = joint.infer_policies(jp, q)
    qa_pi, _ = sa.infer_policies(pa, qa)
    qb_pi, _ = sb.infer_policies(pb, qb)
    ia, ib = _product_index(joint.policies(jp), sa.policies(pa), sb.policies(pb))
    want = np.asarray(qa_pi.probs)[ia] * np.asarray(qb_pi.probs)[ib]
    np.testing.assert_allclose(np.asarray(q_pi.probs), want, atol=1e-10)
    key = jax.random.PRNGKey(0)
    action, _, _ = joint.act(key, jp, q, selection="deterministic")
    action_a, _, _ = sa.act(key, pa, qa, selection="deterministic")
    action_b, _, _ = sb.act(key, pb, qb, selection="deterministic")
    assert int(action["a_mode"]) == int(action_a["a_mode"])
    assert int(action["a_gear"]) == int(action_b["a_gear"])


# -------------------------------------------------------------- nonlinear switching step


class _ShiftA(eqx.Module):
    """x_a's map over its mode level: ``0.9 x + 0.2 sin x + c[m]`` (controls ``(m,)``)."""

    c: jax.Array

    def __call__(self, x, controls):
        (mode,) = controls
        return 0.9 * x + 0.2 * jnp.sin(x) + self.c[mode]


class _ShiftB(eqx.Module):
    """x_b's map over its gear level: ``F x + 0.1 tanh x + c[g]`` (controls ``(g,)``)."""

    F: jax.Array
    c: jax.Array

    def __call__(self, x, controls):
        (gear,) = controls
        return self.F @ x + 0.1 * jnp.tanh(x) + self.c[gear]


def _nonlinear_a():
    noise = ConditionalGaussian(
        loc=jnp.zeros((2, 1)), chol=jnp.asarray([[[0.3]], [[0.45]]]), parent_ndims=1
    )
    fn = _ShiftA(jnp.asarray([[-1.2], [1.2]]))
    return _block_a(NonlinearGaussianTransition(fn, noise, "first_order"))


def _nonlinear_b():
    noise = ConditionalGaussian(
        loc=jnp.zeros((3, 2)),
        chol=jnp.asarray(
            [[[0.3, 0.0], [0.05, 0.2]], [[0.25, 0.0], [0.0, 0.3]], [[0.4, 0.0], [-0.1, 0.35]]]
        ),
        parent_ndims=1,
    )
    fn = _ShiftB(
        jnp.asarray([[0.8, 0.1], [0.0, 0.95]]), jnp.asarray([[-1.0, 0.2], [0.0, 0.5], [1.5, -0.3]])
    )
    return _block_b(NonlinearGaussianTransition(fn, noise, "first_order"))


@pytest.mark.parametrize("which", ["a", "b", "both"])
def test_a_nonlinear_switching_factor_filters_and_plans_as_it_does_alone(which):
    """With block A's, block B's or both continuous transitions nonlinear over their mode
    (the nonlinear branch of the switching step, which reads the factor's own budget and
    schedule), three ticks of ``infer_states`` and ``update_empirical_prior``, the open-loop
    prediction and the policy scores of the two-block System equal the standalone blocks'."""
    block_a = _nonlinear_a() if which in ("a", "both") else _block_a()
    block_b = _nonlinear_b() if which in ("b", "both") else _block_b()
    joint, jp = _joint(block_a, block_b)
    sa, pa = _alone_a(block_a)
    sb, pb = _alone_b(block_b)
    a_names, b_names = set(sa.state_names), set(sb.state_names)
    if which in ("a", "both"):
        assert isinstance(jp.transition["xa"], NonlinearGaussianTransition)
    if which in ("b", "both"):
        assert isinstance(jp.transition["xb"], NonlinearGaussianTransition)
    qj, qa, qb = joint.initial_priors(jp), sa.initial_priors(pa), sb.initial_priors(pb)
    for obs, action in zip(OBS, ACTIONS, strict=True):
        qj, _ = joint.infer_states(jp, obs, qj)
        qa, _ = sa.infer_states(pa, _only(obs, A_MODS), _only(qa, a_names))
        qb, _ = sb.infer_states(pb, _only(obs, B_MODS), _only(qb, b_names))
        for names, ref in ((a_names, qa), (b_names, qb)):
            for name in names:
                _same(qj[name], ref[name])
        qj = joint.update_empirical_prior(jp, qj, action)
        qa = sa.update_empirical_prior(pa, _only(qa, a_names), {"a_mode": action["a_mode"]})
        qb = sb.update_empirical_prior(pb, _only(qb, b_names), {"a_gear": action["a_gear"]})
        for names, ref in ((a_names, qa), (b_names, qb)):
            for name in names:
                _same(qj[name], ref[name])
    assert isinstance(qj["xa"], ModeMixtureGaussian) and qj["xa"].num_components == 4
    assert not isinstance(qj["xb"], ModeMixtureGaussian) and qj["xb"].num_components == 8
    policy = jnp.asarray([[1, 0], [0, 1]], jnp.int32)
    pj = joint.predict_beliefs(jp, qj, policy)
    pra = sa.predict_beliefs(pa, qa, policy[:, :1])
    prb = sb.predict_beliefs(pb, qb, policy[:, 1:])
    for step_j, step_a, step_b in zip(pj, pra, prb, strict=True):
        for name in a_names:
            _same(step_j[name], step_a[name])
        for name in b_names:
            _same(step_j[name], step_b[name])
    policies = joint.policies(jp)
    g = total(joint.score_policies(jp, qj, policies))
    ga = total(sa.score_policies(pa, qa, policies[..., :1]))
    gb = total(sb.score_policies(pb, qb, policies[..., 1:]))
    for x, y, z in zip(jax.tree.leaves(g), jax.tree.leaves(ga), jax.tree.leaves(gb), strict=True):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y) + np.asarray(z), atol=1e-10)


# ----------------------------------------------------------- the recognition schedule check
#
# The terrain block of tests/test_recognition_analytic.py (terrain -> x, x measured by a
# recognition module reading the image modality), beside block B.

R_M, R_K = 3, 6
R_INNOV = ConditionalGaussian(
    loc=jnp.asarray([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.5]]),
    chol=jnp.stack([0.3 * jnp.eye(2)] * 3),
    parent_ndims=1,
)
R_TERRAIN = Categorical.from_probs(jnp.asarray([0.5, 0.3, 0.2]))
_R_WITHIN = np.asarray([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]])
R_X_PRIOR = MixtureGaussian(
    log_weights=jnp.log(
        jnp.asarray((np.asarray(R_TERRAIN.probs)[:, None] * _R_WITHIN).reshape(-1))
    ),
    means=jnp.asarray([[-1.0, 0.0], [-0.6, 0.3], [0.0, -0.2], [0.3, 0.1], [0.9, 0.4], [1.3, 0.6]]),
    chols=jnp.stack([0.4 * jnp.eye(2)] * R_K),
)
R_KEY = jax.random.PRNGKey(0)
R_IMG = jax.random.normal(jax.random.PRNGKey(7), (16,))
R_OBS = {"cue": jnp.asarray(1), "fix": jnp.asarray([0.5, 0.2]), "img": R_IMG}


def _rec_module():
    return MLPConditional.from_shapes(
        (16,), 2, key=jax.random.PRNGKey(5), width=8, depth=1, frozen=True, init_scale=0.3
    )


def _terrain_block():
    decl = {
        "transition": {
            "terrain": ConditionalCategorical(
                log_table=jnp.log(jnp.asarray([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])),
                parent_ndims=1,
            ),
            "x": LinearGaussianTransition(F=0.9 * jnp.eye(2), innovations=R_INNOV),
        },
        "prior": {"terrain": R_TERRAIN, "x": R_X_PRIOR},
        "likelihood": {
            "cue": ConditionalCategorical(
                log_table=jnp.log(jnp.asarray([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])),
                parent_ndims=1,
            ),
            "fix": LinearGaussianObservation(H=jnp.eye(2), c=jnp.zeros(2), noise=0.4 * jnp.eye(2)),
            "img": MLPConditional.from_shapes((2, 3), 16, key=R_KEY, width=8, depth=1, frozen=True),
        },
        "obs_targets": {},
    }
    return decl, ((0,), (0,)), ((0,), (1,), (1, 0)), (False, False)


def _with_recognition(blocks, entries, **settings):
    system, params = _build(blocks, **settings)
    system = dataclasses.replace(
        system,
        policy_len=1,
        recognition=tuple(Recognition(v, ("obs:img",)) for v in entries),
    )
    params = dataclasses.replace(params, recognition={v: _rec_module() for v in entries})
    return system, params


def test_a_measurement_on_the_mode_aligned_factor_is_accepted_beside_a_runnalls_one():
    """Under a schedule by name (x mode_aligned, x_b runnalls), a recognition measurement of x
    is accepted, and each factor's posterior equals its standalone block's."""
    joint, jp = _with_recognition(
        [_terrain_block(), _block_b()],
        ("x",),
        mixture_k={"x": R_K, "xb": 8},
        mixture_schedule={"x": "mode_aligned"},
    )
    alone, ap = _with_recognition(
        [_terrain_block()], ("x",), mixture_k=R_K, mixture_schedule="mode_aligned"
    )
    sb, pb = _alone_b()
    q, _ = joint.infer_states(jp, {**R_OBS, "og": jnp.asarray(1)})
    qa, _ = alone.infer_states(ap, R_OBS)
    qb, _ = sb.infer_states(pb, {"og": jnp.asarray(1)})
    for name in alone.state_names:
        _same(q[name], qa[name])
    for name in sb.state_names:
        _same(q[name], qb[name])
    assert isinstance(q["x"], ModeMixtureGaussian)


def test_a_measurement_on_a_runnalls_factor_is_refused_naming_it():
    """A recognition measurement of x_b, whose schedule (by name) is runnalls while x's is
    mode_aligned, is refused at validation naming x_b and its own schedule."""
    joint, jp = _with_recognition(
        [_terrain_block(), _block_b()],
        ("xb",),
        mixture_k={"x": R_K, "xb": 8},
        mixture_schedule={"x": "mode_aligned", "xb": "runnalls"},
    )
    with pytest.raises(
        ValueError,
        match=r"recognition:xb: a measurement of the mixture-carried factor 'xb' under "
        r"mixture_schedule='runnalls'",
    ):
        joint.infer_states(jp, {**R_OBS, "og": jnp.asarray(1)})


# ------------------------------------------------------------ tables learned within the plan
#
# Rovers after tests/test_plan_learning.py: a terrain drawn from the field of the cell a 2-D
# position mixture falls in, the position switched by the terrain and moved by a velocity
# control, so terrain and position are a closed pair. Two rovers side by side, mode_aligned,
# with budgets 3 and 6.

GRID = Grid(shape=(3, 3), low=-3.0, high=3.0, axes=(0, 1))
ROVER_K = {"p": 3, "q": 6}


def _rover_spec(name):
    if name == "p":
        field = jnp.ones((3, 9)).at[:, 0].set(jnp.asarray([8.0, 1.0, 1.0]))
        field = field.at[:, 4].set(jnp.asarray([1.0, 6.0, 1.0]))
        return field, jnp.asarray([[0.3, 0.0], [0.0, 0.3], [-0.3, -0.3]])
    field = (
        jnp.tile(jnp.asarray([[0.4], [1.2], [0.3]]), (1, 9))
        .at[:, 8]
        .set(jnp.asarray([1.0, 1.0, 6.0]))
    )
    return field, jnp.asarray([[-0.2, 0.1], [0.25, -0.2], [0.1, 0.35]])


def _rovers(names, learn, mixture_k):
    """The rovers ``names`` side by side (each: terrain ``t_<n>``, position ``x_<n>``, velocity
    ``u_<n>``, modalities ``tex_<n>`` on the terrain and ``fix_<n>`` on the position), the
    tables ``transition:t_<n>`` of ``learn`` learned within the plan."""
    n, S = len(names), 2 * len(names)
    B_deps, A_deps = [], []
    lik, tr, pri, ctl = {}, {}, {}, {}
    for i, r in enumerate(names):
        field, drift = _rover_spec(r)
        B_deps += [(2 * i + 1,), (2 * i, S + i)]
        A_deps += [(2 * i,), (2 * i + 1,)]
        lik[f"tex_{r}"] = ConditionalCategorical(
            log_table=jnp.log(0.9 * jnp.eye(3) + 0.05), parent_ndims=1
        )
        lik[f"fix_{r}"] = LinearGaussianObservation(
            H=jnp.eye(2), c=jnp.zeros(2), noise=0.3 * jnp.eye(2)
        )
        tr[f"t_{r}"] = ConditionalDirichlet(concentration=field, parent_ndims=1)
        innovations = ConditionalGaussian(
            loc=drift, chol=jnp.broadcast_to(0.05 * jnp.eye(2), (3, 2, 2)), parent_ndims=1
        )
        tr[f"x_{r}"] = LinearGaussianTransition(F=jnp.eye(2), innovations=innovations, G=jnp.eye(2))
        pri[f"t_{r}"] = Categorical(logits=jnp.zeros(3))
        pri[f"x_{r}"] = MixtureGaussian(
            log_weights=jnp.log(jnp.ones(3) / 3),
            means=jnp.asarray([[0.0, 0.0], [0.5, -0.5], [-0.4, 0.3]]),
            chols=jnp.broadcast_to(0.3 * jnp.eye(2), (3, 2, 2)),
        )
        ctl[f"u_{r}"] = Box(-jnp.ones(2), jnp.ones(2))
    system = System(
        A_deps=tuple(A_deps),
        B_deps=(*B_deps, *[()] * n),
        controls=tuple(range(S, S + n)),
        action_names=tuple(f"a_{r}" for r in names),
        modality_names=tuple(m for r in names for m in (f"tex_{r}", f"fix_{r}")),
        state_names=tuple(s for r in names for s in (f"t_{r}", f"x_{r}")),
        control_names=tuple(f"u_{r}" for r in names),
        cells={f"x_{r}": GRID for r in names},
        policy_len=2,
        epistemic=tuple(f"transition:t_{r}" for r in names),
        plan_learning=tuple(f"transition:t_{r}" for r in learn),
        mixture_k=mixture_k,
        mixture_schedule="mode_aligned",
        planner="gradient",
    )
    params = SystemParams(likelihood=lik, transition=tr, initial_state_prior=pri, control=ctl)
    return system, params


VELOCITIES = {
    "p": [jnp.asarray([0.2, -0.1]), jnp.asarray([0.6, 0.5]), jnp.asarray([-0.4, 0.3])],
    "q": [jnp.asarray([-0.3, 0.4]), jnp.asarray([0.1, -0.7]), jnp.asarray([0.5, 0.5])],
}


def _plan_carry(carry):
    """The belief half of a planning carry (``(qs, qs_prev)`` pairs when a term reads the
    previous step)."""
    return carry[0] if isinstance(carry, tuple) and not hasattr(carry, "counts") else carry


@pytest.mark.parametrize("learn", [("p",), ("q",), ("p", "q")])
def test_a_table_learned_within_the_plan_is_seeded_at_its_own_factors_budget(learn):
    """Two rovers with budgets 3 and 6, the terrain table of ``learn`` learned within the plan:
    each working table is seeded with a leading axis of its own pair's budget (not the other
    rover's), and three imagined steps of the planner context's transition and step terms give
    each rover's beliefs, working counts and novelty leaf exactly as that rover alone."""
    joint, jp = _rovers(("p", "q"), learn, {f"x_{r}": k for r, k in ROVER_K.items()})
    alone = {r: _rovers((r,), tuple(x for x in learn if x == r), ROVER_K[r]) for r in ("p", "q")}
    ctx = joint.planner_context(jp, joint.initial_priors(jp))
    ctxs = {r: s.planner_context(p, s.initial_priors(p)) for r, (s, p) in alone.items()}
    seeded = _plan_carry(ctx.init_beliefs).counts
    assert set(seeded) == {f"transition:t_{r}" for r in learn}
    for r in learn:
        assert seeded[f"transition:t_{r}"].shape == (ROVER_K[r], 3, 9)
    carry, carries = ctx.init_beliefs, {r: c.init_beliefs for r, c in ctxs.items()}
    for t in range(3):
        step = ControlStep(entries=(VELOCITIES["p"][t], VELOCITIES["q"][t]))
        carry = ctx.transition_fn(carry, step)
        tree = ctx.step_terms_fn(carry, step, jnp.asarray(t))
        for i, r in enumerate(("p", "q")):
            own = ControlStep(entries=(VELOCITIES[r][t],))
            carries[r] = ctxs[r].transition_fn(carries[r], own)
            ref_tree = ctxs[r].step_terms_fn(carries[r], own, jnp.asarray(t))
            got, want = _plan_carry(carry), _plan_carry(carries[r])
            beliefs = getattr(got, "beliefs", got)
            ref_beliefs = getattr(want, "beliefs", want)
            for j in range(2):
                _same(beliefs[2 * i + j], ref_beliefs[j], 1e-10)
            if r in learn:
                key = f"transition:t_{r}"
                _same(got.counts[key], want.counts[key], 1e-10)
            key = f"transition:t_{r}"
            _same(tree["infogain"][key], ref_tree["infogain"][key], 1e-10)
    assert beliefs[1].num_components == 3 and beliefs[3].num_components == 6


# ------------------------------------------- the composite: joint planner, mirror and runner


def _composite():
    sa, pa = _alone_a()
    sb, pb = _alone_b()
    return merge({"a": sa, "b": sb}, {"a": pa, "b": pb})


def _settings(system):
    return {
        f: dict(getattr(system, f)) for f in ("mixture_k", "mixture_schedule", "mixture_surplus")
    }


COMPOSITE_SETTINGS = {
    "mixture_k": {"a.xa": 4, "b.xb": 8},
    "mixture_schedule": {"a.xa": "mode_aligned", "b.xb": "runnalls"},
    "mixture_surplus": {"a.xa": 1, "b.xb": 0},
}


def _scores_are_the_blocks(system, params, prefix=""):
    """The planner System's policy scores equal block A's G of its u_mode column plus block B's
    of its u_gear column, from the posteriors after ``OBS[0]``."""
    sa, pa = _alone_a()
    sb, pb = _alone_b()
    obs = {f"{prefix}a.{k}": v for k, v in OBS[0].items() if k in A_MODS}
    obs[f"{prefix}b.og"] = OBS[0]["og"]
    q, _ = system.infer_states(params, obs)
    qa, _ = sa.infer_states(pa, _only(OBS[0], A_MODS))
    qb, _ = sb.infer_states(pb, _only(OBS[0], B_MODS))
    for name in sa.state_names:
        _same(q[f"{prefix}a.{name}"], qa[name])
    for name in sb.state_names:
        _same(q[f"{prefix}b.{name}"], qb[name])
    assert system.control_names == (f"{prefix}a.u_mode", f"{prefix}b.u_gear")
    policies = system.policies(params)
    g = total(system.score_policies(params, q, policies))
    ga = total(sa.score_policies(pa, _only(qa, set(sa.state_names)), policies[..., :1]))
    gb = total(sb.score_policies(pb, _only(qb, set(sb.state_names)), policies[..., 1:]))
    for x, y, z in zip(jax.tree.leaves(g), jax.tree.leaves(ga), jax.tree.leaves(gb), strict=True):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y) + np.asarray(z), atol=1e-10)


def test_the_joint_planner_carries_each_factors_settings_and_scores_as_the_blocks():
    """``joint_planner`` of a merge of the two standalone blocks (settings that differ, so the
    composite holds them by name): the planner System holds each state factor's budget, schedule
    and surplus, and its scores are the sum of the standalone blocks'."""
    composite, cp = _composite()
    planner, pp = joint_planner(composite, cp)
    assert _settings(planner) == COMPOSITE_SETTINGS
    _scores_are_the_blocks(planner, pp)


def test_a_nested_joint_planner_takes_the_nodes_own_factors_settings():
    """``joint_planner`` of the node ``pair`` (the merge of the two blocks) inside a composite
    whose third component has settings of its own (k=6, surplus 0): the planner System holds
    the pair's factors' settings only, and its scores are the sum of the standalone blocks'."""
    pair, pair_p = _composite()
    sc, pc = _build([_block_a()], mixture_k=6, mixture_schedule="mode_aligned", mixture_surplus=0)
    outer, op = merge({"pair": pair, "c": sc}, {"pair": pair_p, "c": pc})
    assert dict(outer.mixture_k) == {"pair.a.xa": 4, "pair.b.xb": 8, "c.xa": 6}
    planner, pp = joint_planner(outer, op, "pair")
    want = {f: {f"pair.{n}": v for n, v in s.items()} for f, s in COMPOSITE_SETTINGS.items()}
    assert _settings(planner) == want
    _scores_are_the_blocks(planner, pp, "pair.")


def test_the_per_component_mirror_gives_each_leaf_its_own_settings_under_local_names(monkeypatch):
    """The per-component mirror of the merge of the two blocks builds each component's leaf with
    its own factors' mixture settings under their local names (x_a: 4, mode_aligned, 1; x_b: 8,
    runnalls, 0), the merged world holds them by qualified name, and the world samples."""
    from hybrid_aif.composition import component_mirror

    composite, cp = _composite()
    built, built_params = {}, {}
    real_merge = component_mirror.merge

    def spy(systems, params, bindings):
        built.update(systems)
        built_params.update(params)
        return real_merge(systems, params, bindings)

    monkeypatch.setattr(component_mirror, "merge", spy)
    world, wp = mirror(composite, cp, per_component=True)
    assert set(built) == {"a", "b"}
    assert _settings(built["a"]) == {
        "mixture_k": {"xa": 4},
        "mixture_schedule": {"xa": "mode_aligned"},
        "mixture_surplus": {"xa": 1},
    }
    assert _settings(built["b"]) == {
        "mixture_k": {"xb": 8},
        "mixture_schedule": {"xb": "runnalls"},
        "mixture_surplus": {"xb": 0},
    }
    assert _settings(world) == COMPOSITE_SETTINGS
    view, _ = subsystem(world, wp, "b")
    assert _settings(view) == {f: {"b.xb": s["b.xb"]} for f, s in COMPOSITE_SETTINGS.items()}
    #  each leaf steps alone under its own settings (the face validates them)
    for leaf, (x, k) in (("a", ("xa", 4)), ("b", ("xb", 8))):
        system, params = built[leaf], built_params[leaf]
        action = {a: jnp.asarray(1) for a in system.names.actions}
        q = system.update_empirical_prior(params, system.initial_priors(params), action)
        assert q[x].num_components == k


def _reset_beliefs(system, params):
    _, carry, _ = plan()(system, jax.random.PRNGKey(0), None, None, params)
    return carry.beliefs


def test_the_planning_carry_pads_each_factor_to_its_own_budget():
    """``plan()``'s reset carry (the runner's canonical form) of the two-block System and of the
    merged composite: x_a a mode-joint belief of 4 components, x_b a plain mixture of 8, each
    equal to its standalone block's reset carry."""
    joint, jp = _joint()
    composite, cp = _composite()
    ra = _reset_beliefs(*_alone_a())
    rb = _reset_beliefs(*_alone_b())
    for system, params, a, b in ((joint, jp, "", ""), (composite, cp, "a.", "b.")):
        got = _reset_beliefs(system, params)
        for name in ("mode", "xa"):
            _same(got[f"{a}{name}"], ra[name])
        for name in ("gear", "xb"):
            _same(got[f"{b}{name}"], rb[name])
    assert isinstance(ra["xa"], ModeMixtureGaussian) and ra["xa"].num_components == 4
    assert not isinstance(rb["xb"], ModeMixtureGaussian) and rb["xb"].num_components == 8


@pytest.mark.parametrize("joint_mind", [True, False])
def test_a_mirrored_world_runs_with_each_mind_carrying_its_own_budgets(joint_mind):
    """``with_mirror(per_component=True)`` of the merge, run three rounds with the model planned
    as one mind (``joint_planner`` of ``model``) or per component: every recorded carry holds
    x_a as a mode-joint belief of 4 components and x_b as a plain mixture of 8, and the joint
    mind's beliefs at each round equal the standalone blocks filtered by hand on the
    observations it received and the actions it emitted."""
    composite, cp = _composite()
    system, params = with_mirror(composite, cp, per_component=True)
    worlds = {"world.a": sample(), "world.b": sample()}
    minds = (
        {"model": plan(selection="deterministic")}
        if joint_mind
        else {f"model.{c}": plan(selection="deterministic") for c in ("a", "b")}
    )
    traj = run(system, params, 3, jax.random.PRNGKey(1), {**minds, **worlds}, record_carries=True)
    for mind in minds:
        for carry in traj.carries[mind]:
            xa = [b for n, b in carry.beliefs.items() if n.endswith(".xa")]
            xb = [b for n, b in carry.beliefs.items() if n.endswith(".xb")]
            for b in xa:
                assert isinstance(b, ModeMixtureGaussian) and b.num_components == 4
            for b in xb:
                assert not isinstance(b, ModeMixtureGaussian) and b.num_components == 8
    if not joint_mind:
        return
    record = traj["model"]
    carries = traj.carries["model"]
    for c, (alone, ap), mods, action in (
        ("a", _alone_a(), ("ya", "om"), "a_mode"),
        ("b", _alone_b(), ("og",), "a_gear"),
    ):
        prior = {n: carries[0].beliefs[f"model.{c}.{n}"] for n in alone.state_names}
        for t in range(3):
            obs = {m: record.received[f"{c}.{m}"][t] for m in mods}
            present = {m: bool(record.present[f"{c}.{m}"][t]) for m in mods}
            q, _ = alone.infer_states(ap, obs, prior, present=present)
            a = {action: record.emitted[f"{c}.{action}"][t]}
            prior = alone.update_empirical_prior(ap, q, a)
            for n in alone.state_names:
                _same(carries[t + 1].beliefs[f"model.{c}.{n}"], prior[n], 1e-10)
