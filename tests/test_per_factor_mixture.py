"""Mixture settings per state factor: ``mixture_k``, ``mixture_schedule`` and ``mixture_surplus``
each take one value (every mixture-carried state factor) or a mapping by state factor name.

The strong check is a System of two mixture-carried state factors that do not interact (no
shared parents, modalities or controls), declared with different settings: each factor's
posteriors, predictions and planning scores equal those of a standalone System holding that
factor alone with the same settings as single values. Then the validation rules, merge and its
views, ``describe`` (format 0.3 holds single values), and ``jit``/``vmap``.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrid_aif.composition import merge, subsystem
from hybrid_aif.description import DescriptionError, describe
from hybrid_aif.distributions import (
    Categorical,
    ConditionalCategorical,
    ConditionalGaussian,
    MixtureGaussian,
)
from hybrid_aif.distributions.mode_mixture import ModeMixtureGaussian
from hybrid_aif.factors import LinearGaussianObservation, LinearGaussianTransition
from hybrid_aif.objectives import total
from hybrid_aif.system import System, SystemParams

TOL = 1e-12


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


# ------------------------------------------------------------------------------ the blocks
#
# Block A: a two-level mode chosen by u_mode, and a one-dimensional x_a whose transition
# switches on it, observed by a linear-Gaussian modality; mode_aligned, k=4, surplus 1.
# Block B: a three-level gear chosen by u_gear, and x_b switching on it, unobserved (a
# Runnalls-reduced mixture is not filtered against evidence); runnalls, k=8.

A_SETTINGS = {"mixture_k": 4, "mixture_schedule": "mode_aligned", "mixture_surplus": 1}
B_SETTINGS = {"mixture_k": 8, "mixture_schedule": "runnalls", "mixture_surplus": 0}


def _block_a():
    decl = {
        "transition": {
            "mode": ConditionalCategorical(
                log_table=jnp.log(jnp.asarray([[0.5, 0.9, 0.1], [0.5, 0.1, 0.9]])),
                parent_ndims=1,
            ),
            "xa": LinearGaussianTransition(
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
    # state factors (mode, xa); modalities ya on xa, om on mode
    return decl, ((), (0,)), ((1,), (0,)), (True, False)


def _block_b():
    decl = {
        "transition": {
            "gear": ConditionalCategorical(
                log_table=jnp.log(jnp.asarray([[0.6, 0.1], [0.3, 0.2], [0.1, 0.7]])),
                parent_ndims=1,
            ),
            "xb": LinearGaussianTransition(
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


def _joint(**overrides):
    settings = dict(
        mixture_k={"xa": 4, "xb": 8},
        mixture_schedule={"xa": "mode_aligned"},
        mixture_surplus={"xa": 1},
    )
    return _build([_block_a(), _block_b()], **{**settings, **overrides})


def _alone_a():
    return _build([_block_a()], **A_SETTINGS)


def _alone_b():
    return _build([_block_b()], **B_SETTINGS)


OBS = [
    {"ya": jnp.asarray([0.4]), "om": jnp.asarray(1), "og": jnp.asarray(0)},
    {"ya": jnp.asarray([-0.7]), "om": jnp.asarray(0), "og": jnp.asarray(1)},
    {"ya": jnp.asarray([1.1]), "om": jnp.asarray(1), "og": jnp.asarray(1)},
]
ACTIONS = [{"a_mode": 1, "a_gear": 0}, {"a_mode": 0, "a_gear": 1}, {"a_mode": 1, "a_gear": 1}]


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


# ------------------------------------------------------------------------- the strong check


def test_each_factor_filters_as_it_does_alone_over_several_ticks():
    """``infer_states`` then ``update_empirical_prior`` for three ticks: every state factor of the
    joint System equals the standalone System holding its block, and each mixture keeps its own
    budget (x_a a mode-joint belief of 4 components, x_b a plain mixture of 8 once grown)."""
    joint, jp = _joint()
    sa, pa = _alone_a()
    sb, pb = _alone_b()
    a_names, b_names = set(sa.state_names), set(sb.state_names)
    qj, qa, qb = joint.initial_priors(jp), sa.initial_priors(pa), sb.initial_priors(pb)
    for name in a_names:
        _same(qj[name], qa[name])
    for name in b_names:
        _same(qj[name], qb[name])
    for obs, action in zip(OBS, ACTIONS, strict=True):
        qj, _ = joint.infer_states(jp, obs, qj)
        qa, _ = sa.infer_states(pa, _only(obs, {"ya", "om"}), _only(qa, a_names))
        qb, _ = sb.infer_states(pb, _only(obs, {"og"}), _only(qb, b_names))
        for name in a_names:
            _same(qj[name], qa[name])
        for name in b_names:
            _same(qj[name], qb[name])
        qj = joint.update_empirical_prior(jp, qj, action)
        qa = sa.update_empirical_prior(pa, _only(qa, a_names), {"a_mode": action["a_mode"]})
        qb = sb.update_empirical_prior(pb, _only(qb, b_names), {"a_gear": action["a_gear"]})
        for name in a_names:
            _same(qj[name], qa[name])
        for name in b_names:
            _same(qj[name], qb[name])
    assert isinstance(qj["xa"], ModeMixtureGaussian) and qj["xa"].num_components == 4
    assert not isinstance(qj["xb"], ModeMixtureGaussian) and qj["xb"].num_components == 8


def test_open_loop_prediction_matches_the_standalone_blocks():
    joint, jp = _joint()
    sa, pa = _alone_a()
    sb, pb = _alone_b()
    policy = jnp.asarray([[1, 0], [0, 1], [1, 1]], jnp.int32)
    pj = joint.predict_beliefs(jp, joint.initial_priors(jp), policy)
    pra = sa.predict_beliefs(pa, sa.initial_priors(pa), policy[:, :1])
    prb = sb.predict_beliefs(pb, sb.initial_priors(pb), policy[:, 1:])
    for step_j, step_a, step_b in zip(pj, pra, prb, strict=True):
        for name in sa.state_names:
            _same(step_j[name], step_a[name])
        for name in sb.state_names:
            _same(step_j[name], step_b[name])
    assert pj[-1]["xb"].num_components == 8 and pj[-1]["xa"].num_components == 4


def test_policy_scores_are_the_sum_of_the_standalone_blocks():
    """Every term here reads one block, so a joint policy's G is block A's G of its u_mode column
    plus block B's of its u_gear column."""
    joint, jp = _joint()
    sa, pa = _alone_a()
    sb, pb = _alone_b()
    q, _ = joint.infer_states(jp, OBS[0])
    qa, _ = sa.infer_states(pa, _only(OBS[0], {"ya", "om"}))
    qb, _ = sb.infer_states(pb, _only(OBS[0], {"og"}))
    policies = joint.policies(jp)
    g = total(joint.score_policies(jp, q, policies))
    ga = total(sa.score_policies(pa, _only(qa, set(sa.state_names)), policies[..., :1]))
    gb = total(sb.score_policies(pb, _only(qb, set(sb.state_names)), policies[..., 1:]))
    for x, y, z in zip(jax.tree.leaves(g), jax.tree.leaves(ga), jax.tree.leaves(gb), strict=True):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y) + np.asarray(z), atol=1e-10)


def test_single_values_equal_the_mapping_naming_every_factor():
    """A single-valued System and the same System written with mappings naming every
    mixture-carried factor give the same posteriors and scores, bitwise."""
    single, sp = _joint(mixture_k=8, mixture_schedule="mode_aligned", mixture_surplus=1)
    mapped, mp = _joint(
        mixture_k={"xa": 8, "xb": 8},
        mixture_schedule={"xa": "mode_aligned", "xb": "mode_aligned"},
        mixture_surplus={"xa": 1, "xb": 1},
    )
    qs, qm = single.initial_priors(sp), mapped.initial_priors(mp)
    for obs, action in zip(OBS[:2], ACTIONS[:2], strict=True):
        qs, _ = single.infer_states(sp, obs, qs)
        qm, _ = mapped.infer_states(mp, obs, qm)
        for name in single.state_names:
            _same(qs[name], qm[name], 0.0)
        qs = single.update_empirical_prior(sp, qs, action)
        qm = mapped.update_empirical_prior(mp, qm, action)
    policies = single.policies(sp)
    _same(
        total(single.score_policies(sp, qs, policies)),
        total(mapped.score_policies(mp, qm, policies)),
        0.0,
    )


def test_a_mapping_is_stored_as_pairs_in_factor_order_and_reads_back():
    joint, _ = _joint(mixture_k={"xb": 8, "xa": 4})
    assert joint.mixture_k == (("xa", 4), ("xb", 8))
    assert dict(joint.mixture_k) == {"xa": 4, "xb": 8}
    assert joint.mixture_schedule == (("xa", "mode_aligned"),)
    hash(joint)
    assert dataclasses.replace(joint) == joint


# ------------------------------------------------------------------------------ validation


@pytest.mark.parametrize("field", ["mixture_k", "mixture_schedule", "mixture_surplus"])
def test_a_key_that_is_not_a_state_factor_raises_at_construction(field):
    value = {"mixture_k": 4, "mixture_schedule": "mode_aligned", "mixture_surplus": 1}[field]
    with pytest.raises(ValueError, match=rf"{field} names \['xc'\], which are not state factors"):
        _joint(**{field: {"xa": value, "xc": value}})


def test_a_control_node_is_not_a_state_factor_key():
    with pytest.raises(ValueError, match=r"mixture_k names \['u_mode'\], which are not state"):
        _joint(mixture_k={"xa": 4, "xb": 8, "u_mode": 2})


@pytest.mark.parametrize(
    "field, value, words",
    [
        ("mixture_k", 0, "a positive int"),
        ("mixture_schedule", "greedy", "'runnalls' or 'mode_aligned'"),
        ("mixture_surplus", -1, "a non-negative int"),
    ],
)
def test_a_bad_value_raises_at_construction(field, value, words):
    with pytest.raises(ValueError, match=rf"{field}\['xa'\] must be {words}"):
        _joint(**{field: {"xa": value}})


def test_a_budget_mapping_missing_a_mixture_factor_raises_at_validation():
    joint, jp = _joint(mixture_k={"xa": 4})  # constructs: the families need the params
    with pytest.raises(ValueError, match=r"factor\(s\) \['xb'\] carry mixture beliefs"):
        joint.infer_states(jp, OBS[0])


@pytest.mark.parametrize("field", ["mixture_k", "mixture_schedule", "mixture_surplus"])
def test_a_key_naming_a_factor_not_mixture_carried_raises_at_validation(field):
    value = {"mixture_k": 4, "mixture_schedule": "runnalls", "mixture_surplus": 0}[field]
    base = {"mixture_k": {"xa": 4, "xb": 8}}
    joint, jp = _joint(**{**base, field: {**base.get(field, {}), "gear": value}})
    with pytest.raises(
        ValueError, match=rf"{field} names \['gear'\], which are not mixture-carried state"
    ):
        joint.infer_states(jp, OBS[0])


def test_the_runnalls_refusal_reads_the_schedule_of_the_observed_factor():
    """x_a observed under its own schedule "runnalls" is refused, naming it, whatever x_b's."""
    joint, jp = _joint(mixture_schedule={"xb": "mode_aligned"})
    with pytest.raises(NotImplementedError, match=r"mixture-carried factor 'xa' under"):
        joint.infer_states(jp, OBS[0])


# ----------------------------------------------------------------------------------- merge


def test_merge_takes_each_components_settings_under_its_prefix():
    sa, pa = _alone_a()
    sb, pb = _alone_b()
    composite, cp = merge({"a": sa, "b": sb}, {"a": pa, "b": pb})
    assert dict(composite.mixture_k) == {"a.xa": 4, "b.xb": 8}
    assert dict(composite.mixture_schedule) == {"a.xa": "mode_aligned", "b.xb": "runnalls"}
    assert dict(composite.mixture_surplus) == {"a.xa": 1, "b.xb": 0}
    view_a, _ = subsystem(composite, cp, "a")
    view_b, _ = subsystem(composite, cp, "b")
    assert view_a.mixture_k == (("a.xa", 4),) and view_b.mixture_k == (("b.xb", 8),)
    assert view_a.mixture_schedule == (("a.xa", "mode_aligned"),)
    assert view_b.mixture_surplus == (("b.xb", 0),)
    # the composite filters each component's factors as the component does alone
    obs = {f"a.{k}": v for k, v in OBS[0].items() if k != "og"} | {"b.og": OBS[0]["og"]}
    q, _ = composite.infer_states(cp, obs)
    qa, _ = sa.infer_states(pa, _only(OBS[0], {"ya", "om"}))
    qb, _ = sb.infer_states(pb, _only(OBS[0], {"og"}))
    for name in sa.state_names:
        _same(q[f"a.{name}"], qa[name])
    for name in sb.state_names:
        _same(q[f"b.{name}"], qb[name])


def test_merge_keeps_one_value_where_the_components_agree():
    sa, pa = _alone_a()
    composite, _ = merge({"a": sa, "c": sa}, {"a": pa, "c": pa})
    assert composite.mixture_k == 4
    assert composite.mixture_schedule == "mode_aligned"
    assert composite.mixture_surplus == 1


def test_merge_of_a_component_given_by_name_qualifies_its_names():
    joint, jp = _joint()
    sb, pb = _alone_b()
    composite, cp = merge({"j": joint, "b": sb}, {"j": jp, "b": pb})
    assert dict(composite.mixture_k) == {"j.xa": 4, "j.xb": 8, "b.xb": 8}
    leaf = dict(dict(composite.subsystems)["j"].config)
    assert dict(leaf["mixture_k"]) == {"j.xa": 4, "j.xb": 8}
    view, vp = subsystem(composite, cp, "j")
    assert dict(view.mixture_k) == {"j.xa": 4, "j.xb": 8}
    view.infer_states(vp, {f"j.{k}": v for k, v in OBS[0].items()})


# -------------------------------------------------------------------------------- describe


def test_describe_writes_a_uniform_mapping_as_one_value():
    uniform, up = _joint(
        mixture_k={"xa": 4, "xb": 4},
        mixture_schedule={"xa": "mode_aligned", "xb": "mode_aligned"},
        mixture_surplus={},
    )
    single, sp = _joint(mixture_k=4, mixture_schedule="mode_aligned", mixture_surplus=0)
    written = describe(uniform, up, arrays="inline").document
    assert written["configuration"]["inference"]["mixture_k"] == 4
    assert written["configuration"]["inference"]["mixture_schedule"] == "mode_aligned"
    expected = describe(single, sp, arrays="inline").document
    assert {k: v for k, v in written.items() if k != "library_version"} == {
        k: v for k, v in expected.items() if k != "library_version"
    }


@pytest.mark.parametrize(
    "field, value",
    [
        ("mixture_k", {"xa": 4, "xb": 8}),
        ("mixture_schedule", {"xa": "mode_aligned"}),
        ("mixture_surplus", {"xa": 1}),
    ],
)
def test_describe_refuses_settings_that_differ_across_factors(field, value):
    settings = {"mixture_k": 4, "mixture_schedule": "mode_aligned", "mixture_surplus": 0}
    system, params = _joint(**{**settings, field: value})
    with pytest.raises(DescriptionError, match=rf"{field} gives .*no document form for per-factor"):
        describe(system, params, arrays="inline")


def test_describe_writes_a_leaf_record_given_by_name_as_its_one_value():
    """A leaf whose settings are given by name, alike over its mixture-carried factors, is
    written in its record (here written because the leaves differ on gamma) as the one value."""
    joint, jp = _joint(
        mixture_k={"xa": 4, "xb": 4},
        mixture_schedule={"xa": "mode_aligned", "xb": "mode_aligned"},
        mixture_surplus=0,
    )
    sa, pa = _alone_a()
    sa = dataclasses.replace(sa, mixture_surplus=0, gamma=4.0)
    composite, cp = merge({"j": joint, "a": sa}, {"j": jp, "a": pa})
    written = describe(composite, cp, arrays="inline").document
    assert written["configuration"]["inference"]["mixture_k"] == 4
    record = written["components"]["leaves"]["j"]["configuration"]
    assert record["mixture_k"] == 4 and record["mixture_schedule"] == "mode_aligned"


# ------------------------------------------------------------------------------ jit and vmap


def test_per_factor_budgets_under_jit_and_vmap():
    joint, jp = _joint()
    q0 = joint.initial_priors(jp)

    def tick(ya, prior):
        q, _ = joint.infer_states(jp, {**OBS[0], "ya": ya}, prior)
        return joint.update_empirical_prior(jp, q, ACTIONS[0])

    eager = tick(OBS[0]["ya"], q0)
    jitted = jax.jit(tick)(OBS[0]["ya"], q0)
    for name in joint.state_names:
        _same(eager[name], jitted[name], 1e-10)
    ys = jnp.asarray([[0.4], [-0.3], [1.0]])
    batched = jax.vmap(tick, in_axes=(0, None))(ys, q0)
    assert batched["xa"].means.shape == (3, 4, 1)
    assert batched["xb"].means.shape == (3, 8, 2)
    one = tick(ys[1], q0)
    _same(jax.tree.map(lambda x: x[1], batched["xb"]), one["xb"], 1e-10)
