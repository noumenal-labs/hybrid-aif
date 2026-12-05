"""The two-stage reduction of a grown mode-table mixture, and the joint merge cost it runs on.

:func:`~hybrid_aif.distributions.mode_mixture.reduce_mode_mixture` brings a grown
:class:`~hybrid_aif.distributions.mode_mixture.ModeMixtureGaussian` (each configuration's candidates
born with one-hot tables) to a budget: an optional compaction keeping each configuration's
heaviest candidates, Runnalls within each configuration, then Runnalls across configurations
under Runnalls' cost plus the tables' mass-weighted divergence from their merge. Pinned here:
the merge core's extra pair cost (absent, it is the merge it was; built a block of source
components at a time like Runnalls' own), the cost against its definition, the reduction with
no surplus against the mode-aligned reduction bit for bit, fewer slots than configurations and
budgets that are not a multiple of them (mass, moments and mode joint kept, banks recorded only
when the configurations divide the budget), the compaction's
dropped mass, dead slots and zero table entries (finite gradients), ``float32`` under ``jit``,
``vmap``, the conversion back to banks, and the compiled memory of a plausible size.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrid_aif.distributions import MixtureGaussian
from hybrid_aif.distributions import mixture as mixture_module
from hybrid_aif.distributions.mixture import _mode_aligned_reduce, _runnalls_merge
from hybrid_aif.distributions.mode_mixture import (
    ModeMixtureGaussian,
    _table_merge_cost,
    compact_mode_mixture,
    reduce_mode_mixture,
)
from hybrid_aif.inference.mode_mixture import (
    configuration_moments,
    grow_mode_mixture_prediction,
    grow_mode_mixture_switching,
    grown_mode_mixture,
    mode_joint_log_probs,
)


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


def _mixture(rng, k, d, dead=(), dtype=jnp.float64):
    lw = np.log(rng.dirichlet(np.ones(k)))
    lw[list(dead)] = -np.inf
    a = rng.normal(size=(k, d, d)) * 0.4
    covs = a @ np.swapaxes(a, -1, -2) + 0.2 * np.eye(d)
    return MixtureGaussian(
        log_weights=jnp.asarray(lw, dtype),
        means=jnp.asarray(rng.normal(size=(k, d)), dtype),
        chols=jnp.asarray(np.linalg.cholesky(covs), dtype),
    )


def _grown(rng, k, sizes, d, soft=True, dead=(), dtype=jnp.float64):
    """A prediction grow of a ``k``-component belief: ``k · M`` candidates, one-hot tables."""
    m = math.prod(sizes)
    base = _mixture(rng, k, d, dead, dtype)
    if soft:
        table = rng.dirichlet(np.ones(m), size=k)
        q = ModeMixtureGaussian(
            log_weights=base.log_weights,
            means=base.means,
            chols=base.chols,
            mode_log_probs=jnp.log(jnp.asarray(table, dtype)),
            parent_sizes=sizes,
        )
    else:
        q = ModeMixtureGaussian.independent(base, jnp.zeros(m, dtype), sizes)
    T = rng.dirichlet(np.ones(m), size=m)  # T[c', c] rows, any stochastic matrix
    F = np.eye(d)[None] * rng.uniform(0.5, 1.1, (m, 1, 1))
    return grow_mode_mixture_prediction(
        q,
        jnp.log(jnp.asarray(T, dtype)),
        jnp.asarray(F, dtype),
        jnp.asarray(rng.normal(size=(m, d)), dtype),
        jnp.asarray(np.broadcast_to(0.3 * np.eye(d), (m, d, d)).copy(), dtype),
    )


def _equal(a, b):
    return all(
        np.array_equal(np.asarray(x), np.asarray(y))
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


# ----------------------------------------------------------------- the merge core's extra cost


def _zero_cost(lw_i, lw_j, t_i, t_j):
    return jnp.zeros(jnp.broadcast_shapes(jnp.shape(lw_i), jnp.shape(lw_j)), lw_j.dtype)


@pytest.mark.parametrize(("n", "k", "d"), [(12, 4, 2), (40, 5, 16), (300, 10, 16)])
def test_a_zero_extra_cost_leaves_the_merge_bit_for_bit(n, k, d):
    """An extra pair cost of zero (and the side statistic it reads) changes no decision and no
    value: the outputs are the merge's without either, bit for bit, whether the initial costs
    are one block (small ``n``) or built a block of sources at a time (``n`` 300, ``d`` 16)."""
    rng = np.random.default_rng(n)
    m = _mixture(rng, n, d, dead=(1,))
    aux = jnp.asarray(rng.dirichlet(np.ones(3), size=n))
    plain = _runnalls_merge(m.log_weights, m.means, m.chols, k)
    with_aux = _runnalls_merge(m.log_weights, m.means, m.chols, k, aux=aux)
    zero = _runnalls_merge(m.log_weights, m.means, m.chols, k, aux=aux, extra_cost=_zero_cost)
    assert _equal(plain, with_aux[:3])
    assert _equal(with_aux, zero)


def test_the_extra_cost_built_in_blocks_equals_one_block(monkeypatch):
    """The joint cost's initial matrix a block of sources at a time (a budget forcing blocks)
    gives the same merge as one block."""
    rng = np.random.default_rng(5)
    g = _grown(rng, 6, (5,), 3)
    args = (g.log_weights, g.means, g.chols, 7)
    kw = dict(aux=jnp.exp(g.mode_log_probs), extra_cost=_table_merge_cost, extra_width=20)
    one_block = _runnalls_merge(*args, **kw)
    monkeypatch.setattr(mixture_module, "_PAIR_COST_BUDGET", 4096)
    blocks = _runnalls_merge(*args, **kw)
    for a, b in zip(one_block, blocks, strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-14)


def test_the_table_cost_is_the_weighted_divergence_from_the_merged_table():
    rng = np.random.default_rng(6)
    for _ in range(5):
        t_i, t_j = rng.dirichlet(np.ones(6), size=2)
        t_i[2] = 0.0
        t_i /= t_i.sum()
        w_i, w_j = rng.uniform(0.01, 2.0, size=2)
        t = (w_i * t_i + w_j * t_j) / (w_i + w_j)

        def kl(a, b):
            pos = a > 0
            return float(np.sum(a[pos] * np.log(a[pos] / b[pos])))

        want = w_i * kl(t_i, t) + w_j * kl(t_j, t)
        got = _table_merge_cost(jnp.log(w_i), jnp.log(w_j), jnp.asarray(t_i), jnp.asarray(t_j))
        np.testing.assert_allclose(float(got), want, rtol=1e-12, atol=1e-15)
    same = _table_merge_cost(jnp.log(0.3), jnp.log(0.6), jnp.asarray(t_j), jnp.asarray(t_j))
    assert float(same) == 0.0
    dead = _table_merge_cost(-jnp.inf, jnp.log(0.6), jnp.asarray(t_i), jnp.asarray(t_j))
    assert float(dead) == 0.0


# ------------------------------------------------------------------ the two-stage reduction


@pytest.mark.parametrize(
    ("k", "sizes", "d"), [(4, (2,), 1), (8, (4,), 2), (16, (2, 2), 3), (12, (3,), 2), (4, (1,), 2)]
)
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_with_no_surplus_the_reduction_is_the_mode_aligned_one_bit_for_bit(k, sizes, d, jit):
    """Budget ``k`` a multiple of ``M`` and ``k / M`` slots per configuration: stage two has
    nothing to do, and the belief over ``x`` is the mode-aligned (banked) reduction's, bit for
    bit; every table is one-hot at its bank's configuration and converts back losslessly."""
    rng = np.random.default_rng(k + d)
    g = _grown(rng, k, sizes, d, dead=(1,))
    m = math.prod(sizes)
    run = (
        (lambda g: reduce_mode_mixture(g, k))
        if not jit
        else jax.jit(lambda g: reduce_mode_mixture(g, k))
    )
    red, dropped = run(g)
    ref = _mode_aligned_reduce(g.log_weights, g.means, g.chols, k=k, num_modes=m)
    assert _equal((red.log_weights, red.means, red.chols), ref)
    assert float(dropped) == 0.0
    bank = np.arange(k) // (k // m)
    want = np.where(bank[:, None] == np.arange(m)[None, :], 0.0, -np.inf)
    np.testing.assert_array_equal(np.asarray(red.mode_log_probs), want)
    back = red.to_banks()  # dead slots take the heaviest component's moments
    live = np.isfinite(np.asarray(red.log_weights))
    np.testing.assert_array_equal(np.asarray(back.log_weights), np.asarray(red.log_weights))
    np.testing.assert_array_equal(np.asarray(back.means)[live], np.asarray(red.means)[live])
    np.testing.assert_array_equal(np.asarray(back.chols)[live], np.asarray(red.chols)[live])


@pytest.mark.parametrize(
    ("k_prior", "sizes", "k"),
    [(3, (5,), 3), (2, (2, 3), 4), (4, (3,), 5), (8, (3,), 7), (6, (2, 2), 6)],
)
def test_a_budget_below_or_off_the_configuration_count_keeps_mass_moments_and_modes(
    k_prior, sizes, k
):
    """Fewer slots than configurations, or a budget that is not a multiple of them: stage two
    merges across configurations, and the belief keeps its total mass, the mean and covariance
    of ``x`` and the joint mode belief (each merge holds the weight-average table)."""
    rng = np.random.default_rng(k_prior * 10 + k)
    g = _grown(rng, k_prior, sizes, 2)
    red, _ = reduce_mode_mixture(g, k)
    assert red.num_components == k
    np.testing.assert_allclose(float(jax.nn.logsumexp(red.log_weights)), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(red.mean()), np.asarray(g.mean()), rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(red.cov()), np.asarray(g.cov()), rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        np.exp(np.asarray(mode_joint_log_probs(red))),
        np.exp(np.asarray(mode_joint_log_probs(g))),
        rtol=0,
        atol=1e-13,
    )
    table = np.exp(np.asarray(red.mode_log_probs))
    np.testing.assert_allclose(table.sum(-1), 1.0, rtol=0, atol=1e-13)


@pytest.mark.parametrize(("k", "banked"), [(9, 0), (8, 1)])
def test_padding_to_a_budget_records_banks_only_when_the_configurations_divide_it(k, banked):
    """Eight grown candidates over two configurations, recorded in banks, padded to the budget
    with nothing merged: a budget of 9 cannot give each configuration an equal block of slots,
    so the result records no banks; a budget of 8 can, and records them. Either way the mass,
    the moments and the mode joint are the grown belief's."""
    m = MixtureGaussian(
        log_weights=jnp.log(jnp.full(8, 1 / 8)),
        means=jnp.arange(8.0)[:, None],
        chols=jnp.broadcast_to(jnp.eye(1), (8, 1, 1)),
    )
    g = grown_mode_mixture(m, (2,))
    red, folded = reduce_mode_mixture(g, k, grow_layout=True)
    assert red.num_components == k and red.banked_parents == banked
    assert float(folded) == 0.0
    np.testing.assert_allclose(float(jax.nn.logsumexp(red.log_weights)), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(red.mean()), np.asarray(g.mean()), rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.asarray(red.cov()), np.asarray(g.cov()), rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        np.exp(np.asarray(mode_joint_log_probs(red))),
        np.exp(np.asarray(mode_joint_log_probs(g))),
        rtol=0,
        atol=1e-13,
    )


def test_stage_two_merges_by_the_joint_cost():
    """Three configurations, one component each: two of weight 0.45 coincide in ``x``, the
    third (weight 0.1) sits 0.3 away. Runnalls on ``x`` alone merges the coincident pair for
    free; the joint cost charges that pair their tables' divergence, ``0.9 log 2``, more than
    the light component costs to merge into the first (about 0.26), so the joint merge takes the
    light one and keeps the two heavy configurations apart."""
    lw = jnp.log(jnp.asarray([0.45, 0.45, 0.1]))
    means = jnp.asarray([[0.0], [0.0], [0.3]])
    chols = jnp.ones((3, 1, 1))
    table = jnp.where(jnp.eye(3, dtype=bool), 0.0, -jnp.inf)
    g = ModeMixtureGaussian(
        log_weights=lw, means=means, chols=chols, mode_log_probs=table, parent_sizes=(3,)
    )
    x_only, *_ = _runnalls_merge(lw, means, chols, 2)
    np.testing.assert_allclose(np.sort(np.exp(np.asarray(x_only))), [0.1, 0.9], atol=1e-14)
    red, _ = reduce_mode_mixture(g, 2)
    np.testing.assert_allclose(np.exp(np.asarray(red.log_weights)), [0.55, 0.45], atol=1e-14)
    np.testing.assert_allclose(
        np.exp(np.asarray(red.mode_log_probs)),
        [[0.45 / 0.55, 0.0, 0.1 / 0.55], [0.0, 1.0, 0.0]],
        atol=1e-14,
    )
    np.testing.assert_allclose(np.asarray(red.mean()), np.asarray(g.mean()), atol=1e-14)


def test_the_compaction_reports_the_mass_it_drops():
    """Keeping each configuration's live candidates drops exactly nothing; keeping fewer drops
    the lightest live ones, whose normalised mass is reported, and the rest is renormalised."""
    rng = np.random.default_rng(8)
    k, sizes = 4, (3,)
    m = 3
    g = _grown(rng, k, sizes, 2, dead=(0, 2))
    kept, dropped = compact_mode_mixture(g, 2)
    assert float(dropped) == 0.0
    assert kept.num_components == 2 * m
    np.testing.assert_allclose(np.asarray(kept.mean()), np.asarray(g.mean()), atol=1e-14)
    full = _grown(rng, k, sizes, 2)
    w = np.asarray(jax.nn.softmax(full.log_weights)).reshape(k, m)  # (candidate, configuration)
    want = np.sort(w, axis=0)[:2].sum()  # each configuration's two lightest
    kept, dropped = compact_mode_mixture(full, 2)
    np.testing.assert_allclose(float(dropped), want, rtol=1e-12)
    assert float(dropped) > 0.0
    red, dropped2 = reduce_mode_mixture(full, 3, keep=2)
    np.testing.assert_allclose(float(dropped2), want, rtol=1e-12)
    np.testing.assert_allclose(float(jax.nn.logsumexp(red.log_weights)), 0.0, atol=1e-14)


def test_dead_slots_and_zero_table_entries_have_finite_gradients():
    """A dead component and table entries of zero, through a switching grow, a stage-two
    reduction and the read-outs: values finite where defined, gradients finite everywhere."""
    rng = np.random.default_rng(9)
    base = _mixture(rng, 3, 2, dead=(1,))
    table = np.array([[0.7, 0.3, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25], [0.0, 0.0, 0.0, 1.0]])
    with np.errstate(divide="ignore"):
        log_table = jnp.log(jnp.asarray(table))
    H = jnp.asarray(rng.normal(size=(2, 1, 2)))
    c = jnp.zeros((2, 1))
    R = jnp.full((2, 1, 1), 0.5)
    mode_of = np.array([0, 0, 1, 1])

    def loss(means, log_table, y):
        q = ModeMixtureGaussian(
            log_weights=base.log_weights,
            means=means,
            chols=base.chols,
            mode_log_probs=log_table,
            parent_sizes=(2, 2),
        )
        g, ev, mode_ev = grow_mode_mixture_switching(q, H, c, R, y, mode_of)
        red, _ = reduce_mode_mixture(g, 3)
        mass, mean, cov = configuration_moments(red)
        joint = mode_joint_log_probs(red)
        return (
            ev
            + jnp.sum(jnp.where(jnp.isfinite(mode_ev), mode_ev, 0.0))
            + jnp.sum(mass * mean[:, 0])
            + jnp.sum(cov)
            + jnp.sum(jnp.where(jnp.isfinite(joint), joint, 0.0))
            + jnp.einsum("k,kd->", jax.nn.softmax(red.log_weights), red.means)
        )

    y = jnp.asarray([0.4])
    value = loss(base.means, log_table, y)
    assert np.isfinite(float(value))
    for leaf in jax.grad(loss, argnums=(0, 1, 2))(base.means, log_table, y):
        assert np.all(np.isfinite(np.asarray(leaf)))


def test_float32_stays_float32_under_jit():
    """A ``float32`` belief under 64-bit mode: grows, reduction and read-outs stay ``float32``."""
    rng = np.random.default_rng(10)
    g = _grown(rng, 3, (2, 2), 2, dtype=jnp.float32)
    assert g.log_weights.dtype == jnp.float32

    @jax.jit
    def run(g):
        red, dropped = reduce_mode_mixture(g, 3, keep=2)
        return red, dropped, configuration_moments(red), mode_joint_log_probs(red)

    for leaf in jax.tree.leaves(run(g)):
        assert leaf.dtype == jnp.float32
    H = jnp.ones((2, 1, 2), jnp.float32)
    out = jax.jit(
        lambda q: grow_mode_mixture_switching(
            q,
            H,
            jnp.zeros((2, 1), jnp.float32),
            jnp.full((2, 1, 1), 0.5, jnp.float32),
            jnp.asarray([0.2], jnp.float32),
            np.array([0, 1, 0, 1]),
        )
    )(run(g)[0])
    for leaf in jax.tree.leaves(out):
        assert leaf.dtype == jnp.float32


def test_a_batch_reduces_as_each_belief_does():
    """``vmap`` over a batch of grown beliefs, and the batch axes the reduction takes itself,
    give each belief's own result; so does a switching grow under ``vmap``."""
    rng = np.random.default_rng(11)
    items = [_grown(rng, 3, (2,), 2) for _ in range(3)]
    batch = jax.tree.map(lambda *a: jnp.stack(a), *items)
    mapped = jax.vmap(lambda g: reduce_mode_mixture(g, 3, keep=2))(batch)
    direct = reduce_mode_mixture(batch, 3, keep=2)
    for i, g in enumerate(items):
        one = reduce_mode_mixture(g, 3, keep=2)
        for got in (mapped, direct):
            for a, b in zip(jax.tree.leaves(one), jax.tree.leaves(got), strict=True):
                np.testing.assert_allclose(np.asarray(b)[i], np.asarray(a), rtol=0, atol=1e-13)
    H, c, R = jnp.ones((2, 1, 2)), jnp.zeros((2, 1)), jnp.full((2, 1, 1), 0.5)

    def grow(q):
        return grow_mode_mixture_switching(q, H, c, R, jnp.asarray([0.3]), np.arange(2))

    mapped = jax.vmap(grow)(batch)
    for i, g in enumerate(items):
        for a, b in zip(jax.tree.leaves(grow(g)), jax.tree.leaves(mapped), strict=True):
            np.testing.assert_allclose(np.asarray(b)[i], np.asarray(a), rtol=0, atol=1e-13)


def test_the_conversion_to_banks_refuses_what_it_would_lose():
    rng = np.random.default_rng(12)
    soft = ModeMixtureGaussian.independent(
        _mixture(rng, 4, 1), jnp.log(jnp.asarray([0.5, 0.5])), (2,)
    )
    with pytest.raises(Exception, match="not one-hot"):
        soft.to_banks()
    with pytest.raises(Exception, match="not one-hot"):
        jax.jit(lambda q: q.to_banks())(soft).log_weights.block_until_ready()
    crowded = ModeMixtureGaussian(
        log_weights=jnp.zeros(4),
        means=jnp.zeros((4, 1)),
        chols=jnp.ones((4, 1, 1)),
        mode_log_probs=jnp.asarray([[0.0, -jnp.inf]] * 3 + [[-jnp.inf, 0.0]]),
        parent_sizes=(2,),
    )
    with pytest.raises(Exception, match="more live components"):
        crowded.to_banks()
    odd = ModeMixtureGaussian.independent(_mixture(rng, 3, 1), jnp.zeros(2), (2,))
    with pytest.raises(ValueError, match="multiple"):
        odd.to_banks()
    assert issubclass(eqx.EquinoxRuntimeError, Exception)


# -------------------------------------------------------------------- a plausible size


def test_a_plausible_size_compiles_with_bounded_temporaries():
    """``K`` 8 slots, ``M`` 125 configurations, ``d`` 16: a switching grow (1000 candidates) and
    the reduction to 8 (stage one 8 to 1 per configuration, stage two 125 to 8 under the joint
    cost), compiled from shapes alone. With the initial costs built a block of sources at a time
    its temporaries are about 12 MB; built as one block they would be about 48 MB."""
    k, m, d, p = 8, 125, 16, 5
    f64 = jnp.float64

    def step(q, H, c, R, y):
        g, ev, _ = grow_mode_mixture_switching(q, H, c, R, y, np.arange(m) % p)
        red, _ = reduce_mode_mixture(g, k)
        return red, ev

    def spec(*shape):
        return jax.ShapeDtypeStruct(shape, f64)

    q = jax.eval_shape(
        lambda: ModeMixtureGaussian(
            log_weights=jnp.zeros(k, f64),
            means=jnp.zeros((k, d), f64),
            chols=jnp.zeros((k, d, d), f64),
            mode_log_probs=jnp.zeros((k, m), f64),
            parent_sizes=(5, 5, 5),
        )
    )
    compiled = jax.jit(step).lower(q, spec(p, 4, d), spec(p, 4), spec(p, 4, 4), spec(4)).compile()
    temp = compiled.memory_analysis().temp_size_in_bytes
    assert temp < 24 * 2**20, temp / 2**20


def test_the_inherited_constructor_and_reductions_are_refused():
    """A method that would return the belief without its mode table raises instead."""
    q = ModeMixtureGaussian.from_banks(
        MixtureGaussian(
            log_weights=jnp.zeros(4),
            means=jnp.zeros((4, 2)),
            chols=jnp.broadcast_to(jnp.eye(2), (4, 2, 2)),
        ),
        (2,),
    )
    with pytest.raises(TypeError, match="mode table"):
        q.reduce(2)
    with pytest.raises(TypeError, match="mode table"):
        q.reduce_mode_aligned(2, 2)
    with pytest.raises(TypeError, match="mode table"):
        ModeMixtureGaussian.from_gaussian(q.moment_match())
    assert q.mixture.reduce(2).num_components == 2
