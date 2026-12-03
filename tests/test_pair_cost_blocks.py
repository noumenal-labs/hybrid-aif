"""The Runnalls reductions build their initial pair-cost matrix a block of source components at a
time (``_initial_pair_costs``).

- memory: above the budget no intermediate holds every pair's merged covariance (an
  ``n * n * d * d`` array), read from the traced program without running it;
- exactness: results and gradients under any block size are bitwise those of the whole matrix in
  one block, for both reductions, float32 and float64, batched and unbatched, with and without
  ``aux``, with dead components.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hybrid_aif.distributions.mixture as mixture_module
from hybrid_aif.distributions import MixtureGaussian


def _largest_intermediate(closed_jaxpr) -> int:
    """Element count of the largest value any equation (nested programs included) produces."""
    biggest = 0

    def walk(jaxpr):
        nonlocal biggest
        for eqn in jaxpr.eqns:
            for v in eqn.outvars:
                shape = getattr(v.aval, "shape", ())
                biggest = max(biggest, int(np.prod(shape, dtype=np.int64)))
            for p in eqn.params.values():
                for sub in p if isinstance(p, (tuple, list)) else (p,):
                    if hasattr(sub, "jaxpr") and hasattr(sub.jaxpr, "eqns"):
                        walk(sub.jaxpr)
                    elif hasattr(sub, "eqns"):
                        walk(sub)

    walk(closed_jaxpr.jaxpr)
    return biggest


def _spec(batch, n, d):
    f32 = jnp.float32
    return (
        jax.ShapeDtypeStruct(batch + (n,), f32),
        jax.ShapeDtypeStruct(batch + (n, d), f32),
        jax.ShapeDtypeStruct(batch + (n, d, d), f32),
    )


def _reducer(kind, k, num_modes):
    def f(lw, mu, chols):
        mix = MixtureGaussian(log_weights=lw, means=mu, chols=chols)
        out = mix.reduce(k) if kind == "reduce" else mix.reduce_mode_aligned(k, num_modes)
        return out.log_weights, out.means, out.chols

    return f


@pytest.mark.parametrize(
    "kind,batch,n,d,k,num_modes",
    [
        # one merge of 512 components: all pairs' covariances are 268 MB of float32
        ("reduce", (), 512, 16, 32, 1),
        # 16 groups of 64 per mixture, 4 mixtures: all pairs' covariances are 1 GB of float32
        ("aligned", (4,), 1024, 32, 64, 16),
    ],
)
def test_no_intermediate_holds_every_pair_covariance(kind, batch, n, d, k, num_modes):
    jaxpr = jax.make_jaxpr(_reducer(kind, k, num_modes))(*_spec(batch, n, d))
    per_in = n // num_modes
    every_pair = int(np.prod(batch, dtype=np.int64)) * num_modes * per_in * per_in * d * d
    largest = _largest_intermediate(jaxpr)
    # one block per mixture holds at most the budget's worth of float32 covariances
    per_mixture = mixture_module._PAIR_COST_BUDGET // 4
    assert largest < every_pair
    assert largest <= int(np.prod(batch, dtype=np.int64)) * per_mixture


def test_compiled_temporaries_stay_near_the_budget():
    n, d = 512, 16
    compiled = jax.jit(_reducer("reduce", 32, 1)).lower(*_spec((), n, d)).compile()
    temp = compiled.memory_analysis().temp_size_in_bytes
    every_pair_bytes = n * n * d * d * 4
    assert temp < every_pair_bytes // 2
    assert temp < 2 * mixture_module._PAIR_COST_BUDGET


# (kind, n, d, k, num_modes, batch, dead, aux)
_CASES = [
    ("reduce", 8, 2, 3, 1, (), 0, False),
    ("reduce", 13, 3, 4, 1, (), 0, True),
    ("reduce", 12, 3, 4, 1, (), 3, False),
    ("reduce", 12, 2, 5, 1, (3,), 2, True),
    ("reduce", 16, 4, 6, 1, (2, 2), 0, False),
    ("reduce", 10, 1, 3, 1, (), 10, False),
    ("aligned", 12, 2, 6, 3, (), 0, False),
    ("aligned", 20, 3, 8, 4, (), 4, True),
    ("aligned", 18, 2, 4, 2, (3,), 2, False),
    ("aligned", 24, 3, 6, 3, (2,), 0, True),
]


def _outputs(case, dtype, seed=0):
    kind, n, d, k, num_modes, batch, dead, use_aux = case
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(seed), 4)
    lw = jax.random.normal(k1, batch + (n,), dtype)
    if dead:
        lw = lw.at[..., jnp.arange(dead) * (n // dead) % n].set(-jnp.inf)
    mu = 2.0 * jax.random.normal(k2, batch + (n, d), dtype)
    a = 0.4 * jax.random.normal(k3, batch + (n, d, d), dtype)
    chols = jnp.linalg.cholesky(a @ jnp.swapaxes(a, -1, -2) + 0.3 * jnp.eye(d, dtype=dtype))
    side = {"t": jax.random.normal(k4, batch + (n, 2), dtype)}

    def f(mu, chols):
        mix = MixtureGaussian(log_weights=lw, means=mu, chols=chols)
        ax = side if use_aux else None
        out = (
            mix.reduce(k, aux=ax)
            if kind == "reduce"
            else mix.reduce_mode_aligned(k, num_modes, aux=ax)
        )
        if use_aux:
            out, out_aux = out
            return out.log_weights, out.means, out.chols, out_aux["t"]
        return out.log_weights, out.means, out.chols

    def scalar(mu, chols):
        out = f(mu, chols)
        w = jnp.where(jnp.isfinite(out[0]), jnp.exp(out[0]), 0.0)
        return jnp.einsum("...k,...kd->", w, out[1]) + jnp.einsum("...k,...kij->", w, out[2])

    values = jax.jit(f)(mu, chols)
    grads = jax.jit(jax.grad(scalar, argnums=(0, 1)))(mu, chols)
    return [np.asarray(x) for x in (*values, *grads)]


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("case", _CASES)
def test_blocked_costs_are_bitwise_the_whole_matrix(monkeypatch, case, x64):
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        monkeypatch.setattr(mixture_module, "_PAIR_COST_BUDGET", 10**12)
        whole = _outputs(case, dtype)
        # one source component per block, and a few per block (a remainder block for some n)
        for budget in (1, 300, 2000):
            monkeypatch.setattr(mixture_module, "_PAIR_COST_BUDGET", budget)
            blocked = _outputs(case, dtype)
            for want, got in zip(whole, blocked, strict=True):
                assert want.dtype == got.dtype and want.shape == got.shape
                np.testing.assert_array_equal(want.view(np.uint8), got.view(np.uint8))
