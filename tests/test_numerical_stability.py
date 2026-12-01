"""Regression tests for narrow-box control roots and ill-conditioned Laplace posteriors."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hybrid_aif.distributions import Gaussian, TruncatedGaussian
from hybrid_aif.planning.gradient import _laplace


def test_truncated_gaussian_chol_is_finite_on_zero_variance_narrow_box():
    tg = TruncatedGaussian(
        loc=jnp.array([0.0, 0.1], dtype=jnp.float32),
        scale=jnp.array([1e-10, 1.0], dtype=jnp.float32),
        low=jnp.array([-1e-20, -1.0], dtype=jnp.float32),
        high=jnp.array([1e-20, 1.0], dtype=jnp.float32),
    )
    root = tg.chol
    assert jnp.all(jnp.isfinite(root))
    np.testing.assert_allclose(root @ root.T, tg.cov, rtol=1e-6, atol=1e-12)

    grad_fn = jax.grad(
        lambda scale0: jnp.sum(
            TruncatedGaussian(
                loc=jnp.array([0.0, 0.1], dtype=jnp.float32),
                scale=jnp.stack([scale0, jnp.array(1.0, dtype=jnp.float32)]),
                low=jnp.array([-1e-20, -1.0], dtype=jnp.float32),
                high=jnp.array([1e-20, 1.0], dtype=jnp.float32),
            ).chol
        )
    )
    assert jnp.isfinite(grad_fn(jnp.array(1e-10, dtype=jnp.float32)))


def test_laplace_posterior_avoids_nan_on_ill_conditioned_spd_float32_hessian():
    theta = 0.7
    q = jnp.array(
        [[jnp.cos(theta), -jnp.sin(theta)], [jnp.sin(theta), jnp.cos(theta)]],
        dtype=jnp.float32,
    )
    hess = q @ jnp.diag(jnp.array([2e7, 1.0], dtype=jnp.float32)) @ q.T
    hess = 0.5 * (hess + hess.T)
    assert float(jnp.min(jnp.linalg.eigvalsh(hess))) > 0.0

    post = _laplace(lambda x: 0.5 * (x @ hess @ x), jnp.zeros((2,), dtype=jnp.float32), gamma=1.0)
    assert isinstance(post, Gaussian)
    assert jnp.all(jnp.isfinite(post.chol))
    assert jnp.all(jnp.diag(post.chol) > 0.0)


def test_a_float32_curvature_gives_a_finite_factor_or_is_refused_with_a_sentence():
    """Over condition numbers from 3e6 to 1e9 in float32, the Laplace posterior has a finite
    factor or is refused, eagerly and under a trace, as not positive definite or as too
    ill-conditioned for its dtype; it never holds NaN. Which of the two a curvature near the
    limit meets depends on the machine's rounding of its smallest eigenvalue, so the test asks
    only that some are refused."""
    theta = 0.7
    q = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    start = jnp.zeros((2,), dtype=jnp.float32)
    refusal = "not positive definite|too ill-conditioned for its dtype"
    refused = 0
    for exponent in np.arange(6.5, 9.01, 0.125):
        hess = jnp.asarray(q @ np.diag([10.0**exponent, 1.0]) @ q.T, dtype=jnp.float32)
        hess = 0.5 * (hess + hess.T)

        def score(x, hess=hess):
            return 0.5 * (x @ hess @ x)

        traced = jax.jit(lambda x, score=score: _laplace(score, x, 1.0).chol)
        try:
            chol = _laplace(score, start, gamma=1.0).chol
        except ValueError as error:
            assert re.search(refusal, str(error)), exponent
            assert re.search("smallest eigenvalue|condition number", str(error)), exponent
            refused += 1
            with pytest.raises(Exception, match=refusal):
                jax.block_until_ready(traced(start))
        else:
            assert jnp.all(jnp.isfinite(chol)), exponent
            assert jnp.all(jnp.isfinite(traced(start))), exponent
    assert refused
