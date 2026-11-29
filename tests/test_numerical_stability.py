"""Regression tests for narrow-box control roots."""

import jax
import jax.numpy as jnp
import numpy as np

from hybrid_aif.distributions import TruncatedGaussian
from hybrid_aif.objectives.hybrid import _control_root


def test_truncated_gaussian_control_root_is_finite_on_zero_variance_narrow_box():
    tg = TruncatedGaussian(
        loc=jnp.array([0.0, 0.1], dtype=jnp.float32),
        scale=jnp.array([1e-10, 1.0], dtype=jnp.float32),
        low=jnp.array([-1e-20, -1.0], dtype=jnp.float32),
        high=jnp.array([1e-20, 1.0], dtype=jnp.float32),
    )
    root = _control_root(tg)
    assert jnp.all(jnp.isfinite(root))
    np.testing.assert_allclose(root @ root.T, tg.cov, rtol=1e-6, atol=1e-12)

    grad_fn = jax.grad(
        lambda scale0: jnp.sum(
            _control_root(
                TruncatedGaussian(
                    loc=jnp.array([0.0, 0.1], dtype=jnp.float32),
                    scale=jnp.stack([scale0, jnp.array(1.0, dtype=jnp.float32)]),
                    low=jnp.array([-1e-20, -1.0], dtype=jnp.float32),
                    high=jnp.array([1e-20, 1.0], dtype=jnp.float32),
                )
            )
        )
    )
    assert jnp.isfinite(grad_fn(jnp.array(1e-10, dtype=jnp.float32)))
