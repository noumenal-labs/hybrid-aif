"""Comparison with a recording kept under ``tests/data``."""

import numpy as np


def assert_as_recorded(got, want, err_msg=""):
    """``got`` is the recording ``want``: integers and flags exactly, floats to float32 rounding
    (``rtol`` 1e-5, ``atol`` 1e-6), since a recording holds the rounding of the jax release and
    the machine that made it (measured between jax 0.11.2 and 0.12.1: up to 1.9e-7 absolute)."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, err_msg
    if want.dtype.kind == "f":
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6, err_msg=err_msg)
    else:
        np.testing.assert_array_equal(got, want, err_msg=err_msg)
