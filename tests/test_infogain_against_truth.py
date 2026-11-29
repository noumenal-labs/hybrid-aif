"""The information-gain interval against the true gain, where the truth can be computed.

Two measurements of the pair-of-bounds estimator (an interval ``[lower, upper]`` around a
mutual information that has no closed form):

- a Gaussian emission over two categorical parents (:func:`gaussian_emission`), its gain
  about both parents and about the first alone, against a Monte Carlo estimate;
- the gain term of the switching filter's plan, policy by policy, against a quadrature of the
  one-dimensional predictive mixture, and the ranking of the policies by expected free energy
  that the interval's midpoint gives against the ranking under the true gain.
"""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

from hybrid_aif.distributions import Categorical
from hybrid_aif.factors import gaussian_emission
from hybrid_aif.objectives import total
from hybrid_aif.objectives.continuous import emission_info_gain

_EXAMPLES = Path(__file__).parent.parent / "examples"

Q1 = np.array([0.5, 0.3, 0.2])
Q2 = np.array([0.4, 0.3, 0.2, 0.1])
DIMS = (1, 2, 4)
SEPARATIONS = (0.3, 1.0, 3.0)  # scale of the component means, against noise of about 0.7
SELECTIONS = ((True, True), (True, False))  # the parents the gain is about
SAMPLES = 100_000

#: Largest distance of an interval's midpoint from the Monte Carlo gain over the eighteen
#: cases (measured: 0.149 nats, at four dimensions and unit separation, both parents selected).
MIDPOINT_PIN = 0.17


def _emission_cases() -> dict[tuple[int, float], tuple[np.ndarray, np.ndarray]]:
    """Component means ``(3, 4, d)`` and noise Cholesky factors ``(3, 4, d, d)`` per
    (dimension, separation), drawn in one stream."""
    rng = np.random.default_rng(1)
    cases = {}
    for d in DIMS:
        for sep in SEPARATIONS:
            mus = sep * rng.standard_normal((3, 4, d))
            a = 0.3 * rng.standard_normal((3, 4, d, d))
            chols = np.linalg.cholesky(a @ np.swapaxes(a, -1, -2) + 0.5 * np.eye(d))
            cases[d, sep] = (mus, chols)
    return cases


def _monte_carlo_gain(mus, chols, selected, n=SAMPLES, seed=0) -> tuple[float, float]:
    """``E[log p(y | selected parents) - log p(y)]`` over ``n`` joint draws of the parents and
    the emission, with its standard error."""
    rng = np.random.default_rng(seed)
    d = mus.shape[-1]
    s1 = rng.choice(len(Q1), n, p=Q1)
    s2 = rng.choice(len(Q2), n, p=Q2)
    y = mus[s1, s2] + np.einsum("nij,nj->ni", chols[s1, s2], rng.standard_normal((n, d)))
    #  log N(y_n; component (a, b)) for every draw and component
    z = np.einsum("abij,nabj->nabi", np.linalg.inv(chols), y[:, None, None, :] - mus[None])
    logdet = np.log(np.diagonal(chols, axis1=-2, axis2=-1)).sum(-1)
    component = -0.5 * np.sum(z**2, -1) - logdet[None] - 0.5 * d * np.log(2 * np.pi)
    log_py = logsumexp(component + np.log(np.outer(Q1, Q2))[None], axis=(1, 2))
    if selected == (True, True):
        log_cond = component[np.arange(n), s1, s2]
    else:  # the second parent marginalised at its belief
        log_cond = logsumexp(component[np.arange(n), s1] + np.log(Q2)[None], axis=1)
    v = log_cond - log_py
    return float(v.mean()), float(v.std() / np.sqrt(n))


@pytest.mark.parametrize("selected", SELECTIONS)
@pytest.mark.parametrize("sep", SEPARATIONS)
@pytest.mark.parametrize("d", DIMS)
def test_a_gaussian_emission_gain_interval_holds_the_monte_carlo_gain(d, sep, selected):
    """The Monte Carlo gain lies inside the interval (within 3 standard errors), and the
    midpoint's distance from it stays within its pin."""
    mus, chols = _emission_cases()[d, sep]
    model = gaussian_emission(jnp.asarray(mus, jnp.float32), jnp.asarray(chols, jnp.float32))
    parents = tuple(Categorical(logits=jnp.log(jnp.asarray(q, jnp.float32))) for q in (Q1, Q2))
    leaf = emission_info_gain((model,), (parents,), ("y",), selected=(selected,))["infogain"]["y"]
    lower, upper = float(leaf.lower), float(leaf.upper)
    truth, se = _monte_carlo_gain(mus, chols, selected)
    assert lower - 3 * se <= truth <= upper + 3 * se, (lower, upper, truth, se)
    assert abs(0.5 * (lower + upper) - truth) < MIDPOINT_PIN


def _mixture_entropy(weights, means, sds, points=100_001) -> float:
    """Differential entropy of a one-dimensional Gaussian mixture, by quadrature on a grid ten
    standard deviations past its outermost components."""
    w, mu, sd = (np.asarray(a, np.float64) for a in (weights, means, sds))
    grid = np.linspace((mu - 10 * sd).min(), (mu + 10 * sd).max(), points)
    z = (grid[None] - mu[:, None]) / sd[:, None]
    density = np.sum(w[:, None] * np.exp(-0.5 * z**2) / (sd[:, None] * np.sqrt(2 * np.pi)), 0)
    return float(-np.sum(density * np.log(density + 1e-300)) * (grid[1] - grid[0]))


def _switching_filter():
    spec = importlib.util.spec_from_file_location(
        "switching_filter", _EXAMPLES / "switching_filter.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_quadrature_gives_one_gaussians_entropy():
    exact = 0.5 * (1 + np.log(2 * np.pi)) + np.log(0.7)
    assert abs(_mixture_entropy([1.0], [0.0], [0.7]) - exact) < 1e-9


def test_on_the_switching_filter_the_midpoint_ranks_the_policies_as_the_true_gain_does():
    """Over the 27 three-step policies of the switching filter's epistemic agent (eight mixture
    components): the true gain of the reading about the position (``H[y] - H[y | x]``, the
    predictive mixture's entropy by quadrature, summed over the plan) lies in every policy's
    interval, the midpoint is within 0.12 nats of it (measured: 0.115), and the expected free
    energy at the midpoint orders the policies as the expected free energy under the true gain
    does. The ordering is a measurement of this one model, not a property of the estimator."""
    example = _switching_filter()
    system, params = example.make_agent(epistemic=True, k=8)
    policies = system.policies(params)
    start = system.initial_priors(params)
    tree = jax.jit(lambda p: system.score_policies(p, system.initial_priors(p), policies))(params)
    gain = tree["infogain"]["y"]
    noise_sd = float(example.OBS_R_CHOL[0, 0])
    h_given_x = 0.5 * (1 + np.log(2 * np.pi)) + np.log(noise_sd)
    truth = np.zeros(len(policies))
    for i in range(len(policies)):
        for beliefs in system.predict_beliefs(params, start, policies[i]):
            x = beliefs["x"]
            w = np.asarray(jax.nn.softmax(x.log_weights), np.float64)
            mu = np.asarray(x.means, np.float64)[:, 0]
            sd = np.sqrt(np.asarray(x.components.cov, np.float64)[:, 0, 0] + noise_sd**2)
            live = w > 0
            truth[i] += _mixture_entropy(w[live], mu[live], sd[live]) - h_given_x
    lower, upper, mid = (np.asarray(a, np.float64) for a in (gain.lower, gain.upper, gain.midpoint))
    assert len(policies) == 27
    assert np.all(lower - 1e-5 <= truth) and np.all(truth <= upper + 1e-5)
    assert np.max(np.abs(mid - truth)) < 0.12
    g_mid = np.asarray(total(tree).midpoint, np.float64)
    g_true = g_mid + (mid - truth)  # the gain enters G negatively: a smaller gain, a larger G
    np.testing.assert_array_equal(np.argsort(g_mid), np.argsort(g_true))
