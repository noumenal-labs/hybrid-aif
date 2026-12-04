"""Inference algorithms over distribution objects.

Discrete mean-field FPI; linear-Gaussian conditioning and mixture rollouts.
"""

from hybrid_aif.inference.detail import InferenceDetail
from hybrid_aif.inference.discrete import fpi
from hybrid_aif.inference.linear_gaussian import DiagonalNoise, condition, predict
from hybrid_aif.inference.mixture_filter import condition_mixture
from hybrid_aif.inference.mixture_rollout import propagate, rollout_gpb1, rollout_reduced
from hybrid_aif.inference.mode_mixture import (
    configuration_moments,
    mode_joint_log_probs,
    mode_marginals,
)

__all__ = [
    "DiagonalNoise",
    "InferenceDetail",
    "condition",
    "condition_mixture",
    "configuration_moments",
    "fpi",
    "mode_joint_log_probs",
    "mode_marginals",
    "predict",
    "propagate",
    "rollout_gpb1",
    "rollout_reduced",
]
