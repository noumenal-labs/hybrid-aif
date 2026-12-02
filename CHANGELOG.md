# Changelog

Releases before 0.18.0 predate this repository. Their dates and summaries are
recorded here. An entry says what to change when upgrading, where there is
anything. What the library can do now is in `docs/capabilities.md`, and the
decisions behind it are in `docs/design/`.

## 0.26.0 (2026-12-02)

- jax 0.12.1 is the oldest supported version (was 0.11; the requirement is `jax>=0.12.1,<0.13`).
  The CPU backend of jaxlib 0.11 and 0.12.0 fuses groups of array operations (its YNNPACK
  fusion), and some fused groups compute a wrong result under `jit`: a finite, plausible
  number, or NaN. Eager execution is correct. The case we met is jax issue 41414, a contraction
  (a matrix product, an `einsum`) with a broadcast operand next to a reduction (a sum, a max);
  `vmap` makes such broadcasts without the code saying so. Which array shapes go wrong depends
  on the processor: under jax 0.11.2 the factorised planner's compiled plan held NaN on an AMD
  EPYC 7763 and was correct on the other processors we ran it on, while the issue's own
  three-line program is wrong on Apple Silicon too. jaxlib 0.12.1 fixes it.
- The factorised planner averages a table over the other node's marginal by one contraction
  (was a product then a sum, the form the fault above met). Every other sum of a
  product along an axis is a contraction too (the entropies and KL divergences, a mixture's
  mean and covariance, the expected utility and the novelty terms, the tree planner's values);
  results move within float32 rounding.
- A type checker reads the keywords of a `System(...)` call (every one was reported as no
  parameter) and of a `SystemParams(...)` call (any keyword was accepted). A `SystemParams`
  call with an unknown keyword or a missing argument raises Python's own `TypeError`.
- The tests run on Linux x86-64 as on macOS arm64, under Python 3.12 and 3.13.

Upgrading: install jax 0.12.1 or later. Results change within float32 rounding (up to 2e-7
absolute in the values the tests record); a gradient plan can amplify that to a few parts in
ten thousand. Other fusion faults are reported upstream (jax issues 41335 and 42549, xla
issues 49836 and 49837): where a compiled result is in doubt, setting
`XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type=` before the first jax computation of the
process switches the fusion off, and a result that changes with it points at the backend.

## 0.25.0 (2026-12-01)

Fixes and hardening from Daniel Ari Friedman (docxology on GitHub): his pull requests 5, 7, 9,
11, 12 and 13, and the issues he raised (2, 3 and 4).

- Python 3.12 is the oldest supported version (was 3.11), and the tests pass on 3.13. The
  package ships a `py.typed` marker, so a type checker reads its annotations.
- `TruncatedGaussian` refuses concrete bounds with `low >= high` in any dimension; such a box
  has no density, and its entropy, log-density and KL were non-finite without a message. It
  has a `chol` property, finite (with a finite gradient) for a box so narrow that its variance
  is 0, where planning with such a belief on a control node gave NaN.
- The gradient planner's Laplace posterior refuses a curvature too ill-conditioned for its
  inverse to factor in the model's dtype (from a condition number of about 3e7 in float32),
  with the condition number in the message. It held NaN.
- `register_transition(name, cls, replace=True)` replaces a registered class, for a module
  that is reloaded. `parent_ndims` that is not an integer is refused with a sentence, by the
  tabular families and `ConditionalGaussian`.
- `description.save` writes strict JSON: an inline number that is not finite is the string
  `"-inf"`, `"inf"` or `"nan"`, where Python's bare `-Infinity` stood (which other parsers
  refuse). `load` reads both, and earlier versions read the strings, so the format stays 0.3.
  Documents are read and written as UTF-8 on every platform. `python -m
  hybrid_aif.description --write-schema` runs.
- Datasets: an HDF5 file or folder with no episode reads as an empty dataset; a
  `FolderWriter` in `overwrite` mode removes its own index and episode files, not the folder;
  the readers and `ReaderDataset` are context managers.
- The store behind `RetraceWarning` holds at most the last 256 traces, so a compiled System
  can be garbage-collected; a System traced again after its entry was dropped gets no warning
  for that trace.

Upgrading: use Python 3.12 or later. Give a `TruncatedGaussian` dimension some width where it
had none (a narrow box pins a value). Code that tolerated a NaN Laplace posterior now gets a
`ValueError` (eagerly) or a runtime error (under `jit`).

## 0.24.2 (2026-11-28)

`env_step`'s error messages and docstring call an entry of a level action a position. They
called it a factor, which misnamed it for an environment whose action holds one level per
action node.

## 0.24.1 (2026-11-28)

`emit` realises a Gaussian emission over categorical parents alone (`gaussian_emission`) by
`mode` and `stats`; it raised `ZeroDivisionError`, and only `sample` worked.

## 0.24.0 (2026-11-28)

No level of a control node stands for an action that was not taken.

- `Env.null_action()` is renamed `action_template()`; it gives an action's form and its
  entries carry no meaning.
- `env.reset` and `System.sample_initial` return `None` for an observation that reads an
  action node, where they drew one at level 0. `infer_states` and `learn` read `None` as an
  absent modality; `System.compiled()` keeps the first tick in the later ticks' program.
- `env_step` refuses an action position that no in-port fills, where it set level 0.

Upgrading: rename `null_action` (calls and overrides). In a loop you jit yourself over a
model with such an observation, pass an array of its form and `present={modality: flag}`
every tick. Give a black box an in-port for every action position that takes an action.

## Earlier releases

| version | date | summary |
|---|---|---|
| 0.23.1 | 2026-11-28 | `run` with `plan()` works again on a model with a modality over an action node (refused since 0.22.0); under `run` such a modality is absent in the first round, where it was drawn at level 0 |
| 0.23.0 | 2026-11-27 | Float precision follows the model: the package computes in the dtype of the arrays it is given, using the wider dtype for mixed models, and casts nothing to 32-bit on its own, so a 64-bit model runs in 64-bit under JAX's 64-bit mode (with that mode off, results are as in 0.22.0 except that a custom step's half-precision carry stays 32-bit); `cast` and `SystemParams.cast` move a model, or one part of it, to float32 or float64; a neural network computes in the dtype of its weights (its `dtype` property), with `dtype=` on the network constructors for the dtype the weights are drawn in; `run` settles the dtype of each value it carries before its loop |
| 0.22.0 | 2026-11-21 | `run` takes `batch=` (replicas by one program, per-replica keys, params and seeds, `record=` and `chunk=`, passes, spread over the devices), grouped leaves (a tuple key in `steps`, their partners' ports paired), one compiled round under `lax.scan` from the reset with `Trajectory.faults` and `.timing`, async under a batch, `rollout` retired; the `factorised` planner (one policy posterior per control node by mean-field sweeps, each node a prefix tree); the survey demo's second version on the project page, two rovers reading one field under a scheduler with a charge option per sunny region |
| 0.21.0 | 2026-11-16 | Switching nonlinear dynamics (a `NonlinearGaussianTransition` over discrete state parents, carried as a mixture), parameters learned within a plan (`plan_learning`: working Dirichlet counts along the rollout on both planning paths), and learnable process noise (`noise_prior` on both Gaussian transitions, a noise as a parameter variable shared by `R` and `Q`) |
| 0.20.0 | 2026-11-15 | One engine for composed Systems (`couple`, `merge` and `run` over a closed System), nodes named by kind, a neural likelihood's update in state space, state- and control-dependent transition noise, the API reference; upgrading: `factors=` is `states=` on `GenerativeEnv.step` and `step_actuated`, `factor=` is `state=` on `System.grow` and `reduce`, an `Env` defines `num_states` (was `num_factors`), `R_chol=` is `noise=` on the conditioning functions, `Conditioner.R_chol_at` is `noise_at`, `subsystem_factors` is `subsystem_states`, and the composition forms of 0.19.0 (`couple`, `run`, the step functions) map as `docs/design/couple-and-run.md` section 7.1 lists |
| 0.19.0 | 2026-11-04 | Recognition beside analytic factors, a neural likelihood inverted by linearisation, a levelled noise map, more of `merge` and `subsystem`, and a slow-tier mind that holds its action for an option's duration |
| 0.18.1 | 2026-10-31 | Two planner tests tolerate the rounding of a jax point release |
| 0.18.0 | 2026-10-22 | Planning improvements, including a planner for mixed control spaces |
| 0.17.0 | 2026-10-21 | A shared innovation noise across modes, fused leaves over a dimension selection, and the posterior chain with noise maps at 0.14.0 speed |
| 0.16.0 | 2026-10-21 | A modality over an action node in planning, presence per level of a control node, and a faster evaluation of the linear-Gaussian epistemic leaves |
| 0.15.0 | 2026-10-20 | Closed-loop scoring, per-decomposition epistemic leaves, conditional per-step targets, rounds of different durations |
| 0.14.0 | 2026-10-18 | Growing-mixture structure learning, `System.carry`, MNIW novelty, selectable dimensions, custom nonlinear Gaussian transitions |
| 0.13.0 | 2026-10-15 | Planning that expects to observe; the description length |
| 0.12.0 | 2026-10-13 | One namespace of nodes and modalities |
| 0.11.0 | 2026-10-05 | One control read by several factors |
| 0.10.0 | 2026-10-02 | Selection-relative information gain |
| 0.9.0 | 2026-09-22 | Two belief rollouts; the tier split done properly |
| 0.8.0 | 2026-09-20 | Describe, replay, constrain |
| 0.7.0 | 2026-08-28 | Scoring slot, `terms=`, policy prior, `Interval.derived`, habit planner, five amortized rows; reference tier; composition subpackage |
| 0.6.0 | 2026-08-18 | Continuous observation preferences: `obs_targets` on linear-Gaussian modalities, exact for Gaussian targets, with per-mode banks for switching models |
| 0.5.0 | 2026-08-18 | Nesting: one type, one builder, one view, one driver protocol with three tick modes |
| 0.4.0 | 2026-08-03 | Per-variable epistemic API: unified selector, wildcards, observation variables, the `infogain` term, the estimator registry |
| 0.3.0 | 2026-07-27 | Parameter learning through the faces |
| 0.2.0 | 2026-07-27 | The hybrid `System` milestone |
| 0.1.0 | 2026-07-21 | First milestone |
