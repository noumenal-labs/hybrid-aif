# Changelog

Releases before 0.18.0 predate this repository. Their dates and summaries are
recorded here. An entry says what to change when upgrading, where there is
anything. What the library can do now is in `docs/capabilities.md`, and the
decisions behind it are in `docs/design/`.

## 0.28.0 (2026-12-10)

Fixes and settings from a consumer's upgrade from 0.9 to 0.27: per-factor mixture settings, a
tighter information-gain interval, a cheaper eager call, and `build` taking a `Description`.

- `mixture_k`, `mixture_schedule` and `mixture_surplus` each take one value or a mapping by
  state factor name. A `mixture_k` mapping names every mixture-carried state factor; a schedule
  or surplus mapping may leave factors out, which take `"runnalls"` and 0. `merge` no longer
  refuses components whose settings differ: the composite keeps one value where they agree and
  a mapping otherwise. `describe` refuses settings that differ across factors (description
  format 0.3 has one value for each).
- An eager face converts its params to the internal form once per call, where every internal
  reader converted them again (71 times in one decision of a one-factor model): an eager
  `infer_states` and `act` on that model take 13.5 ms where they took 19.5 ms. Results are
  unchanged.
- The warning for a face called eagerly more than ten times on one System is
  `hybrid_aif.debug.EagerCallWarning`, a subclass of `RetraceWarning`, and is reported at the
  caller's line (it was reported at a line inside equinox). Nothing was traced again when it
  fires: it says the calls are not compiled.
- A linear-Gaussian modality's information gain about a mixture-carried factor, where an
  unselected parent of the modality is one of the factor's own discrete parents, has a narrower
  interval: exact where the noise is the same at every level of that parent (it was
  `[−H(q(parent)), 0]` around a true zero, so its midpoint charged every policy), and the
  interval of the independent case where the components do not depend on the parent. Planner
  scores change for such models. The record is `docs/design/per-variable-infogain.md`
  (addendum of 2026-12-10).
- `build` takes what `describe` returns: `build(describe(system, params))` builds the
  document with its arrays.

Upgrading: planner scores change for a linear-Gaussian modality with an unselected parent among
the read factor's own discrete parents, toward the true gain. Code that catches
`RetraceWarning` still catches the eager-call warning.

Outstanding:

- The divergence between two Gaussian mixtures (`MixtureGaussian.kl_to`, read by risk terms
  whose belief and target are both mixtures) bounds the cross-entropy and the entropy apart, so
  its interval is `[0, 0.2 to 0.4]` nats for two equal three-component mixtures and its midpoint
  is positive there. A second upper end that gives exactly 0 (the variational bound of Hershey
  and Olsen, 2007) was built and measured and is left out: the risk term's ends would no longer
  be those of cross-entropy less entropy, and it adds four alternating updates over the pairs
  of components (a gradient about 1.3 times the time).
- A linear-Gaussian gain's lower end can still be below zero where its interval is loose. It is
  not cut at zero: the cut moves the midpoint away from the truth
  (`docs/design/per-variable-infogain.md`, addendum of 2026-12-10).
- Description format 0.3 holds one `mixture_k` and one `mixture_schedule` for a document:
  `mixture_surplus` and settings that differ by state factor have no document form, and wait
  for the next format version.
- With exactly one component per configuration of a mixture factor's discrete parents, results
  are far from their large-budget values in this release and in 0.26.0 alike (the note added
  to 0.27.0 below). No warning is raised for such a budget.
- Each model built in one process keeps about 0.2 GB of compiled programs after it is dropped
  (0.17 GB on 0.26.0), until `jax.clear_caches()`. Compile time and peak memory per model have
  not been worked on.

## 0.27.0 (2026-12-05)

Joint posterior over a mode-aligned mixture factor and its discrete parents. A mixture factor
whose transition is selected by categorical state factors (its discrete parents), under
`mixture_schedule="mode_aligned"`, has one joint posterior over its components, the
configuration of those parents and its state. It was a mixture over the state beside a
separate belief for each parent. Inference, prediction, planning and learning all read the
joint. The record is `docs/design/mixture-filtering.md` (D3 and the notes from 2026-11-28 on).

- `ModeMixtureGaussian` is the belief of such a factor: `q(z) q(c | z) q(x | z)` over a
  component index `z`, the joint configuration `c` of the discrete parents and the state `x`.
  The table `q(c | z)` is stored (`mode_log_probs`), where before it was implied by a
  component's position in equal banks, one per configuration. `posteriors` and
  `initial_priors` return it; it is a `MixtureGaussian`, and `.mixture` is the plain mixture
  with the table summed out. `hybrid_aif.inference` exports `mode_joint_log_probs`,
  `mode_marginals` and `configuration_moments` to read it.
- Inference conditions on the joint. A switching modality (one whose observation model is
  selected by discrete state factors) scores a component only under the configurations its
  table allows, where it scored every configuration against every component: in a test case a
  terrain posterior of [0.57, 0.43] becomes the exact [0.0003, 0.9997]. A discrete factor that
  selects the modality's model but not the factor's transition joins the table for the tick,
  so later evidence reaches it, and at the end of the tick every parent's belief is the
  joint's marginal.
- A mixture factor whose transition has no discrete parents, observed by switching modalities
  whose models are selected by another factor's discrete parents, is represented jointly with
  those parents for the tick, through any number of switching modalities and later evidence on
  either factor, and is a plain mixture again at the tick's end. Where the factors and the
  discrete factors they exchange messages with form a tree and nothing is merged, the
  posteriors and the free energy are the exact joint's (checked against enumeration).
- Prediction keeps the joint: a component grows into each new configuration at the parents'
  transition read from its own configuration, where every component took the predicted
  marginal. The planner's predictive of a switching modality, its entropies, utility and state
  information gain weigh the same pairs.
- A learnable tabular modality that reads two or more discrete parents of one such factor takes
  its counts from their joint (was the product of their marginals).
  `ConditionalDirichlet.stats` accepts one array over the parent axes in place of one belief
  per parent.
- `mixture_k` need not be a multiple of the number of parent configurations, and may be smaller
  than it.
- `System.mixture_surplus` (default 0) gives the reduction that many extra slots per
  configuration before it merges across configurations. Systems that are merged must declare
  one value. `describe` refuses a System with a nonzero surplus, or with a prior laid out in
  banks: description format 0.3 has no place for either.
- `InferenceDetail.folded_mass` reports mass the switching update had to fold because a belief
  claimed a layout it did not have; zero for a correct belief.
- On a loop of such factors sharing discrete parents, the messages exchanged at the end of the
  tick are sum-product, and their normalisers now enter the reported free energy: it is the
  Bethe value once the `num_iters` rounds have converged. The docstrings of
  `InferenceDetail.free_energy` and `Replay.log_evidence` no longer call the value a lower
  bound everywhere: it is exact where every update is exact, a bound where only the
  mean-field sweep is approximate and nothing is conditioned after it, and otherwise an
  estimate that can lie on either side. `docs/design/message-passing.md` records the
  measurements and the decisions open on the tick's message passing.
- The mixture reduction builds its first pair costs in blocks of about 8 MB per mixture, where
  one broadcast computed a covariance per pair of components (about 17 GB at 64 components in
  each of 64 configurations, dimension 16, a batch of 64). Values and gradients are bitwise
  unchanged.

Costs and limits. The table of such a factor, and of a factor observed through its parents, has
one entry per component for every combination of levels of the distinct discrete parents read
in a tick, with no limit. Factors joined in a loop are approximate. A reduction that merges
components is approximate as before.

Upgrading: results change for a `mode_aligned` mixture factor whose transition has discrete
parents, and for a mixture factor observed through such parents, toward the exact joint; other
models are unchanged. (Added 2026-12-10: with exactly one component per configuration of the
discrete parents a result can be further from its large-budget value than it was. In a
consumer's model with three configurations, 0.26.0 and 0.27.0 agree at budgets 6 to 24 (an
estimate of 9.85 mm); at `mixture_k=3` 0.26.0 gave 9.95 mm and 0.27.0 gives 10.14 mm. One more
component (`mixture_k=4`, or `mixture_surplus=1`) gives 9.86 mm. That budget is far from
converged in both releases: on the one update where they differ, their errors against the
large-budget posterior are 0.62 mm and 0.71 mm, in different directions, and with a single
switching Gaussian modality in the update they are equal.)
A prior for such a factor supplied as a plain mixture or a Gaussian is
now independent of the parents (a mixture whose component count was a multiple of the
configurations was read as laid out in banks, and a Gaussian was put in the first bank): for a
prior in banks pass `ModeMixtureGaussian.from_banks(prior, parent_sizes)`. Code that needs a
plain `MixtureGaussian` from a posterior takes `.mixture`. `objectives.hybrid.validate_structure`
no longer takes `mixture_schedule`.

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

### Changes of behaviour in earlier releases that raise no error

A declaration written for an earlier release builds without a message and can decide
differently after these:

- **0.10.0, a partial `epistemic` selection.** A modality's information gain is its
  information about the selected variables among its parents, with the unselected parents
  averaged under the current belief. It was the modality's whole gain. `epistemic=True` is
  unchanged. A consumer selecting a modality's continuous parent and not its two discrete
  ones saw one query where there were five, since what an answer says about the unselected
  parents no longer counts. For the earlier
  value select the modality itself, or every parent of it. The record is
  `docs/design/per-variable-infogain.md` (V9).
- **0.15.0, `epistemic` naming a Gaussian- or mixture-carried state factor.** It selects
  information gain only: what the factor's modalities tell about it. The drive toward low
  predicted uncertainty, the leaf `−H[q(x)]` such a selection also mounted, is the separate
  term `terms=("uncertainty:<factor>",)`. Without it a planner can prefer an action that
  widens the belief, because the next observation then tells more. A factor no modality
  observes raises when `epistemic` names it. The record is the same note (V11, decision 4).
