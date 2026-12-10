# hybrid-aif capabilities

What the library can do, shipped only. Details: `project-brief.md` (architecture),
`design/*` (decisions). What each release changed, and what to change when upgrading to it:
`../CHANGELOG.md`.

## Declare

- One `System` type declares agents *and* environments (`as_env` flips
  the boundary). Typed node menu: Categorical / Gaussian /
  MixtureGaussian / conditional tabular families / linear-Gaussian
  observations & transitions (incl. per-mode switching banks) /
  **neural conditionals** (`MLPConditional`, role-free, frozen or
  learnable) / **neural state-space parts** (`MLPCategorical` factored
  codes, `Deterministic` carries, `PredictorHead` heads, `LearnedVector`
  initials) — roles come from slot placement, not class names. R-AIF's
  `tiny` RSSM is a declared System (`reference.raif.world.tiny_rssm`).
- Four parameter slots, each with structure on `System` and values on
  `SystemParams`: the three generative slots, **`recognition`**
  (amortized inference per variable, A11) and **`scoring`** (the
  parameters an objective row owns — critic, ensemble, a preference
  model — keyed by row name). Term rows are mounted by `terms=(...)`;
  `epistemic=` remains the spelling for the infogain rows.
- Preferences beyond pymdp's C: `obs_targets` — over a tabular
  modality's levels *or* over a **linear-Gaussian modality's continuous
  observation** (Gaussian/mixture density, switching modalities
  included: "prefer observing my pose at the committed site" is one
  designation) — per-step `state_targets`, terminal targets (any
  Distribution as target, covariance-as-tolerance), habit priors
  `policy_prior` (E), hierarchical conditional initial priors (`D_deps`) and
  **conditional terminal priors (`H_deps`)** — intended-state priors per
  arXiv:2312.07547, the hierarchy's target-emission mechanism (v0.5).
- **Per-step targets conditional on a control node or a state** (`design/step-durations.md` T5):
  a `state_targets` or `obs_targets` entry may be a `ConditionalCategorical` or a
  `ConditionalGaussian` whose parents `System(C_deps={"lane": ("u_option",)})` names by the
  targeted node, each a discrete control node or a categorical state factor. At each step of a
  plan the target is resolved under its parents (a control node's level selects its own
  distribution, a state parent averages under its belief) and scored as an unconditional target
  is; a fixed cost per option stays the control node's own `Categorical` target. A Gaussian
  target takes control parents, and on a modality also categorical state parents under
  `decomposition="utility_infogain"`: the average over the parents' predictive beliefs of the
  expected log-density under each level's Gaussian, each level taken relative to its own peak
  (`design/terrain-field.md`); the risk form of that target and a Gaussian state target with a
  state parent are refused. A Gaussian observation target may carry a diagonal standard
  deviation (`chol` with the shape of `loc`), scored over a neural or diagonal-noise modality
  with no pixel-by-pixel array, so a preference over an image is affordable.
- **Rounds of different durations** (`design/step-durations.md` T1, T3, T4, T8):
  `SystemParams.durations`, `{"u_option": [300.0, 40.0]}`, gives a round a length per level of
  one discrete control node, in the unit the preferences are per. The objective never reads a
  duration; `System.elapsed(action, params)` returns the realised action's duration for an outer
  loop's clock, and `run` holds a node that declares durations for its option (Compose, below).
  The
  `hybrid_aif.durations` module writes what a long step needs: `compose(kernel, n)`, the kernel
  of `n` repeats of a per-tick linear-Gaussian kernel; `discretise(A, B, Q, dt)`, the exact
  zero-order-hold kernel of a continuous-time system over a duration (one `dt` per level gives a
  per-mode kernel); and `accumulated_target(target, durations)`, a per-tick Gaussian or
  categorical target as the per-level conditional target of a step.
- Continuous control nodes (a `Box` in `SystemParams.control`, read by a
  neural transition, a linear-Gaussian `G u` term or a nonlinear map) beside
  discrete ones, mixed spaces as structure; static shapes throughout;
  jit/vmap-safe by construction.
- **Nonlinear transitions** (`NonlinearGaussianTransition(f, innovations,
  propagation)`): `x' = f(x, controls) + ε` with `f` an equinox module the user
  writes (a discrete control arrives as its integer level, a continuous one as
  its value), each belief propagated at its own moments, to first order (the
  default) or by the unscented transform, so a plan that turns far from the
  current heading predicts the turn rather than a frozen linearisation's
  sideways move; Gaussian- or prior-mixture-carried, a control belief entering
  through its moments; `as_env` samples through `f`; described and rebuilt by the
  registered name of `f`'s class, `register_transition("<package>.<name>", cls)`, and its
  fields (`design/nonlinear-transitions.md`).
  **Switching nonlinear dynamics**: discrete state factors named in the factor's `B_deps`
  switch the map, as they switch a `LinearGaussianTransition`'s per-mode bank. The mode reaches
  `f` as an integer level in its place among `controls`, the innovations take one axis per
  discrete parent, and the factor is carried as a mixture: each component is pushed through `f`
  once per joint mode, weighted by the mode's belief, and reduced as the linear bank is. An
  affine `f` per mode equals the linear bank to float tolerance (N4, amendment of 2026-11-15).
  **Process noise that depends on the state and the controls**
  (`NonlinearGaussianTransition(..., noise_scale="per_coordinate")`): `f` returns `(mean,
  scale)` and the innovations' Cholesky factor becomes `diag(scale) chol`, the scale read at
  the belief's mean to first order and averaged over the sigma points as `E[s sᵀ]` unscented
  (the expected conditional covariance), at the sampled state in `as_env`; the gradient
  planner differentiates through it, provided the scale is strictly positive, finite and
  differentiable wherever it is evaluated (a `sqrt(1 - rho(d)**2)` with `rho(0) = 1` has a NaN
  derivative at rest: write `sqrt(1 - rho**2 + eps)`); recorded in the document as
  `options.noise_scale`. The neural
  transition steps through the same propagation. What this covers: a transition's noise as a
  function of its own state factor's previous value and its control nodes, per coordinate
  (each coordinate's standard deviation scaled; the correlations are the declared
  innovations'). What it does not: a noise whose correlations change with the state,
  noise read from another state factor (cross-factor continuous parents are not built), or a
  scale on a linear-Gaussian transition (declare an affine `f` instead). An observation's noise
  varies over the observed state by its own mechanism, a `NoiseMap` (below).
- **Process noise declared once, and learned**: a `ConditionalGaussian` innovation may declare
  its `chol` as `(d, d)` beside a `loc` with the parent axes, one noise shared by every mode
  with the mean per mode, so a plan's covariance recursion is the same for every policy and is
  evaluated once (`design/policy-independent-leaves.md`). `LinearGaussianTransition` and
  `NonlinearGaussianTransition` take `noise_prior=`, an `InverseGamma` or `InverseWishart` over
  the innovations' covariance, shared across the modes or one per mode; prediction, planning,
  the closed loop and `as_env` then read the prior's point `chol(Ψ/ν)`, and `learn` updates it
  (Learn, below). A noise may also be a parameter variable: an `InverseGamma` or
  `InverseWishart` in `SystemParams.parameters`, read by transitions as
  `noise_prior=Parameter(name)` and by linear-Gaussian observations as `noise=Parameter(name)`,
  learned once from all its readers and priced once (`design/process-noise-learning.md` D1, D4).
- **A Gaussian emission over categorical parents alone** (`gaussian_emission(loc, R_chol)`):
  the linear-Gaussian family with an empty regressor block, a Gaussian mixture whose
  component label is the parent; it sends the parents the exact categorical message of its
  Student-t predictive and learns by the responsibility-weighted conjugate update.
  **A growable factor**: a memoryless categorical factor whose weights (its transition
  column) carry a growth propensity `growth`; its cap is its size, a level with zero weight
  is dead, and `learn` wakes a level for a datum no live level explains better than the prior
  does. **A recurrent datum** (an own-belief read): a modality takes as its datum a state
  factor's previous belief or the previous action, so a factor can emit what the model just
  believed (`design/structure-learning.md` S8). It is declared as an emission of the System that
  one of its own modalities observes: `System(emissions={"x_mean": Emission(("x",),
  realise="mode")}, observes={"prev_x": "x_mean"})`. The datum is the emission realised from the
  posterior of the previous round, by what the emission is: for a categorical factor under the
  identity kernel its probability vector under `stats` (a soft observation), for a Gaussian
  factor its location under `mode`, and for an action node the level taken (a modality that
  observes the action node). **A belief read** (`Emission(parents, realise, kernel)` with
  `observes`, and `Link(source, modality, realise=..., kernel=...)` in a merge as the sugar for the
  pair, `design/nesting-and-coupling.md` N3) generalises it three ways: the datum is the source's
  belief pushed through a static kernel, the identity or a cell indicator over a `Grid` (so a
  categorical modality over the grid's cells reads a continuous position factor); the realisation
  is declared, `sample` (a draw; `replay` takes its key from the tick's, a hand call supplies the
  draw itself), `mode` (the argmax, or the mean of a continuous belief) or `stats` (a categorical
  belief's probability vector, a soft observation; not built for a Gaussian source); and the
  source may be a state factor of another component of a merge, whose emission the source's step
  realises under `run` and the modality reads as it stands at the reader's turn, absent before
  the source first steps. `merge` carries a component's own entries under its prefix,
  `Subsystem.reads` records the sibling ones, and a component bound only by such reads and links
  from an action node into a control node is nested (`nested`). The faces take the datum as any
  observation, keyed by the emission's or action node's name (`System.observes`, section
  "Observing a variable" of `composing-systems.md`); `replay` realises and records the emissions
  (`Replay.emitted`) and feeds each tick's back as the next tick's datum. The description
  document records the pair: an `observes` entry on the modality's likelihood record and a
  record of the static kernel on the emission.

- **A categorical field over a continuous state** (`design/terrain-field.md`): a tabular
  factor may name a Gaussian or mixture-carried factor as a parent when the System declares a
  grid for it, `System(cells={"x": Grid(shape, low, high, axes)})`. The parent's belief reaches
  the table as its mass per cell (`cell_mass`: per component, the product of the marginal
  normal masses between the cell edges, the edge cells absorbing the tails, weighted by the
  mixture weights), flattened row-major as one parent axis of `prod(shape)` entries. The
  transition prior, the conjugate count update and the transition-novelty term all read that
  vector, so a `ConditionalDirichlet` over cells is a terrain map the agent learns by standing
  on it and plans to learn by the novelty term; `merge` and `subsystem` carry the grid; the
  description document records it beside the variable's `dim`; `description_length` prices the
  field as cells times one categorical. The read is one tick behind the dynamics (a categorical
  factor steps before the continuous factor it parents), and a sharp belief deep inside one cell
  gives the novelty term a flat landscape, so its drive needs `policy_len >= 2` and warm starts.
  Not built: the upward message from the field to the position, a spatial prior, and a smooth
  basis (MNLR). The cell mass is also the kernel at the source when another component of a
  merge reads the position as a modality (the cell indicator, `design/nesting-and-coupling.md` N3).

- **Parameters as named variables** (`design/shared-parameters.md`): a tabular parameter (a
  conditional table, or a Dirichlet over one) may be declared once under a name in
  `SystemParams.parameters` and read by several factors or modalities, each holding
  `Parameter("<name>")` in its `transition` or `likelihood` entry. `learn` sums the readers'
  count statistics and updates the table once, under the rate key `parameter:<name>`
  (a rate keyed by a reader raises and names it); novelty on each reader is unchanged; the
  description length prices the variable once; the description document records it under a
  top-level `parameters` entry with each reader pointing at it; `merge` identifies two
  components' variables with `Identify`. A noise covariance is a parameter variable in the same
  way (the process-noise entry above). A neural (gradient) declaration is refused with
  NotImplementedError; see the design note for the second build. An `Identify` identifies a
  variable outright: the two components of one particle share it, with no blanket between them
  on it, and `write_back` is bookkeeping of that one home between views
  (`design/nesting-and-coupling.md` N2, N6). A separate mind joined by `couple` never takes
  another's table this way; it receives a report of counts through an action node.

- **A slow factor's reading pooled over an option level** (`design/step-durations.md` T10):
  `System(readings=(("<factor>", "<control node>"),))` with `SystemParams.readings[<factor>]`, a
  positive count per level of that node, multiplies the novelty term of the factor's learnable
  table (a `ConditionalDirichlet`, directly or through a parameter variable) by the count of the
  level selected at each plan step, so a slow step scores the information of the fast readings it
  pools; no target is scaled and nothing else reads the count. `merge` namespaces it, a
  description document records it on the factor's record, and the description length prices
  nothing for it.

## Infer

- Discrete: mean-field FPI at pymdp parity (function, term, policy
  level). Continuous: exact linear-Gaussian conditioning. Hybrid:
  switching-observation mixture filtering — exact grow, Runnalls
  reduction at a static budget — with per-cell/mode evidence surfaced
  (`infer_states(detail=True)`). A `mode_aligned` mixture factor with mode parents of its own holds one
  joint over its components, those parents' configuration and its state
  (`ModeMixtureGaussian`: each component carries its belief over the configuration), which
  `infer_states` returns as its posterior. A switching modality scores only the (component,
  configuration) pairs that belief allows; a modality parent outside the factor's own joins
  the joint for the tick, so later evidence reaches it; discrete evidence tying an own parent
  to another state factor is written into the joint, not swept by mean-field; and at the end
  of the tick every parent's belief is the joint's marginal. A mixture factor with no mode
  parents of its own, read by switching modalities through such a factor's parents, holds its
  joint with them for the tick and is a plain mixture again at its end. Where such factors and the
  discrete factors they exchange messages with form a tree, the posteriors and the total
  evidence are the exact joint's; factors joined in a loop are approximate, and agree once their
  `num_iters` rounds of exchanged marginals have converged. A prior
  supplied as a plain mixture or a Gaussian is independent of the modes. Prediction keeps the
  joint (a component grows into each new configuration at the mode transition read from its
  own), the planner's switching predictive weighs the same pairs, and `mixture_surplus` lets
  the reduction move slots between configurations (`design/mixture-filtering.md` D3 and the
  note of 2026-12-03). `mixture_k`, `mixture_schedule` and `mixture_surplus` each take one value
  or a mapping by state factor name, so each mixture-carried factor has its own budget,
  schedule and surplus (the note *Per-factor settings*).
- Filtering under external control: `infer_states` runs every tick
  whether or not the agent acts (operator-coexistence pattern,
  fielded).
- Amortized: a variable with a `recognition` entry is inferred by its
  module. On the neural path the module's output is the posterior (an
  RSSM posterior over `[deter, embed]`); on the analytic path it is a
  measurement combined with the analytic evidence; a factor without an
  entry is inferred by the structured rules. A recognition parent may be an **externally
  supplied vector** (`"external:<name>"`), which is how one model
  conditions on another's embedding as data rather than by sharing a
  module. An externally supplied vector is a sensation of this System; whatever another mind
  sends arrives as a value realised from an action node of the sender (`design/nesting-and-coupling.md` N1, N8).
  `predict_beliefs` is the open-loop rollout.
- **Recognition beside analytic factors** (`design/recognition-beside-analytic.md` R1 to R8): a
  System takes the neural state-space path only when it declares a `Deterministic` carry or an
  `MLPCategorical` code; on the analytic path a recognition entry, for a state factor or an
  auxiliary variable, is a measurement of the variable and not its posterior. A Gaussian output
  is an observation of the factor through the identity map with the module's scale as its
  noise, applied after every modality and to every component of a mixture (under
  `mixture_schedule="mode_aligned"`); a categorical output is a likelihood over the factor's
  levels. The module must therefore be calibrated as a likelihood: trained under a flat prior
  over the variable's range, or with its training prior divided out, because a module trained
  as a posterior carries its prior and the analytic prior would be counted twice. Its parents
  are `obs:<modality>`, `external:<name>` and `recognition:<name>` of another entry. It replaces
  the engine's inversion of the modalities it reads, which enter the free energy as expected
  log-likelihoods (`detail.recognition_log_evidence`, `detail.covered_terms`); an entry whose
  observed parent is absent contributes nothing; the module is frozen on this path (a nonzero
  rate on `recognition:<variable>` in `learn` is refused).
- **A neural likelihood inverted by linearisation** (`design/recognition-beside-analytic.md`
  L1 to L10): an `MLPConditional` in `likelihood` over a Gaussian-carried or mixture-carried
  factor is read at a belief as the linear-Gaussian model whose moments match the belief's push
  through the network, by its `propagation` (`"first_order"`, the Jacobian at the mean, or
  `"unscented"`). `infer_states` conditions on it, per component of a mixture and per level of
  a categorical parent; planning reads the same model, linearised again at each belief along
  the plan, in every term; an `obs_targets` entry on it is a Gaussian over its output (a
  preference over pixels); and `learn` trains the network by the gradient of the free energy
  `infer_states` reports. Its noise is independent across its `p` readings, so the update runs
  in state space at `O(p d²)` with no `p` by `p` array (`inference.DiagonalNoise` is that noise
  for `inference.condition`).

## Plan

- **Planning that expects to observe** (`design/planning-with-observations.md`):
  `System(planning_belief="posterior")` carries a second belief chain for every
  Gaussian-carried factor, predicted from the previous step's belief after
  conditioning on the observations expected there, read only by the
  information-gain leaves, so a linear-Gaussian channel's leaf is the gain of its
  observation given the plan's earlier ones (Kalman parity pinned; targets read
  the predictive chain as before, bitwise); an observation noise that varies over
  the state (`GridNoiseMap`, `R_chol` at the nodes of a grid read by
  interpolation, differentiable for the gradient planner, evaluated at the
  belief's mean everywhere; describable) makes the gain plan-dependent, so a plan
  detours to where the sensor is precise; `present=` on `infer_policies` and
  `planner_context` says which modalities the plan expects at each step. It may be given per
  level of a control node (`{"answer": {"u_option": (False, True, False)}}`), read at each
  step's level of the node, so a modality that is absent under some levels is scored exactly
  (D4). The noise map may be levelled: `GridNoiseMap.values` may lead with one axis per
  categorical parent of the modality (an action node counts), a level selected first and the
  grid read at the belief's mean after, built for a modality whose mode parents are all action
  nodes or that has none (D3, amendment). Under the default
  `"prior"` every step reads the prior belief, so a plan that dwells at a cue is credited
  with its information at each step, the per-step convention pymdp shares; the posterior
  chain removes that for Gaussian-carried factors, and for a categorical channel, whose
  posterior depends on which outcome arrives, the exact remedy is branching on it
  (`branch_on`).
- **Closed-loop scoring of Gaussian targets** (`design/closed-loop-planning.md`):
  `System(feedback="linear_quadratic")`, under `planning_belief="posterior"`, scores a plan as
  the policy that follows it and corrects deviations by the linear-quadratic regulator's
  feedback on the estimate: each Gaussian state, terminal and linear-Gaussian observation
  target on a Gaussian-carried factor is scored by its cross-entropy on the closed-loop state
  distribution (the epistemic chain's posterior plus the estimate spread the corrections
  leave), keys unchanged, and a Gaussian target on a continuous control node charges the
  corrections. An observation the plan expects is then worth what it lets the corrections
  remove beside its information gain; something no control reaches is worth its information
  gain alone. Every planner reads it (a two-part pass: the planning carry records each step's
  linearisation and covariances, the terminal terms run the Riccati pass). Pinned against Monte
  Carlo of the corrected plan executed with a Kalman filter (exact for linear-Gaussian
  factors), against the offline harness's LQG numbers on the lane model, and against Monte
  Carlo of the nonlinear unicycle (0.2 % here, its linearisation error). Nonlinear transitions
  use their propagation's linearisation; refused on mixture-carried factors, neural
  transitions and the amortized path.
- **A modality over an action node** (`design/action-node-modalities.md`): an observation that
  depends on what the agent did this round (an answer that arrives only when the agent asked)
  is a modality whose parent is the action node, with no indicator dimension in the state. At a
  plan step the node's belief is `P(a | u_t)`: the level's one-hot under the delta kernel, the
  kernel's column under a declared actuator. A tabular modality or a Gaussian emission over the
  node contracts over that belief; a linear-Gaussian modality whose mode parents are all action
  nodes selects its head and noise at the node's level, the factor staying one Gaussian.
- **Parameters learned within a plan** (`design/parameters-within-the-plan.md`):
  `System(plan_learning=...)` names the learnable tables a plan reads as learned within it, in
  the grammar of `learn`'s rates (`"transition:<factor>"`, `"likelihood:<modality>"`,
  `"parameter:<name>"`, or `True` for every one). Each named table rides the planning carry as
  working Dirichlet counts, seeded from the posterior the plan starts from and absorbing every
  imagined step's expected count statistic, so a later read of the table predicts through the
  counts the plan has imagined and its novelty is that of the counts before the step; under the
  sophisticated planner each `branch_on` branch absorbs its own outcome.
  `System(sophisticated=...)` declares both halves of sophisticated planning in one tuple of
  selector keys: an `"obs:<modality>"` key branches on that modality, and a `"transition:"`,
  `"likelihood:"` or `"parameter:"` key carries that table's counts within the plan. Refused on
  the amortized path.
- **What the gradient and mixed planners report**: the result carries `gradient_trace` (the
  root mean square of the gradient before each step) and `best_step` (the index of the plan
  returned, `0` the warm start); `starts=` descends from several warm starts; and
  `infer_policies(return_policies=True)` returns the policy set the planner scored
  (`design/gradient-planner-floor.md`, `design/mixed-control-planning.md`).
- Enumeration planner at pymdp speed parity (`metrics=False` ~45µs/tick on
  the H=2 T-maze against pymdp's 35, dispatch-bound; the prefix-sharing tree
  wins from H=3–4 on; >15k full ticks/s laptop CPU), **CEM over
  continuous action sequences**, the **gradient planner** (Adam over the continuous plan, its
  normalisation floored at the plan dtype's precision relative to the gradient's scale, the best
  plan scored returned), the **`mixed` planner** (a control space of discrete and continuous
  nodes: it enumerates the discrete policies and descends the continuous controls of each with
  the gradient planner's descent, the posterior over the discrete policies taken over their
  optimised `G`), the **`factorised` planner** (several discrete control nodes planned by
  mean-field sweeps: one posterior per node over its own sequences, each scored against the
  others' per-step marginals, at the sum rather than the product of the nodes' sequence counts;
  `q_pi` over the joint first step, the per-node posteriors in `FactorisedPolicies`; exact for
  nodes that share no factor, a measured small gap where a parameter learned within the plan
  couples them; `make_factorised_planner(sweeps=3)`, design `docs/design/factorised-planning.md`),
  the **`sophisticated` planner** —
  Friston et al. 2021's recursion over what the agent will observe: each
  first action scored by its step terms plus the softmax-weighted value of
  the next decision after every outcome of the System's `branch_on`
  modalities (exact over categorical modalities with categorical parents;
  contributed 2026-09-29; below a split depth it evaluates the deepest level's subtrees a batch
  at a time, set by hand or from an opt-in memory budget, with the same result to rounding, and it reads a per-step
  `legal=` mask at every depth: `make_sophisticated_planner(memory_budget=, split_depth=,
  batch_size=)`) — and the **`habit` planner** — act from
  the E designation directly (a policy module or the classical vector),
  the search↔habit dial's reflex end; `score_policies` scores any plan
  as search would (the distillation diagnostic). Planners injected by
  registry name; stochastic planners declare their key. A policy
  module's draw comes back **raw**: a Gaussian head over a bounded box
  puts real mass outside it, and the box belongs to the action's
  consumers — `controls.soft_clip` (a stop-gradiented rescale, R-AIF's
  `action_clip`) wherever a *transition* reads the control node, a clip
  wherever a world consumes the action, and neither where it is recorded.
- EFE returned as a structured **term tree**: one `infogain` term per
  variable (states, parameters, observations — the v0.4 per-variable
  epistemic API), utility/risk/ambiguity/terminal leaves, exact-or-
  bounded Interval values. One `epistemic` selector with wildcards
  (`epistemic=("*",)` = states only; `("transition:*",)` = B-novelty
  class), so ablations are one-line and never lie. A channel's state leaf
  is its information about the *selected* variables among its parents,
  with ambiguity split to match (`design/per-variable-infogain.md` V9).
- **Each decomposition ablates its own epistemic leaf** (`design/per-variable-infogain.md`
  V11): the selector mounts `infogain` under `utility_infogain` and `ambiguity` under
  `risk_ambiguity`, and never touches risk. A channel without a preference carries an
  implicit flat one, so under `risk_ambiguity` its risk is `−H[q(o)]` (the normaliser dropped,
  as pymdp's log-preferences drop it). Where a channel's epistemic leaf is mounted,
  `risk + ambiguity = −(utility + infogain)` per channel at both interval ends, so with
  everything selected the two forms give one G, designated channels or not; where it is
  ablated they differ by exactly that channel's `H[q(o)]` (on a Gaussian factor shared by
  several channels, by the ablated readings' entropy given the selected ones'). (Under
  `planning_belief="posterior"` information gain reads the epistemic chain and risk and
  ambiguity the predictive belief, so the forms differ there by design.) A Gaussian emission
  over categorical parents follows the selector like every channel: its `infogain` is `I(y; z)`
  about its parents (a Kolchinsky–Tracey pair on the predictive mixture), its ambiguity is
  mounted where that is, and unselected it carries its flat-preference risk alone.
- **Information gain on a Gaussian-carried factor is per channel**: one `infogain` leaf per
  linear-Gaussian channel, `I(y_m; x)`, keyed by modality as on every other path (read on the
  epistemic chain under `planning_belief="posterior"`), and two factor-keyed terms for what a
  per-channel sum miscounts when several channels read the factor. Under `utility_infogain`,
  **`observation_interaction`** is the interaction information of the selected channels'
  readings about the selected state, `TC(Y) − TC(Y | x_S)`, so `I(Y; x_S) = Σ_m I(y_m; x_S) −
  observation_interaction`: on the whole factor the readings' total correlation (redundancy),
  and on a V10 sub-block possibly negative (synergy: readings that tell about `x_S` only
  together). Under `risk_ambiguity`, **`observation_correlation`** is the total correlation
  `TC(Y)` of every present channel's readings, the part of the joint risk `KL(q(Y) ‖ ∏ C) = Σ_m
  KL(q(y_m) ‖ C_m) + TC(Y)` a per-channel sum leaves out, mounted whatever the selection, and
  on a sub-block `observation_interaction` is the joint ambiguity's `−TC(Y | x_S)`. Both are
  costs in G, and the two forms give one G under full selection.
- **State targets inside the sophisticated planner** (with `branch_on`) are scored by their
  cross-entropy `−E_q log C(s)`, at each step and at the horizon (the keys stay
  `risk[<factor>]` and `terminal_risk[<factor>]`), so knowledge gained at a branch is not
  charged later; open-loop planners keep the KL (`design/per-variable-infogain.md` V11
  decisions 6 and 8).
- **`uncertainty`**, an opt-in row: `terms=("uncertainty:<factor>",)` (or
  `"uncertainty:<factor>:<dim>"` on a sub-block) charges a continuous factor's predicted
  entropy `H[q(x)]` as a cost, exact on a Gaussian and a Kolchinsky–Tracey pair on a mixture —
  the drive toward a sharper belief, the price of injected noise. `infogain` holds information
  gain only: a continuous factor no channel observes carries no `infogain` leaf, and naming it
  literally in `epistemic` raises toward this row.
- Beyond orthodox EFE, as named rows (`design/objective-terms.md`
  places them on the term lattice): **`occupancy`** (expected transition
  entropy — the maximum-occupancy principle's β term, R-AIF's `wment`;
  a closed-form `derived=True` leaf on a declared tabular transition,
  a neural estimator on a recurrent state-space one, one row name and
  one key either way), `predicted_reward`, `cosine_sim_to_pref_rollout`
  (against a declared preference model) and `g_tail` (a learned value
  closes the horizon). A row declares which **variable families** it
  can read, so an objective is refused per row and per family rather
  than per regime.
- **One estimator, two signs**: a model ensemble's disagreement is
  *curiosity* under **`infogain`** (sign −1 — seek it out) and
  *pessimism* under **`model_uncertainty`** (sign +1 — a cost, which is
  R-AIF's own reading: paper Eq. 6's `−IG`, Eq. 7b's "homeostasis").
  Same estimator function, same trainer, two registered terms — so the
  sign stays a property of the *model* rather than of a call, choosing
  between them is an ablation the `terms=` selector already expresses,
  and the lattice shows the pair (its third same-functional-opposite-sign
  one).
- Every Interval carries **`derived`** — whether a derivation guarantees
  its enclosure — and a tree with any net-estimated leaf folds to
  `derived=False`: the honesty flag, never a warning. It also carries **`approximate`**:
  `derived` says the enclosure holds on the model the planner was handed, `approximate` that
  this model is a linearised or quadrature reading of the declared one (a neural or nonlinear
  transition, a neural likelihood, or a factor or modality that reads one); a purely
  linear-Gaussian model has no approximate leaf (`design/recognition-beside-analytic.md` L7).
- **Compiling an agent loop** (`design/recompilation.md`): call the faces through
  `system.compiled()`, which returns the System's `infer_states`, `infer_policies`, `act`,
  `update_empirical_prior` and `learn` as compiled functions of the same signatures. The System
  and the planner are static, and the inputs are canonicalised first: parameters, beliefs and
  priors keep their dtypes but become strong-typed JAX arrays; observations, `previous` and
  `externals` become arrays (an integer in the default integer dtype, a float at least float32);
  Python numbers in `lr`, `decay` and `alpha` become arrays (a Python `lr` of `0.0` and `decay`
  of `1.0` stay static); `legal` masks become bool arrays and a mask the eager faces refuse is
  refused before the boundary with the same sentence; `priors=None` becomes `initial_priors`
  completed with the control-node and action-node entries the push returns; an observation
  that is `None` for a modality that reads an action node (what an environment's reset returns
  for it) becomes zeros of its form with its `present` flag false, the flag passed every tick
  as an array (so that modality's entry of `detail.log_evidence` is zero on the absent tick,
  where the eager face gives `None`);
  typed PRNG keys become raw key data. A wrong-shaped observation is refused with a sentence.
  A second trace of a face emits a `hybrid_aif.debug.RetraceWarning` naming what changed (`hybrid_aif.debug.watch`
  does the same for any `eqx.filter_jit` function). Called eagerly, a face re-traces and
  dispatches operation by operation on every call (a mixed-planner call that takes 40 ms
  compiled takes about 4 s), and an eager face called more than ten times on one System warns
  once (`hybrid_aif.debug.EagerCallWarning`, a `RetraceWarning`). The hand-wrapped way: the faces are eager and pure, so the tick (`infer_states`, `act`,
  `update_empirical_prior`, and `learn` where a slot learns) is
  wrapped once per model shape in `eqx.filter_jit` or `jax.jit`, with the System passed as an
  argument and only values changing between ticks, and each face then traces once (where a
  modality reads an action node, pass an array of its form and `present={modality: flag}` every
  tick, the flag false on the first: the reset's `None` passed as it comes is one more
  compile). Every field of `System` is static (`planner`, `policy_len`, `gamma`, ...), so a different value is a
  different compile; the traced way to vary the policy precision is
  `SystemParams.precision`, a scalar array that `infer_policies` and `act` read in place of
  `System.gamma` when present, so annealing it recompiles nothing. Schedules (`lr`, `decay`,
  `alpha`) are passed as arrays: under `eqx.filter_jit` a Python number is static and compiles
  once per value (`replay` turns a nonzero Python `lr` into an array; a Python `0.0` stays
  static on purpose). Start the loop from `initial_priors`, which has the structure
  `update_empirical_prior` returns (parameter and prior leaves hold strong dtypes), not from
  `priors=None`, whose first tick has another structure; a mixture prior declared with fewer
  than `mixture_k` components is the one difference, and
  `hybrid_aif.objectives.hybrid.pad_mixture(q, mixture_k)` removes it (padding changes the first
  filtering step under `mode_aligned`, so the library leaves the declared prior as it is). Pass
  `legal=` on every tick, all-True when nothing is restricted, with the System declaring the maximum number of levels, so a changing set of options is a changing
  value and not a changing shape. An observation is an array of the declared shape and dtype
  (a Python list, or a linear-Gaussian reading of another shape, is refused with a sentence).
  To find what retraced, run with `jax.config.update("jax_explain_cache_misses", True)`, which
  names the changed argument under `jax.jit`; under `eqx.filter_jit` its paths are opaque, so
  count traces with a counter inside the wrapped function.

## Learn

- Conjugate: Dirichlet likelihood/transition/initial-prior learning;
  LG noise (Inverse-Gamma/Wishart) and joint head+noise (MNIW)
  posteriors; **anchored forgetting** (decay toward an anchor the
  declaration chooses: its prior, a uniform table, or a given array; a
  decay on a declaration without one is refused). Per-slot and per-block learning rates with the
  same wildcard grammar; rates may be traced (in-scan curricula).
- Evidence: `System.log_evidence(prior, posterior)` is each slot's closed-form
  log marginal likelihood of the statistics it absorbed (Dirichlet,
  inverse-Gamma, inverse-Wishart, MNIW) with the mass absorbed beside it, a
  slot with no closed form or no mass reported unscored rather than zero.
- The data link along a replay: `Replay.free_energy` is each tick's variational free
  energy (`InferenceDetail.free_energy`, mean-field KL less expected log-likelihoods, less the
  LG evidence) and `Replay.log_evidence` its negation, exact on one categorical factor or
  an all-LG model, a lower bound where only the mean-field sweep is approximate and nothing
  is conditioned after it, and otherwise an estimate that may lie on either side
  (`InferenceDetail.free_energy`); summed over a trace it is the prequential
  description length under the model as it stood at each tick, learning off or on.
  `description_length.resolution_from_evidence` turns `System.log_evidence`'s absorbed
  counts into the per-address resolution the measure takes; `describe_parameters(document)`
  is the document's parameter envelope, one record per array with dtype, shape, domain and
  source (`design/description-length.md` D6, D7).
- **Structure**: `learn` grows a growable factor per datum (AXIOM's expansion rule in
  its maximum-a-posteriori form, the woken level seeded from the datum alone) and, every
  `reduction_period`-th call, merges pairs of its levels whose pooled statistics have no
  lower closed-form evidence than the separate ones (Bayesian model reduction, candidates by
  mutual expected log-likelihood); `System.grow` is the batch form over a window,
  `System.reduce` the explicit reduction; `log_evidence` scores a Dirichlet with dead levels
  over its live ones. `examples/gameworld_growth.py` runs a Gameworld-style task with object
  state given, growing from one level, reduction on and off.
- Gradient: neural slots learn by optax through the same `learn`
  face; optimizer state is an explicit, guarded carry
  (`init_learn_state`). Parameter *novelty* (expected info gain about
  parameters) is a first-class planning term for tabular families, and for a
  matrix-normal inverse-Wishart emission over a continuous state: the information a
  reading carries about its head and noise with the state marginalised, so a learned offset
  is sought where the state is pinned; exact at a known state, an estimate elsewhere,
  including at a prior's low degrees of freedom (`design/parameter-learning.md` D10).
- Carry: `System.carry(fresh, learned)` keeps what `learn` put into the params across a
  rebuild of them, every posterior block it updates (or the ones named) taken from the learned
  params and everything else from the fresh ones; a block whose family, shape or dtype changed
  is refused, and so is a selection that splits a growable factor's blocks.
  A plain copy, exact when the rebuild does not re-express what was learned
  (`design/parameter-learning.md` D9).
- **Process noise** (`design/process-noise-learning.md` D2, D3): under a transition's
  `noise_prior`, `learn` absorbs the exact pairwise residual scatter of the one-step smoother
  over `(prev_beliefs, beliefs)`, cross-covariance included, under the rate key
  `transition:<factor>:noise`; a discrete control node selects the mode, and a nonlinear map is
  linearised at the previous mean. `System.log_evidence` has the noise priors' closed form, and
  the description length prices the prior as an emission's noise prior. Not built: a
  mixture-carried factor, the unscented rule, and a novelty term for the noise.
- Field-proven: the downstream coverage agent learns per-cell sensor
  noise online, seeded from and replacing its heuristic estimator
  (written up in that repository).
- **Trainers, for losses no per-tick statistic can express**
  (`hybrid_aif.train`): pure functions over
  `(System, params, data, LearnState)` — no Trainer object — each stepping
  only its own addresses and threading the rest of the carry through.
  `fit_world` (a recurrent generative model's sequence loss: KL balancing,
  free bits, symlog heads), `imagine` (a policy module + a value head on
  **sampled** model rollouts: λ-return over the term tree the planners
  score, percentile-EMA advantage normalization, a 255-bin critic with a
  slow-target regularizer and an EMA slow copy, policy/state-prior entropy
  bonuses, a mixed self-imitation term) and `fit_ensemble` (Gaussian NLL
  for the ensemble of predictive heads the two disagreement rows score).
  Each is generic over the *declaration*: what a trainer knows is which
  slots and which registry rows it steps.
- **Reference-tier trainers** (`hybrid_aif.reference`), by the tier rule —
  engine when a loss is stated over declarations, reference when it is
  pinned to an external target: `reference.raif.crspp` (a preference model's
  ρ-gated KL + contrastive cosine term, which A5's scope fence places
  outside the generic seam) and `reference.raif.revise` (a self-revision
  schedule, ported line-for-line from its source). One-way imports, with
  a test walking every engine module to enforce it.
- **Replay, one module and two regimes** (`train/buffers.py`): one
  `Episode` format, `ReplayBuffer` (host-side, dynamic schema, ragged
  episodes, `Dataset`+`Writer`, pluggable Python samplers, `dump()` to
  any registered format) and two device-side buffers with static shapes
  and pytree storage, so a training step can sample *inside*
  jit/`lax.scan` — `StaticBuffer` (episode-aligned sequences, each
  padded or truncated to `seq_len`) and `StreamBuffer` (a flat step
  stream, `capacity` in steps, windows that cross episode boundaries and
  carry `is_first` for `RSSMCore.observe`'s carry reset). Bridged by
  `as_episode`/`episode_columns`. The first fence is host/dynamic vs
  device/static, not storage medium; use `ReplayBuffer` unless you need
  in-jit sampling. The second is a *sequence contract*: whole episodes,
  or windows of a stream. Replay is agent-coupled, so it lives beside the
  trainers — `hybrid_aif.data` is formats, datasets and writers, and the
  import direction is one-way.
- One `LearnState` for the whole agent: slot addresses for the model,
  `scoring:<row>` for each objective row a trainer owns, `policy_prior`
  for the actor, plus a `moments` field for the running statistics that
  are not optimizer state.

## Compose (`hybrid_aif.composition`, v0.5; objective-row composition fenced — see the debt ledger)

- `merge({name: System}, params, bindings) -> (System, SystemParams)`: composition
  by namespaced graph-merge, identifying latents across components —
  control-node identification or relay, a modality's parents,
  **target emission** (`H_deps` across the boundary), `Clamp`
  termination. The one-particle composite is **bitwise identical** to the
  hand-flattened declaration (the composite's arrays ARE the
  components'). Every face inherits: a merge adds namespacing, never
  inference machinery. A merge makes one particle, one set of internal states with one blanket
  to the world. A component is *nested* when every binding across its boundary is a
  belief read or a `Link` from an action node into a control node: its beliefs are its own and the
  rest of the particle is its external world. A binding that identifies a latent outright
  (`Identify`, the relay, a structural `Link` into a modality's parents) makes the components share that
  variable, with messages both ways (`design/nesting-and-coupling.md` N2).
- Bindings name nodes, native or the sugar's; an action-node driver is read at the same step (the two control nodes become one), a state driver a step later. A `Link` from an action node into a control node makes one node in the composite, the driver's decision, which the driven component's factors read as a supplied level (a control node supplied by another participant, `design/nesting-and-coupling.md` N7); a decision is not a belief, so no belief of the driven component is identified with the driver's, and the binding is blanket-shaped at the driven component's boundary. The state-driver form, the relay, binds a state's belief into a factor's parent set a step later and is an identification. Actions speak action nodes (`a_<f>`, one per control node); a kernel `P(a | u)` in `params.actuator` is drawn by the environment.
- `subsystem(name)`: a bona-fide per-mind System (private beliefs,
  boundary neighbours as ordinary latent factors — no partner
  ontology; partners are inferred and learned like any latent). On a nested component the view
  is that component's own model: the rest of the particle is its external world, and it reads
  that world through belief reads and links from action nodes only (`design/nesting-and-coupling.md` N2).
- `driver.run()` with three tick orders, each one tick of time per round
  and every factor stepping once: simultaneous (a Jacobi sweep), sequential,
  and **async** (Gauss-Seidel sweeps in declaration or random order, each
  component's factors stepping at its turn — the statistically faithful mode
  for equilibrium/Ising-like composites; `nesting-systems.md`, tick
  semantics and its 2026-10-14 amendment). A slow tier is a node whose view declares
  `params.durations`: `run` holds it for its option, `clocks=` converting a duration into rounds,
  and there is no second clock (`design/nesting-and-coupling.md` N4). `couple` joins components
  into one closed System that `run` steps, and what crosses an identification is action or
  sensation (`design/nesting-and-coupling.md` N1, N2); a merge is a component of a coupling like
  any other, each of its leaves stepped by name.
- Dynamic action sets: the hard constraint is **`legal=`** (v0.8, below);
  `policy_prior = −inf` masking remains valid (leaf-swap, no re-jit — the
  mission executor's task-selection pattern) and E is the soft prior alone.

## Describe, replay, constrain (v0.8 — what a *composing program* needs; `composing-systems.md` is the reference)

- **Description length**: `hybrid_aif.description.mdl.description_length(document, n)`
  prices a document in
  nats as a chain of codes, a `structure` part (a universal-integer graph code over
  factors, modalities, control nodes, emissions, families, sizes and parent sets, plus each
  family's parametric complexity at resolution `n`, closed form for a table) and a
  `parameters` part (the declared prior's KL from the family's base, Jeffreys for a
  table and a reference prior of width `reference_scale` for a Gaussian family, closed
  form for the Dirichlet, inverse-Gamma, inverse-Wishart and matrix-normal
  inverse-Wishart priors; the posterior's KL when the prior is passed beside the
  params), per address with an `exact` flag, a link the model gives no closed form
  for unscored rather than zero; names, order, placement and spelling cost nothing
  (`design/description-length.md`). A dead level (a growable factor's unused room) is
  priced by the cap's count alone, in its tables and its Gaussian emission's heads.
  `description_length(model, replay=...)` is the description length of the model and a
  replayed trace together, the model part plus the data part (the replay's summed free
  energy), each address's parameters paid for once: by its family link, at the data it is
  judged against along the trace, where the replay did not learn it, by the free energy
  where it did (D6).
- **The model as a document**: `describe(system, params) -> (document, arrays)`
  and `build(document, arrays=, key=) -> (System, SystemParams)`, bitwise round
  trip on every declared model in the repo including the reference agent's nested
  preference model and a merged composite. Description format 0.3, specified in
  `description-format.md`: every variable declared once with its domain and size;
  factor records keyed by child and label (role labels such as `initial`,
  `transition`, `likelihood`, `actuator`, `prior`, `target`, `recognition`, or a
  generic label with every parent's step bracketed, `x[t-1]`); parameters as
  variables, each fixed by a clamp or learned under a `prior` record (the
  matrix-normal-inverse-Wishart pair as two priors); clamps inline below 256
  elements, as refs into a linked `.npz` above (`save`/`load`), or as an `init`
  recipe a key draws; `relations` for the controlled, observed and external
  variables; the objective as a list of registered terms; the planning, inference
  and learning settings under `configuration`; a composite written flat under its
  components' name prefixes. A consumer's own data rides under a reserved
  `extensions` block and every other unknown key is refused. `schema()` returns
  the checked-in JSON Schema. `build` validates the document **before**
  constructing anything (kinds derived from use, parent steps, the families'
  parent rules, the tabular shape rules, domains, the policy-prior length, dead
  observation levels), each fault one sentence naming the address and what to
  write instead, then runs the library's own validator eagerly. A document in the
  earlier `structure`/`declarations` layout (description 0.2) is refused with a sentence
  naming 0.18.0, the last release that reads it.
- **Recorded-trace replay**: `replay(system, params, observations, actions)`
  scans the canonical loop over a record — the recorded action drives the
  carry, the model's own `act` runs beside it as a deterministic
  counterfactual — returning per-tick beliefs, priors, `q_pi`, term trees, the
  chosen action, the exact log-probability of the recorded action (workstream
  K's objective), log-evidence, `exercised` and `unsupported`. Per-tick
  **partial evidence** (`present=`, keyed by modality; a dropped frame is a
  predict-only tick; the same `present=` on `infer_states`), padding and
  batches owned by the library
  (`valid`, `stack_traces`, `vmap`), `replay_document` from a description, and
  `learn=True` for what the model would have learned (a gradient-slot model
  carries its `LearnState` through the scan). All three paths: on the
  amortized path an absent tick is predict-only, `externals=` slice per tick,
  and the recorded action's log-probability is the actor's own density under
  a policy module. A function, not a face: replay is something done *with* a
  model.
- **Hard constraints on the choice, `legal=`**: one keyword on
  `infer_policies`, `act` and `replay` whose general object is a mask over the
  policy set; a first-step or per-step level mask keyed by control node (a
  node left out unrestricted) is its factored special case and expands to it
  (never the reverse). Composed once, after whichever
  planner returned, over the policies it offered — injected planners are bound
  identically — after `log E` and never inside it; G is never re-scored.
  Discrete controls only.
- **Evidence no state explains**: the tabular FPI is tempered — `−inf` is a
  legal table entry, nothing NaNs — and `detail.unsupported` flags, per
  factor, a tick on which no level was compatible with every present modality
  and the prior under the beliefs held about its co-parents (the justified
  statement; it does not name the source). The posterior is the arithmetic's
  own answer, flagged, never replaced. `build` refuses a dead observation
  level and a state that emits nothing; `check_joint_support` is the
  exhaustive, budgeted diagnostic for the disjunction case factored
  likelihoods cannot express.
- **Memoryless factors**: `B_deps=()` with a `(levels, control_levels)` table
  ticks directly; no self-parent workaround.

## Two rollouts, and a tier that says what is whose (v0.9)

- **Expected and sampled rollouts on every face**: `update_empirical_prior`,
  `predict_beliefs` and `score_policies` take an optional `key`. Keyless is the
  expected belief pushed through the transition, bitwise as before on every
  path; keyed is a one-particle carry — a one-hot categorical, a point-mass
  Gaussian, one component's point of a mixture, a straight-through one-hot for
  an amortized code (`inference/sample.py`) — a legal belief of the same
  family for the next tick. A scoring row that rolls a model of its own (the
  CRSPP's) samples when given a key; a planner's `plan_key` never implies it.
  `imagine(sample_scoring=)` and the harness's `--sample-scoring` select the arm;
  every default is the expected rollout. Design: `design/amortization.md`,
  FLAG (1)'s amendment; measured on two seeds at 500k in
  `experiments/raif-mountain-car/pref-rollout-probe-500k.md`.
- **The tier split, done properly** (`design/system.md`, amendment of 2026-09-21;
  `design/amortization.md`, "Tier-split refactor, phase two, as built"): everything pinned
  to the R-AIF replication lives in `reference/raif/` (`world`, `agent`,
  `crspp`, `revise`, `metrics`, `seed`, `run`, `fixtures/`, `columns`), the
  shared benchmark environments stay at `reference/envs/`, and the engine no
  longer carries the replication's protocol: the training side's `Episode` is
  six generic columns plus a task's own `extras` under a `ColumnSpec` schema;
  the world-model assembly finds its heads by name, shape or `roles=` and runs
  each head's own loss; neural constructors take `init=` and require their
  widths; the actor trainer speaks `policy_entropy_scale`,
  `prior_entropy_scale`, `bc_scale`, `bc_weights` with the replication-only
  terms off by default; the ensemble trainer takes `member_weights=`; the
  CRSPP row registers when the tier is imported; engine error strings name no
  reference module. Engine docstrings describe functionality; the
  replication's narrative moved out, verbatim, to
  `experiments/raif-mountain-car/docstring-salvage-2026-09-21/`, and has since
  been distilled into the acting ledger, the design records and the module
  correspondence; the folder
  is now an index of where each fact lives.
  The one-way import rule is unchanged and tested. Saved runs resume unchanged
  under `python -m hybrid_aif.reference.raif.run`.

## In the field / in flight

- **Observing a variable (v0.20.0)**: `System.observes` names, per modality, the variable it observes, an action node or an emission of the System, and
  `Emission(parents, realise="sample", kernel=None)` replaces `Emit`, with `kernel="identity"` or
  a `Grid` indicator as its static kernel beside the kernels of `params.emission` (`kernel=None`
  takes its kernel from there and refuses when it is missing). A read of a belief is such a pair,
  and the datum reaches inference like any observation, keyed by the variable: from the caller
  for a hand `infer_states` and `learn`, from the emissions `replay`
  realises after each tick and records (`Replay.emitted`), and under `run` from the emission the
  source's step realises. A slot the map names is no in-port (`ports`), one datum feeds every
  slot observing a variable, and the description records an `observes` entry on the likelihood and the static kernel on the
  emission. `mirror` drops an emission only its own System observes, so `as_env` is unchanged.
  A sampled read draws from `fold_in(step key, EMIT_TAG)` (`design/engine-consolidation.md`
  chunk B; `composing-systems.md`).
- **The splice, its bindings and the joint planner (v0.20.0)**: `couple(components, bindings,
  fixed)` returns a `(System, SystemParams)`: the components spliced and joined by
  `Identify(out_port, in_port)` (an action node or an emission with a modality or a control node)
  and `Clamp`, every other binding refused naming `merge`. An identified modality or control node
  is written into `System.observes`; a **driven** control node, the in-port that carries an
  out-port's realised value, has no action node of its own (`action_names` entry `None`), is never
  chosen by a planner, and is described under `relations.driven`. `merge` is the same splice and
  the same bindings, and `Link(action node, control node)` under `merge` is that identification:
  the driven node stays in its component. A leaf keeps its own planner configuration
  (`Subsystem.config`), habit, precision, durations and scoring (`SystemParams.parts`) and
  recognition in a merge and a coupling alike, so a leaf with recognition or a scoring estimator
  is merged or coupled; the composite states a planner field where its leaves agree and holds
  `UNSET` where they differ, and states no habit, precision, durations or scoring of its own.
  `joint_planner(system, params, node=None, *, inputs=None, **config)` plans a node (the whole
  System, or a component that is not a leaf) as one mind: each driven node whose driver is an
  action node inside the node is collapsed into the driver's control node (`driven_nodes(composite,
  name=None)` lists the driven nodes with their variables), the configuration
  is an argument or the value the leaves agree on, and the habit, precision, durations and scoring
  are composed from the leaves' records, what cannot be joined refused with a sentence. A
  composite whose leaves differ, or that holds `parts`, is run leaf by leaf: `policies`,
  `infer_policies`, `act`, `elapsed` and `replay` refuse it, naming `joint_planner`.
  `subsystem(composite, params, name, inputs=None)` slices or averages a driven node and a
  partner's node by the variable that drives it, a view's `inputs` keyed by the action node.
  `design/engine-consolidation.md` chunk B; `composing-systems.md`.
- **`run` over a closed System (v0.20.0)**: `run(system, params, ticks, key, steps, clocks=None,
  tick_order="simultaneous", carries=None, record_carries=False)` steps a **closed System** (a merge
  or a coupling whose every modality is fed by an identification) and returns a `Trajectory`, a
  tree with one node per component: the params at the root, and per node `received`, `present`,
  `emitted`, `intended`, `start`, `carries`, `carry` and `decided`, with dotted lookup
  (`trajectory["agent.rover"]`). `steps` names a step for every leaf, or for a non-leaf node, which
  is then planned as one mind (`joint_planner`): `plan(planner=None, learn=None, trace=False,
  replace=None, warm_start=False, **act_kwargs)` for a planning mind (a `MindCarry` carries
  `previous`, `action`, `trace` and `plan`; `Trace` holds `q_pi`, the term tree, the enumerated
  policies, the planner's own policy set `plans`, the inference `detail` and the round's
  `parameters`; under `warm_start=True` the planner, one that takes `init`, starts each round from
  the plan the last round acted on shifted one step, zeros first, a held node shifting once per
  decision), `sample()` for a
  process sampled forward from its System, or any `step(system, key, obs, carry, params)`. One
  value per variable per round: an action node is realised from its node's `params.actuator`
  kernel when the node decides, an emission by the step that owns it, and a reader reads a variable
  as it stands at its turn. A node whose control node is driven by another node's action steps
  after that action is realised in the round, so `"simultaneous"` runs the undriven nodes on the
  round's boundary and the driven ones after them, every view of a round taken from the home as
  the round began and every write-back applied at its boundary (two of one Dirichlet variable
  summed as deltas, two write-backs of one variable of another form refused, up front for two
  `plan(learn=...)` that reach it, at the boundary otherwise; live under
  `"sequential"` and `"async"`). The first call of every step has `obs=None` and
  is its reset. `with_mirror(system, params)` couples a System to its own mirror and so closes it.
  A modality may observe another
  component's action node, which the view leaves an ordinary observation. `System.sample_step`
  takes the value of a driven control node under its control node's name. **Clocks**: a stepped
  node whose view declares `params.durations` decides once per option; `clocks={node: rounds per
  unit}` converts the duration of the chosen level (`view.elapsed`) into rounds (1.0 by default; a
  product under one round or not a whole number is refused), the node's step,
  view, write-back and realisation are skipped on held rounds with its out-ports and the variables
  it drives standing, the first round always decides, and `Trajectory.decided` records which rounds
  decided. **The mirror per
  component**: `mirror(system, params, per_component=True)` and `with_mirror(...,
  per_component=True)` mirror a merged or coupled System as the merge of one leaf per component
  (no durations). A foreign state parent of a transition becomes a driven control node of the
  reader fed by an identity emission of the owner; a modality whose parents all belong to one other
  component is an emission of that component, and so is observed as the System observes it; a
  modality with parents in two or more components keeps a one-round lag under `"simultaneous"`
  (known limitation: per-use driven nodes are on the roadmap); a control node driven inside the
  System follows its driver when the mirror is sampled alone. A perceiver of another
  node's action node sees it as absent (`None`, handled through `present=`) in round 0 under
  `run`. **One engine**: `run` over a closed System is the only form of `run`, and `couple`
  takes components and bindings only. The forms of 0.19.0 that this replaced, and what each
  became, are listed in `design/couple-and-run.md` section 7.1.
  `design/engine-consolidation.md` chunk B; `composing-systems.md`.
- **Black boxes (v0.20.0)**: `black_box(ins={...}, outs={...})` (`hybrid_aif.composition`)
  declares an external process, an environment or a hand-written world, by its ports and their
  types alone (`(LEVEL, levels)` or `(FLOAT, width)`): a `System` with one control node per in-port
  (no action node, no reader), one emission per out-port (no parents, the static kernel
  `"black_box"`) and the types in `System.black_box`, with no factor and no table. `couple` binds
  its ports with `Identify` as any component's (types checked, an undriven in-port leaves the
  coupling open, a `Clamp` on one refused); `run` steps it with a custom step, a traced
  function as every step is (its outputs JAX arrays, checked against the port types and stored in
  one dtype: an integer level on a level port, a vector of the width, or one number for width 1,
  on a float port; host-side code on a traced value is refused, so hardware or I/O is driven from
  the user's own loop over the agent's faces, not by `run`), and
  `env_step(env, params=None, *, actions=None)` is that step for a positional environment (bitwise
  the environment `GenerativeEnv.wrap` steps on the same keys). Every face that needs the inside
  refuses a System that is or holds one, with a sentence: `plan()` and `sample()` as its step, a
  sliced step or view, a joint node over it, `mirror`, `with_mirror`, `as_env`, `sample_initial`,
  `sample_step`, `emit` and the inference, planning and learning faces. `describe` writes it under
  the new `relations.black_box` (`{"ins": [...], "outs": [...]}`), the step not being part of the
  document, and `build` rebuilds it exactly; a reader of 0.19.0 refuses a document holding one,
  and every other document is written and read as before. `description_length` prices its ports
  as declared structure (each out-port an emission of the graph code with its size code, an
  undriven in-port a control node) and lists its inside under `black_box:<component>`, every link
  unscored, outside `structure`, `parameters` and `total`, and `exact` `False`; a System of black
  boxes alone totals its ports' codes (`design/description-length.md` D3, notes of 2026-11-10). The survey world
  (`examples/survey_world.world_system`) is one: its placeholder tables are gone, `world_step` is as
  it was, and the runs are bitwise. `composing-systems.md`, "External processes: a black box".
- **Replicas and groups under `run`** (`design/batched-run.md`): `run(..., batch=B)` runs `B`
  replicas of a closed System by one program, replica `b` under `fold_in(key, b)` (or `key[b]`
  for a stack of keys). A replica is the unbatched run under its key up to float rounding:
  bitwise on the tabular fixtures under the simultaneous and sequential orders, and to the last
  place where the vmapped program fuses a step differently, which a long closed loop can grow
  into a different trajectory, so replicas compare with replicas. `per_replica=` names the
  inputs with a leading replica axis (the params, a node's seed in `carries`), `record=` the
  fields stacked over rounds, `chunk=` runs the scan in compiled chunks and `replicas_per_pass=`
  in host passes. Replicas run in parallel only across devices, and a CPU host has one unless
  `XLA_FLAGS=--xla_force_host_platform_device_count=N` is set before jax is imported. A tuple
  key of `steps`, `steps={("agent.rover1", "agent.rover2"): step}`, steps copies of one leaf by
  one vmapped call of the step. Every round is one compiled `lax.scan` from the reset, so a
  check of a value inside it cannot raise and is recorded in `Trajectory.faults` (a write-back
  that was not applied, a level out of range); `Trajectory.timing` holds the compile and scan
  times and the device count; and a slot whose variable has no value yet in round 0 is handed a
  `Maybe(value, present)`.
- **Float precision follows the model** ("Float precision" in `api/system.rst`): the package
  computes in the float dtype of the arrays it is given (at least float32), arrays of different
  dtypes compute in the wider where they meet, and nothing is narrowed implicitly, so a 64-bit
  model runs in 64-bit under JAX's 64-bit mode. `cast(tree, dtype, where=None)` moves the float
  arrays of any tree (params, beliefs, one distribution, a network) to float32 or float64, and
  `SystemParams.cast` is the same call on the params. A neural network computes in the dtype of
  its weights (`dtype=` on its constructor chooses the dtype they are drawn in), and a replay
  buffer stores in the dtype it was declared with. A model with parts in different float dtypes
  runs in the wider one, and `run` settles the dtype of each value it carries before its loop.
- **Shipped to robots**: the downstream coverage agent (EFE-driven coverage
  at tuned-heuristic parity with the hand-tuned coefficients removed;
  stage-2 learns localization noise online).
- **Integration underway**: the downstream mission executor — AIF task
  selection + recovery (retry/skip/escalate emergent from the term
  tree) against its policy sockets, using v0.5 `merge`.
- **Amortization program, R-AIF replication**: R-AIF's `tiny`
  architecture is declared, scores G over its own beliefs, learns, and its
  module tree is proven theirs leaf for leaf by execution
  (`experiments/raif-mountain-car/module-correspondence.md`). On state-based
  Mountain Car, 8 seeds per side to 2M steps match the oracle on the acceptance
  windows (best-200k −69.1 against −68.7, last-500k −73.0 against −73.2, SR
  0.99 on both) and in trajectory shape; the pre-registered stopping rule ends
  inconclusive at a −1.0 point difference, 95% CI [−3.2, +1.0], smaller than
  the per-seed spread (`experiments/raif-mountain-car/acceptance-report.md`).
  Debt the arc introduced is tracked in `design/amortization-debt-ledger.md`.
- **Package tiers** (v0.7, re-cut v0.9): engine vs. `hybrid_aif.reference/`
  (declared reference models, concrete environments, fixtures), with
  the one-way import rule enforced by a test.

4,358 tests (4,348 in the default selection; `-m notebook` and `-m slow`
are opt-in); ruff-clean; the executed notebooks (`examples/demo.ipynb`,
`examples/objectives_a_la_carte.ipynb` — one declared T-maze under five
objectives, `examples/hide_and_seek.ipynb` — a prey and a predator coupled
through blankets, each objective swapped one line at a time) are maintained
exhibits and an adoption gate. MIT.

**Composing a new System** — constructor table, shape rules, the factor ×
modality family matrix, the canonical loop with its real return arities, and
how to read the term tree: `docs/composing-systems.md` (added 2026-09-18).
