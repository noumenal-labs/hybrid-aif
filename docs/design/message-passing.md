# Message passing: one account of a tick

*Draft of 2026-12-03, prepared for a design round; first rulings 2026-12-04 (Alex), collected
under "Rulings" below. A recommendation without a ruling is still a proposal. Decisions already
taken in other records are listed at the end and are not reopened here.*

## Why this round

A tick of `infer_states` runs several update schemes, each added for a local reason:

- a mean-field sweep among categorical factors (`num_iters` synchronous iterations);
- exact conditioning of a Gaussian or mixture factor on a linear-Gaussian modality;
- exact conditioning inside a *cluster*: a mixture factor held jointly with its categorical
  mode parents as `q(z) q(c | z) q(x | z)` (mixture-filtering.md D3);
- an exchange of marginals between clusters and their parents at the end of the tick, repeated
  for `num_iters` undamped rounds where clusters are joined in a loop;
- linearised updates for neural likelihoods, and recognition messages after all modalities.

The loop exchange was built in reaction to a case that came up during the cluster work, and a
review then found that it can fail to converge without saying so. Patching that alone (a
damping constant, a residual) would tune one scheme of five without a common account. This
round asks for the common account first. It is also the inference half of the roadmap item
"Generic message-passing layer: `infer(query, clamped)`" (project-brief.md, open question 13),
whose constraints it takes as given: node dispatch resolves at trace time, schedules are
static, and a node update is a (prepare, step) pair.

## The frame

The frame is the one predictive-coding-reading.md already uses: the *constrained Bethe free
energy* on the model's factor graph (Şenöz, van de Laar, Bagaev and de Vries, "Variational
Message Passing and Local Constraint Manipulation in Factor Graphs", Entropy 23(7), 2021). The
Bethe free energy is a sum of local free energies, one per factor node over the joint belief
of the variables it touches, minus the entropies of the variables counted more than once.
Message-passing algorithms are its stationary points under local constraints on those beliefs:

| Local constraint on a node's belief | Algorithm it gives |
|---|---|
| none (the belief is a full joint over the node's variables) | belief propagation, exact on a tree |
| the belief factorises over the node's variables | mean-field variational message passing |
| the belief factorises into groups of variables | structured variational message passing |
| the belief has a fixed form (a Gaussian, a point) | moment matching, Laplace, EM |

Background for the loop questions: Yedidia, Freeman and Weiss, "Constructing Free-Energy
Approximations and Generalized Belief Propagation Algorithms", IEEE Trans. Inf. Theory 51(7),
2005 (belief propagation's fixed points are the Bethe free energy's stationary points; larger
regions give better approximations and exactness when the region graph has no cycle); Dauwels,
"On Variational Message Passing on Factor Graphs", ISIT 2007 (variational and other messages
mixed on one graph).

## What was measured

Scripts and outputs are in the session's scratch directory (`mp_round/exp/`,
`mp_round/inventory.md`); they are not in the repository. Models: the two-cluster loop of
`tests/test_mode_cluster.py`, and rings of three clusters `x:(g,a)`, `w:(a,b)`, `v:(b,g)` with
coupling strength `s`, *consistent* or *frustrated* (one coupling contradicts the other two
around the ring). Exact values are by enumeration.

**E1. The end-of-tick exchange is sequential belief propagation, exactly.** When the closing
pass starts, with `ψ_f(c_f) = Σ_z q(z) q(c_f | z)` the table of cluster `f` over its parents,
`q_g` the belief of parent `g`, and `W_fg` the marginal of `ψ_f` for `g`, the exact joint over
the parents is

    p(c, y) = exp(E_pre) · Π_f ψ_f(c_f) · Π_g q_g(c_g) / Π_(f,g) W_fg(c_g)

(`E_pre` the evidence accumulated before the pass; verified to 5e-15 in the log evidence on
all seven models). Each absorb-and-publish step preserves this product. One full round equals
one sweep of textbook sequential belief propagation on the factor graph with a factor
`ψ_f / Π_g W_fg` per cluster and a factor `q_g` per parent (agreement to 5e-16 after 1, 2, 5
and 20 rounds). The continuous state plays no part in the exchange.

**E2. On a loop that converges, the reported evidence is already the Bethe value.** The sum of
every absorption normaliser from the start of the closing pass equals minus the Bethe free
energy at the fixed point (derived, and checked to 1e-12). The library omits the normalisers
of the settling rounds, which are below 1.5e-9 on converging loops and 0.82 nats on the one
that does not converge.

| Model | Exact log evidence | Reported minus exact | Parent-marginal error | Rounds to converge |
|---|---|---|---|---|
| two-cluster loop | −2.4937 | −2.5e-3 | 2.9e-3 | 3 |
| consistent ring, s = 0.6 | −8.4585 | +3.2e-4 | 3.2e-4 | 4 |
| consistent ring, s = 0.95 | −10.8341 | −1.6e-3 | 1.6e-3 | 6 |
| consistent ring, s = 0.999 | −10.9782 | −4.9e-3 | 4.9e-3 | 6 |
| frustrated ring, s = 0.6 | −7.1164 | +3.6e-4 | 3.6e-4 | 4 |
| frustrated ring, s = 0.95 | −8.8006 | +3.8e-2 | 3.6e-2 | 16 |
| frustrated ring, s = 0.999 | −12.6629 | +3.21 at 16 rounds; +2.38 converged | 0.48 | 662 |

The errors on converging loops are the Bethe approximation's own, not an implementation
artefact. Each model has one fixed point (20 random starts each).

**E3. Damping the published beliefs converges to a wrong point.** Mixing a parent's old and
new log-belief while leaving the cluster's table as absorbed breaks the product of E1: the
iteration settles in agreement with itself on a different problem (beliefs off by up to 0.48,
the Bethe value by up to 3.1 nats). Damping the *messages* (factor to parent) keeps the fixed
point and cuts the frustrated ring at s = 0.999 from 380 rounds to 63 to 171, but needs a
stored message per cluster-parent pair, which the library does not keep.

**E4. Solving the loop exactly is small.** The exchange is a discrete problem over the parents
on the loop. Its exact solution is one contraction over a table with one axis per such parent:

| | separate cluster tables, Σ K_f M_f | exact region over the loop's parents, Π \|g\| |
|---|---|---|
| two-cluster loop | 1,152 | 24 |
| ring | 96 | 8 |

The contraction was done on tables taken from the library and matches the enumeration to
4e-16; the sizes are counts. Not built or measured in the library: each cluster would then
absorb the exact joint of its own parents, a message over its configurations instead of a
product of marginals, so the region need not contain the mixture components. The region grows
as the product of the sizes of the parents on the loop.

**E5. Unrolled gradients converge with the beliefs.** The gradient of a parent's posterior
probability through a fixed number of rounds reaches the finite-difference floor after 1
round on the two-cluster loop, 4 on the consistent ring at s = 0.95, 16 on the frustrated
ring at s = 0.95; on the frustrated ring at s = 0.999 it is 36% off at 16 rounds and changes
sign with the count.

**E6. Minus the reported free energy is not always a lower bound.** `InferenceDetail` says it
bounds the log evidence from below. With categorical factors coupled by tabular modalities
(a mean-field sweep that is not exact) followed by a Gaussian modality, 30 seeds per model:

| Model (`a` a mode parent of `x`; `b`, `c` other categorical factors) | reported minus exact, min | max | seeds above zero |
|---|---|---|---|
| tabular on (a,b), tabular on (b,c), then Gaussian reading a | −8.47 | −3.9e-6 | 0 |
| tabular on (b,c), then Gaussian reading b, Gaussian reading (a,c) | −13.77 | +0.022 | 4 |
| tabular on (a,b), (a,c), (b,c), then Gaussian reading (a,c) | −1.87 | +0.30 | 5 |

The cause is that the total is a mean-field free energy of the tabular part plus conditional
log evidences of the later modalities taken under the mean-field belief, and a conditional
evidence under an approximate belief can exceed what the mean-field slack allows. The large
negative values have not been examined.

**E7. The sweep's start, and its convergence (measured 2026-12-04).** Starting the mean-field
sweep from the priors in place of uniform beliefs was tried in the library and withdrawn: one
test fails (`test_an_emission_over_two_parents_is_the_mean_field_fixed_point`: after 64
iterations the beliefs are not a fixed point, off by 0.99), and nothing else in the suite
moves. On 2,000 random models of two categorical factors under one shared modality, 64
iterations:

| Sweep | not at a fixed point | error in a marginal against the exact one, median | mean |
|---|---|---|---|
| all factors at once, from uniform (the library's) | 9.6% | 0.0107 | 0.120 |
| all factors at once, from the priors | 9.5% | 0.0116 | 0.141 |
| one factor at a time, from uniform | 0% | 0.0101 | 0.087 |
| one factor at a time, from the priors | 0% | 0.0107 | 0.108 |

From the priors the result is closer to exact in 3.8% of the models and farther in 7.0%. The
start is therefore not the defect; that the sweep updates every factor from the previous
iterate is, where the coupling is strong: it can alternate between two states and never
settle, and nothing reports it. The models here include strong couplings on purpose, so 9.6%
is not a rate to expect in use. project-brief.md records the sweep's all-at-once form as a
design invariant (it makes batching shape-identical factors a pure rewrite).

**E8. After M2 (b) (measured 2026-12-04).** With the settling rounds' normalisers counted, the
reported evidence equals the Bethe value at the sum-product fixed point to 6e-13 on all seven
loop models wherever the rounds have converged. On the ring that has not converged at 16
rounds the report is 0.075 from the Bethe value (0.82 before) and 2.46 above the exact
evidence (3.21 before).

## What a tick does today, in the frame

In execution order (file and line references are in the inventory):

| Step | Belief constraint it corresponds to | Exact given its inputs? | Enters the reported free energy as |
|---|---|---|---|
| a plain prior enters a cluster, reduced if it does not fit | fixed form (a mixture of `mixture_k` components) | no, when reduced | nothing |
| discrete evidence on two or more parents of one cluster is written into the cluster | none: the cluster holds the joint | yes | a log evidence |
| mean-field sweep among categorical factors, from uniform, `num_iters` iterations | factorised over categorical factors | no, with coupled factors | a mean-field free energy, given the evidence above |
| linear-Gaussian modalities in declaration order | none within a Gaussian or cluster belief | yes, before reduction | a log evidence under the belief at that point |
| a switching modality on a factor outside a cluster | exact joint, then projected to marginals | no | a log evidence; the projection's loss is not recorded |
| neural likelihoods | fixed form, linearised at the running belief | no | a bound on the linearised model |
| recognition messages | fixed form | no | message normaliser and expected log message |
| mixture reduction after each growth | fixed form | no | nothing |
| closing pass between clusters and parents | none on a tree; Bethe on a loop (E1) | yes on a tree | normalisers, except the settling rounds' |

Two structural facts follow. First, the tick is one forward pass: nothing re-runs the sweep
after continuous evidence has moved the mode parents, so a categorical factor coupled to a
mode parent only through a tabular modality in the sweep does not see that evidence. Second,
the reported total is three kinds of quantity added together (exact log evidence, mean-field
free energy, conditional log evidence under an approximate belief), and which one a model gets
depends on its structure.

## Rulings (Alex, 2026-12-04)

- **M1: (a).** The constrained Bethe free energy on a Forney-style factor graph is the account
  of record. Alex's earlier work gave such graphs a JSON grammar with a sub-language for the
  constraints; whether some constraints (normalisation) are implicit is left for later.
- **M2: (a) and (b) now, (c) after, provisionally,** to be confirmed with M7. Built
  2026-12-04 (E8).
- **M3: the recommendation as amended.** The discrete problem is lifted out; the step that
  solves it is swappable; the first kernel targeted is of the PGMax kind; a simpler kernel for
  small problems may be proposed and built as well (see "Kernels" under M3).
- **M4: measure first.** Alex expects the general case to need a loop with the number of
  iterations as a parameter.
- **M5: (a),** on the recommendation.
- **M6: (a) as an intermediate step.** With it, a question for the whole round: until when is
  the full treatment deferred, and why (see "Sequence" at the end).
- **M7: the catalogue is agreed,** with Alex's position that the contract is close to uniquely
  determined for exponential-family nodes: a message from a factor to a variable in natural
  parameters, a message from a variable to a factor as expected sufficient statistics, and per
  node family a product of marginals, an entropy, and the like. Open to revision.
- **M8: the sweep's start was to go in now; withdrawn on the measurement (E7).** The other
  seams wait for the new machinery.
- **M9 (opened 2026-12-04, replacing M4): one notion of schedule at both levels.** Alex: the
  scheduling of message passing should not be a different thing from the scheduling `run`
  offers; using the same options and mechanism across scales "is certainly right"; what else is
  then unified is open, and the matter is speculative beside finishing the mode-mixture work.
  How the two timescales relate is not ruled on and carries no requirement yet; it gets a
  round of its own. Nothing is built.

## Decisions to walk

### M1. Is the constrained Bethe free energy the account of record?

*Situation.* predictive-coding-reading.md reads the backends this way already, and system.md
cites the same paper for deterministic nodes. No record says that every update in a tick must
be stated as a constraint choice, or what the constraint of each existing update is.

*Options.* (a) Adopt it: each update names the factor node, the variables, and the constraint,
as in the table above; a new update is admitted with that statement. (b) Keep per-feature
accounts and treat the frame as commentary.

*Stakes.* Under (a), "which variables are held jointly" is the constraint itself and has one
home (M6), and the generic layer's node contract (M7) is the stationarity condition of a
constrained node. Under (b) the next unexpected interaction is again solved locally.

*Recommendation.* (a).

### M2. What should a tick report as its free energy?

*Situation.* E6: the documented lower bound does not hold in general. E2: on cluster loops
the reported value is the Bethe value up to the omitted normalisers of the settling rounds.

*Options.* (a) Correct the documentation only: say what the total is in each regime and that
it is a bound only where every update after the sweep is exact. (b) In addition, count the
settling rounds' normalisers, so that on a converged loop the report *is* the Bethe value
(a number moves only where the rounds have not converged). (c) Redefine the report as the
constrained Bethe free energy evaluated at the returned beliefs: one objective for every
model. This changes numbers wherever a sweep is followed by continuous evidence, and needs
the entropy and expected-energy terms of each node at the final beliefs.

*Stakes.* The report is what gradient learning of neural likelihoods differentiates and what
model comparison reads. (c) is the principled end state and a real build; (a) and (b) are
small and do not foreclose it.

*Recommendation.* (a) and (b) now, as one small commit; (c) as the target the generic layer
is designed against, decided when M7 is.

### M3. What happens on a loop of clusters?

*Situation.* E1 to E4. Loopy belief propagation is what runs. It is accurate to 1e-3 or so on
mild loops, wrong by 0.48 in a marginal on a strongly frustrated one even when converged, and
at the default 16 rounds it may not have converged, silently.

*Options.* (a) Keep the exchange; report the remaining disagreement in `InferenceDetail`;
count rounds separately from the sweep's `num_iters`. (b) As (a), plus damping. By E3 this
must be damping of messages, which means storing one message per cluster-parent pair in the
loop's carry. (c) Solve the loop exactly: contract the cluster tables over the parents on the
loop (E4) and let each cluster absorb the joint of its own parents. Exact for any coupling,
no rounds, no convergence question, differentiable without unrolling. The table has one axis
per parent on the loop, so it needs a static size limit, with (a) as the fallback above it.
(d) Refuse loops of clusters.

*Stakes.* (c) removes the approximation in the cases seen so far at a cost below that of the
clusters themselves; it is also the first instance of a region larger than one factor's
belief, which is what a declared structured factorisation would generalise. (b) improves
convergence speed but not the fixed point, which is the larger error on hard loops.

*The discrete problem can be lifted out.* While the clusters settle no evidence arrives, and
absorbing a parent's belief only reweights the parent configurations: a cluster's component
weights given a configuration, and its Gaussians, stay as they are. So the loop is a discrete
problem over the parents alone, in three steps: extract one log-table per cluster over its
parents' configurations, with the parents' beliefs; solve that discrete factor graph; reweight
each cluster once with the result. (c) and the iterative options differ only in the second
step, and no continuous quantity enters it. Not built; the extraction is what E4 did by hand.

*Scale (Alex, 2026-12-04).* The second step is not to be designed around the small models
measured here. Above the limit of the exact solve it is a discrete sum-product kernel of the
kind PGMax implements: flat log-space message arrays, every message updated in parallel, a
factor-to-variable message obtained by subtracting the variable's own message from the
factor's total, damping of messages. Alex's experience is that beating exact elimination
(pgmpy) for speed takes nearly that architecture in full, so when the kernel is built it is
benchmarked against PGMax directly. Stored messages then live in the kernel and nowhere else.

*Recommendation.* The three-step shape, with the extracted problem a plain discrete factor
graph. Second step: (c) below a static limit on the region's size. Above it, the existing
exchange with its disagreement reported (a) until the kernel exists, then the kernel; no
damping of beliefs at any point (E3). When to build the kernel is a separate decision.

*Kernels (proposal, 2026-12-04).* One interface: a discrete factor graph in (log-tables, each
over a few variables, and the variables' unary log-beliefs); out, each variable's belief, each
table's reweighting, an estimate of the log partition function, and the largest disagreement
left. Three kernels fit it. (1) Exact contraction: one `einsum` over the region, for regions
under the size limit. (2) Sequential sum-product with a stored message per table-variable
pair and one contraction per table: a few dozen lines, with message damping and the
disagreement reported, for graphs of tens of tables. (3) The PGMax kind, for large graphs,
compared against PGMax when built. PGMax itself can be slower than exact elimination on very
small models (Alex), which is the case for keeping (1) and (2).

### M4. Is a tick one forward pass?

*Situation.* The order is: evidence written into clusters, the sweep, Gaussian modalities in
declaration order, recognition, the closing pass. Evidence that reaches a mode parent after
the sweep does not reach categorical factors coupled to it only inside the sweep. `num_iters`
counts both the sweep's iterations and the loop rounds, and composition classes it as a
planner field.

*Options.* (a) Keep one pass; document it as the schedule; separate the two counts. (b) Add a
static number of outer passes (sweep, continuous evidence, closing pass, repeated), default
one. (c) Treat the categorical factors of the sweep as one more region that the closing pass
exchanges messages with.

*Stakes.* (b) and (c) change numbers in models with both kinds of coupling. The size of the
effect has not been measured; without a measurement there is no case for either.

*Recommendation.* (a) now. Measure the effect on a model with both couplings before
considering (b).

*Folded into M9 (2026-12-04).*

### M5. How is a tick differentiated?

*Situation.* E5. Every loop in a tick is a fixed count, unrolled. Under M3 (c) the cluster
loop disappears wherever the region fits.

*Options.* (a) Keep unrolling. (b) Differentiate at the fixed point (implicit function
theorem) for the sweep and any remaining rounds.

*Recommendation.* (a). Revisit only if M3 (a) remains in common use on hard loops.

### M6. Where is "held jointly" stated?

*Situation.* `mode_cluster_parents` is the one function that derives which variables a belief
holds jointly, from the model's structure. One consumer added this week re-derives it from
the belief's type. Alex's direction (2026-12-02): a declared structured factorisation may one
day be part of the model specification; do not build that interface unasked.

*Options.* (a) Keep the derivation, make every consumer call it, and give its result the shape
a declaration would have (a set of groups of variables per factor node), so that a later
declared form replaces the derivation and nothing else. (b) Introduce a declared form now.

*Recommendation.* (a). Under M3 (c) the loop region is a second kind of group and belongs in
the same statement.

### M7. What is a node's contract in the generic layer?

*Situation.* The roadmap item asks for a registry of node updates returning (prepare, step).
The objectives registry has that split already; inference dispatches by `isinstance` chains.
The cluster's functions (absorb, condition on continuous or discrete evidence, grow, extend
and sum out a parent, marginals) are close to a complete local update set for one structured
node. The distributions' natural-parameter interface exists and no inference path uses it.

*Options.* (a) Record the contract now in terms of today's functions, without building: for
each node family, the messages it accepts and emits, their parameterisation, and its
contribution to the free energy of M2 (c). (b) Leave it to the layer's own design round.

*Stakes.* Open question 13 (whether the generic layer becomes the primary interface) stays
open either way. (a) guards against this round fixing a message convention the layer must
then break.

*Recommendation.* (a), as an appendix to this record once M1 to M3 are settled.

### M8. What is out of this round?

Found in the inventory and proposed as *noted, not addressed here* unless pulled in:

- parameters enter a tick on three footings: expected log for Dirichlet tables, plug-in head
  and noise for linear-Gaussian observations of a state, a Student-t predictive for a learned
  emission over categorical parents (the first split is parameter-learning.md D2; the third
  was not found in a record);
- transition counts pair two filtered marginals while process noise uses the smoothed pair
  (parameter-learning.md D4);
- the same discrete evidence on several parents is treated three ways: mean-field in the
  sweep, exactly in a cluster, exactly then marginalised in a sophisticated-planning branch;
- prediction moves categorical factors by products of marginals even where a cluster holds
  two of them jointly; a planning branch updates a cluster's parents one step before the
  cluster;
- the sweep starts from uniform, not from the prior;
- three reduction rules inside inference.

### M9. One notion of schedule, at two grains

*Situation.* `run` orders nodes within a tick by `tick_order`: `"simultaneous"` (every node
reads the round's start), `"sequential"` (each reads what stands, in a derived order) or
`"async"` (sequential in a fresh random order each round). Inside one inference call the
order is fixed per stage and `tick_order` does not reach it: the mean-field sweep is always
simultaneous for `num_iters` iterations, the Gaussian modalities run once in declaration
order, the closing exchange is sequential. E7: the simultaneous sweep can alternate between
two states and never settle. The same 2,000 models, with damping (each factor's new
log-belief mixed with its previous one, which keeps the fixed points of a mean-field sweep)
and a random order:

| Sweep | not at a fixed point, 16 iterations | 64 iterations | mean error in a marginal, 64 |
|---|---|---|---|
| simultaneous (the library's) | 10.6% | 9.6% | 0.120 |
| simultaneous, damping 0.3 | 4.1% | 1.9% | 0.078 |
| simultaneous, damping 0.5 | 6.4% | 0.4% | 0.073 |
| sequential | 0.2% | 0% | 0.087 |
| random order | 0.4% | 0% | 0.094 |

Why the damped simultaneous sweep ends closer to exact on average has not been examined.

*Proposal.* A schedule is an order over update units and a count. `run` applies one to nodes,
once per tick; inference applies one to message updates, for a number of iterations inside a
tick. The three orders are the same at both grains, with damping as an option of the
simultaneous one. The kernels of M3 take the same schedule.

*Two grains (Alex, 2026-12-04; nothing here is a requirement).* An observation needs a
settling period after it enters, so a tick holds many message updates. Two things Alex holds
with some confidence: the same orders should be on offer at both grains, and stating a model
should not require thinking about how the grains relate. Stating that relation may still be
possible, and useful, in some models.

Open, for a round of its own with the considerations for and against aired:

- Whether the temporal machinery that already declares models (layers at different
  timescales) can or should also separate the timescale of inference from that of message
  passing. It would be the self-consistent form; whether it is the right engineering is not
  clear.
- Whether observation is always coarser than message passing. Alex offered the picture of
  message updates as operations on microstates and an observation as a macroscopic event (the
  events at a colour's frequency against a pixel value arriving at the camera's rate) as an
  illustration, not a claim. The other case is a system that goes on observing and acting
  while its message passing settles, so that beliefs are read and evidence enters before a
  fixed point is reached.
- How much the relation between the grains must be tuned per situation, and so how flexible
  it must be.

*How the grains relate (round of 2026-12-07 and 08; Alex: "this makes sense", to be recorded).*
Three options were aired: (a) message passing nested in a tick, with an order and a count;
(b) message passing as its own clocked layer, messages carried between ticks, so that a system
observes and acts before its message passing has settled; (c) as (a), with the message state
explicit, so that it can be returned from one tick and passed into the next.

- *The account.* A schedule is recursive: an order over update units and a count, where a unit
  may itself be a schedule. A node stepped by `run` is a unit whose own update is a schedule
  over its factors, so `tick_order` and the sweep's order are one notion at different depths,
  and a timescale is a count, set by hand or by a rule. There is no named message-passing
  layer. An observation is a message from a clamped edge (Alex), which agrees with
  nesting-and-coupling.md N8: what crosses between nodes of `run` is a sample. A node stepped
  by `run` is not a factor-graph node: it is a System component with a step, and the step
  also does what is not a message (it samples an action, writes learned parameters back,
  advances the time slice).
- *What stays special is the time slice, not message passing.* After a tick the posterior
  becomes the next slice's prior and the old slice receives no more messages. Acting before
  settling therefore needs a window of slices in the graph, which is a different engine. That
  is what (b) comes to; it is not built, and is taken up only if a model needs it.
- *What is built.* (a): the sweep takes an order and damping, both fixed at trace time
  (project-brief.md: schedules stay static). Damping is the remedy for the cycling of E7 that
  keeps shape-identical factors stacked in one update. Of (c), one piece: the message state is
  explicit in the kernel interface of M3 and nowhere else, and a warm start from the previous
  tick's messages is measured there before messages are carried anywhere else. A warm start
  saves nothing unless the count drops with it. The start of the sweep from the prior (E7,
  withdrawn) measured accuracy, not the iterations to converge, so it does not settle this.
- *What is not built.* One uniform unit for every update: the specialised routes (fused
  leaves, hoisted tables, the (prepare, step) pair) are where the speed is. It waits for open
  question 13 of project-brief.md. A sequential or random order over factors serialises the
  stacked update, and a count set by a tolerance is a `while_loop`, which is not
  differentiated in reverse (M5) and under `vmap` runs every batch member as long as the
  slowest.
- *Gate.* With default settings the computation is today's, and timings on the existing
  benchmarks are within noise.
- *Noted.* arXiv 2605.29467 (Lukashchuk et al. 2026: five node types closed under variational
  message passing, run on RxInfer) was read for what it would ask of M7. Three allowances: a
  message outside the family of the edge's belief (the marginal is then a projection, found by
  an inner iteration, and the node's contribution depends on the receiving edge's own belief);
  nodes that read messages where mean-field nodes read marginals (deterministic nodes); an
  inner solve per edge, which in the account above is one more depth of schedule. Nothing is
  built for it.

Still open in M9: the sweep's default order.

*What it touches.* project-brief.md keeps the simultaneous sweep as an invariant because
shape-identical factors can then be stacked into one update. Simultaneous with damping keeps
that as it is; a sequential order keeps it where factors sharing no modality are updated
together. hybrid-system.md D2 declined a `Schedule` type for per-step weight schedules and
left "within-step cycles / iterative message passing" to the factor-graph question, which is
this one, so nothing there is contradicted. The former M4 (outer passes over sweep, continuous
evidence and closing exchange) becomes a question of this schedule's count.

*Open.* The default: simultaneous undamped is today's and the one that cycles, and any other
default moves numbers in coupled discrete models, the pymdp parity tests included. What else
is unified with the schedule, and the round on the two grains above. Not for now: the mode-mixture work is finished first.

## Records this round does not reopen

mixture-filtering.md D1 to D3 and its note of 2026-12-03; hybrid-system.md D1 to D3 (dispatch
by declaration type, the within-step order, "no schedule abstraction"); parameter-learning.md
D2, D4; nesting-and-coupling.md N1, N8 (beliefs do not cross a blanket); recognition-
beside-analytic.md R3 to R5, L5; per-variable-infogain.md V4 (the (prepare, step) discipline);
project-brief.md, the synchronous sweep as a design invariant. M4 (b) and (c) would touch
hybrid-system.md D2 and the sweep invariant, and are flagged as such.

## Sequence (proposal, in answer to M6)

Nothing in the measurements argues for deferring the full treatment far. What argues for an
order is that each step is checkable against the one before:

1. The release now queued (the mode-joint belief, the counts, this round's M2).
2. M3: the lifted discrete problem, kernels (1) and (2), every loop model above as a test.
3. M7: the node contract written against today's functions, in Alex's convention, and M6: one
   statement of what is held jointly, in the shape a declaration would have.
4. M2 (c): the constrained Bethe free energy evaluated at the returned beliefs, per node.
5. The generic layer of project-brief.md (`infer(query, clamped)`), with the grammar for
   graphs and constraints, at which point open question 13 (whether it becomes the primary
   interface) is decided. Kernel (3) when a model needs it.

Steps 2 to 4 change no interface; step 5 does, which is the one reason to hold it until the
others have fixed what a node must provide.
