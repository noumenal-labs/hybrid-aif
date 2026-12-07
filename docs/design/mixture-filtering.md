# Mixture filtering design — workstream C, phase 1

*Status: confirmed (Alex, 2026-07-23; D2 per this section's concrete
unpacking, D5 per the better-model criterion). Grounded in
`de-risk-report.md` §2 (Runnalls/IMM recipe, KT bounds) and
`hybrid-system.md` (whose D3 scope guard this lifts). Build is planned as
a post-reset fan-out; this doc is the agents' brief.*

## The point

v0.2's hybrid System *imagines* mixtures but cannot *perceive* them:
`infer_states` refuses evidence on mixture-carried factors. Closing that
gives the library's thesis end-to-end — a closed-loop agent over a
switching world — and unlocks the true hybrid epistemic term (info gain
about continuous state through observations), which the terms note in
`hybrid-system.md` deferred.

## D1 — Gaussian-sum conditioning (exact, K unchanged)

New kernel `condition_mixture(m, H, c, R_chol, y) -> (MixtureGaussian,
log_evidence)`: per-component Kalman `condition` (existing kernel) plus
the weight update `log w'_j = log w_j + log N(y; H mu_j + c, H Sigma_j
H^T + R)`, renormalized; `log_evidence` is the logsumexp — the integrated
evidence, exact. Conditioning never changes K. Dead (padding) components
stay dead (`-inf + finite = -inf`); the padding-invariance battery
extends to this kernel.

## D2 — Mode-aligned reduction (the IMM convention)

New per-System static: `mixture_schedule: Literal["runnalls",
"mode_aligned"] = "runnalls"` — the choice of how grow→reduce compresses,
defaulting to today's v0.2 behavior (backward compatible). Concretely, on
the switching demo (M=2, k=4) each step grows 4×2=8 components:
`runnalls` merges 8→4 greedily *anywhere*, so a merged component can
blend left- and right-mode children — best compression, fine for pure
imagination; `mode_aligned` partitions the 8 by producing mode and runs
Runnalls *within* each group (4→2 per mode; `mixture_k` a multiple of M),
so slots stay mode-owned forever. That bookkeeping is what filtering
needs: per-mode evidence is the posterior mass of that mode's slots, a
quantity a cross-mode merge destroys. It is a *System static* (not a
per-call flag) because the schedule determines what the carried belief
means — prediction, planning rollouts, and filtering must agree on it.
Cost: worse compression at equal k (cross-mode merges forbidden) —
quantified by the §2(iv)-style ranking-fidelity test, which settled the
de-risk report's unconfirmed-IMM open question empirically: **mode-owned
slots are not free.** On the switching demo (M=2), `mode_aligned` at the
demo's tuned k=4 has bound-midpoint error (0.82 nats) exceeding the
inter-policy gaps and flips mid-table ranks; at k=8 (~2× budget) all
three rankings (mode_aligned, runnalls, exact) agree (errors 0.051 /
0.028 nats). Rule of thumb recorded in the test: under `mode_aligned`,
budget ~2× the runnalls-tuned k. Whole-mixture mean/cov are preserved
either way. No argmin across modes → the gradient-friendliness the
report promised.

## D3 — infer_states over mixtures (one structured sweep)

For an LG modality observing a mixture-carried factor:

- factor posterior: `condition_mixture` on the (predicted) prior — exact. Where the factor has
  declared discrete mode parents (the state factors its transition switches on, its *own mode
  parents*) and the schedule is `mode_aligned`, the factor is a *cluster*: it holds one joint
  over its component index `z`, the joint configuration `c` of those parents and its state `x`,
  `q(z, c, x) = q(z) · q(c | z) · q(x | z)`, as a `ModeMixtureGaussian` whose `mode_log_probs`
  is `log q(c | z)`. The state and the configuration are independent given the component; that
  is the one conditional independence the belief asserts. A component born of a prediction or
  of a switching update has a definite configuration (a one-hot `q(c | z)`); a belief
  independent of the modes has `q(c | z) = q(c)` for every component. Each own parent `g` is
  also a categorical factor with a belief `q_g` that other updates read and write, and the two
  are kept in agreement by messages: after an update of the cluster each parent in its table
  takes the cluster's marginal, and a parent whose belief has moved since is absorbed by the
  cluster as discrete evidence `ℓ(c) = Π_g q_g(c_g) / W_g(c_g)` (`W_g` the cluster's marginal
  for `g`; a level the cluster gives no mass contributes zero), whose log normaliser enters the
  tick's log evidence. With one moved parent the normaliser is zero where every level with
  belief has mass in the cluster.
- the updates of a cluster are each one step of Bayes on that joint. A Gaussian modality
  multiplies `q(z)` by each component's evidence and conditions `q(x | z)`. A switching
  Gaussian modality scores each (component, configuration) pair with `q(c | z) > 0` under the
  modality mode that configuration reads, and each pair becomes a component with a definite
  configuration; a parent of the modality outside the factor's own is appended to the table at
  its belief and stays there for the rest of the tick, so later evidence on the state reaches
  it, and is summed out at the end of the tick. Discrete evidence that ties an own parent to
  another state factor (a tabular modality, an emission, a neural table without a continuous
  parent) leaves the mean-field sweep and multiplies the joint, `q(z) ← q(z) Σ_c q(c | z) ℓ(c)`
  and `q(c | z) ∝ q(c | z) ℓ(c)`, before the sweep runs; the sweep then reads the clusters'
  marginals as its priors and the clusters absorb what it moved. Evidence on a single own
  parent stays in the sweep, where it is exact. At the end of the tick every cluster absorbs
  the parents that moved after its last update and every parent takes its cluster's marginal.
  Where the clusters and the discrete factors they exchange messages with form a tree, the
  parents' posteriors, the factor posteriors and the total log evidence are the exact joint's
  (`tests/test_mode_cluster.py`, against enumeration). What is not exact: clusters joined in a
  loop (two clusters sharing two parents, or both appending one outside parent), which exchange
  marginals for `num_iters` rounds (at least one), undamped: an approximation, in agreement
  once the rounds have converged, which two to four rounds do on the loops tested and which
  near-deterministic tables that contradict each other around the loop do not within the
  count (the result then depends on the count and the order). The reported evidence on a loop
  is that of the tick's updates in order with the normalisers of every message of the closing
  exchange, the rounds' included: the exchange is sum-product, so once it has converged the
  total is the Bethe approximation's value (docs/design/message-passing.md, M2), and before
  that it depends on the count; a discrete modality
  between two factors neither of which a cluster owns, which is the mean-field sweep's (a
  mixture factor with no mode parents of its own read by one or more switching modalities
  through a cluster's parents is exact on a tree with later evidence on either side: the note
  of 2026-12-03, *A factor read through a cluster's parents*; a factor read through parents no
  cluster holds is updated as before that note); and any reduction that merges live components
  (D2). This is the
  integrated-evidence-up boundary message the brief calls "the duct tape that is the product".
- the `NotImplementedError` remains only for genuinely unsupported
  shapes: mixture evidence under `runnalls` scheduling (alignment lost —
  the error says to declare `mode_aligned`), and non-LG modalities on
  continuous factors (MNLR territory, workstream C phase 2).

## D4 — Hybrid state info gain (the epistemic payoff)

With conditioning in hand, the deferred term is cheap: for an LG modality
over a mixture factor, the predictive observation density is itself a
K-component mixture (`H mu_j + c`, `H Sigma_j H^T + R`), so

    state_info_gain = H[q(y)] − E_q(x) H[y|x]
                    = KT-bound-pair( predictive mixture ) − exact Gaussian entropy

an Interval leaf like every other mixture term, registered under the
existing name, block-toggleable, and — per Koudahl — genuinely
policy-dependent only because the mixture is. The closed-loop demo should
show it: an agent that *probes* to disambiguate its mode.

## D5 — Acceptance (binding, same rules as v0.2)

A closed-loop switching demo: noisy continuous observations each tick,
the agent infers its mode, acts, and (with info gain on) demonstrably
probes before committing; ablating info gain removes the probing. Oracle
strategy: exact filtering by enumeration (no reduction) on small cases as
the internal reference; `dynamax`'s RBPF-SLDS as an *external*
cross-check test dependency if its API cooperates (investigate, don't
force). The demo folds in `D_deps` iff the slow regime factor makes a
**better model** of the demo's world — i.e., the story genuinely has two
timescales (a regime setting the mode prior) — never for feature
coverage (Alex's criterion). Notebook gains one section,
re-executed as the adoption gate.

## Guidance — k, semantics, and the exact fallback (build findings, 2026-07-23)

**Why grow-then-reduce at all.** Conditioning on an observation never grows
the mixture: a likelihood multiplies term-by-term, so the measurement update
is the classic responsibilities rule (`condition_mixture`, D1) with K
unchanged. Prediction through *mode-conditioned* dynamics is different: with
the mode unresolved, K components through M dynamics is a K·M-component
mixture — that IS the exact predictive, not an approximation choice — and in
imagination no observations fire, so growth compounds to K0·M^H. Some
compression is therefore forced; grow-exact-then-Runnalls does the exact step
first and compresses with a principled merge criterion (vs GPB1-style
collapse-early, rejected by ablation in the v0.1 demo). Reading: each grown
component is a mode-*history* remnant (anonymous, safe to merge); the mode
*factor* carries the semantic present. `mode_aligned` merges histories only
within the same current mode — which is why the mass of the components at a mode is that
mode's posterior.

**Semantics live in factors, never in components.** Mixture components are
anonymous approximation slots for the continuous conditional; anything with a
name ("which regime", "which hypothesis") belongs in a categorical factor,
where its identity is exact regardless of k. `mode_aligned` is the guarantee
that the approximation never blurs a factor-level boundary; the ~2× budget
cost (D2) is the price of keeping semantics out of the approximation.

**The ~2× is one data point, not a constant.** The cost of mode-owned slots
grows with cross-mode component overlap, mode count, and per-mode complexity
imbalance (equal k/M allocation cannot adapt), and "ranking-faithful" is
relative to the model's inter-policy G gaps. Calibrate per model against the
exact fallback below. Also note the mode-evidence message (D3) inherits
reduction coarseness through the conditional within each mode, so the budget
guidance applies to filtering accuracy, not just planning ranks.

**Exact fallback, in the standard code path.** The merge core forces dead
padding slots to merge first, so `mixture_k = K0 · M^H` makes every reduction
a no-op on live components: propagation is exact through the ordinary
System/planner path (verified on the switching demo vs the independent
enumeration reference: max|G − exact| = 1.9e-6 at k=16, vs 6.5e-2 at k=4).
Exponential in horizon but static-shaped and jit-clean — affordable whenever
M^H is small; use it directly, or to calibrate k where it isn't.

## Phase 1.5 addendum — switching observation models (DRAFT, 2026-07-23)

*Status: confirmed (Alex, 2026-07-23). Surfaced by the library's first
external adopter (the downstream coverage agent, stage 2): localizability
there is cell-dependent fix noise — the switching structure on the
OBSERVATION side, where phase 1 landed it on the transition side. This
is the symmetric completion of v0.2's per-mode `F_j` (SLDS transitions),
which the fix bundle added for B and nobody demanded for A until now.
It is NOT MNLR: given the discrete parent the likelihood stays
linear-Gaussian — conjugate, exact per hypothesis — so it is strictly
easier than phase 2 and does not lift family purity.*

- **E1 — Conditioned-LG declaration.** `LinearGaussianObservation` gains
  discrete-parent conditioning: `A_deps` may name one continuous factor
  plus categorical parents; `H`, `c`, `R_chol` accept leading parent
  axes (broadcast, exactly the per-mode `F_j` convention in
  `LinearGaussianTransition`). Coverage needs only `R_j`; per-mode `H_j`
  and `c_j` cost nothing and cover mode-dependent sensor geometry.

- **E2 — Measurement-grow conditioning.** With the observing mode
  uncertain, conditioning is exact but *grows*: each (component k, mode
  j) pair gets the Kalman condition under `(H_j, c_j, R_j)` with joint
  weight `w_k · q(j) · N(y; H_j mu_k + c_j, S_kj)` — a K·M mixture born
  at the measurement (phase 1's mixtures are born at prediction), then
  reduced back to k. The mode message is read from the grown weights
  BEFORE the reduce, with the phase-1 normalization finding applying
  verbatim (within-hypothesis-normalized evidence, or the prior
  double-counts). Consequence worth stating loudly: because evidence is
  read pre-reduce, observation-side switching needs NO mode-owned
  persistent slots — the reduce can follow the System's declared
  schedule, `runnalls` included, at modest k. (Phase 1's
  `mode_aligned` + k-multiple-of-M constraint is only needed when the
  TRANSITION is mode-conditioned and per-mode mass must survive between
  steps; for coverage, M = number of cells ≈ 36, and that constraint
  would have been prohibitive.)

- **E3 — infer_states + the info-gain term.** One-sweep threading as in
  D3: grow-condition, mode message pre-reduce (exact), reduce to k. A
  Gaussian-family factor observed by a switching modality must be
  declared mixture-family (mixture_k set) for filtering — loud
  validation. D4 generalizes cleanly: the predictive observation density
  is the (K·M)-component mixture over (k, j); the conditional entropy is
  exact, `Σ_j q(j) · ½ log|2πe R_j|`. Planning-side special case (the
  coverage "refix" payoff): when the discrete parent's belief along an
  imagined rollout is concentrated (cell trajectories under a candidate
  policy are near-deterministic), the term collapses to the exact
  closed form with per-step `R_cell` — so "go re-fix when uncertain"
  emerges from the EFE with no mixtures in imagination at all.

- **E4 — Acceptance (binding, D5 rules).** The downstream coverage agent
  stage 2 is the demo: the v1 σ-gate wrapper (refix/escalate) removed or
  demonstrably redundant, refix emerging from the objective; closed-loop
  filtering under genuine cell uncertainty vs the exact-enumeration
  oracle on small grids. In-repo: exactness vs brute force, the padding
  battery extended to the grow-conditioning, per-mode-broadcast tests,
  and filtering fidelity at the chosen k. Effort: one build agent for
  the library side; coverage stage 2 rides downstream afterwards.

*Note (2026-12-03): the mode joint is stored.* Before this note a cluster's joint with its mode
parents was implied by slot position (slot `k` of `K` belonging to configuration
`k // (K / M)`, a *bank*), and a mixture was read as banks when its component count was a
multiple of the configuration count `M`. The joint is now the stored `q(c | z)` of D3, and
nothing is read from a count.

*A supplied prior.* A plain `MixtureGaussian` or a `Gaussian` is independent of the modes. It
enters as its (component, configuration) pairs, each at the configuration's joint belief: held
exactly when the prior's `n` components times `M` fit `mixture_k`, and otherwise reduced within
each configuration on entry, which keeps each configuration's mass, mean and covariance. The
inference face, `replay` and the planner's carry give the same belief. A hand-built mixture
that is in banks says so: `ModeMixtureGaussian.from_banks(mixture, parent_sizes)`. A
`ModeMixtureGaussian` is used as it is.

*Reduction.* A grown belief has its candidates grouped by configuration. They are merged within
each configuration (Runnalls, D2) down to `mixture_k // M + mixture_surplus` slots, and with a
surplus the survivors are then merged across configurations down to `mixture_k` under the same
bound for the joint over `(c, x)`: the state cost plus `w_i KL(t_i ‖ t*) + w_j KL(t_j ‖ t*)`,
the weighted divergence of the two components' `q(c | z)` from that of their merge. With no
surplus (the default) the result is the banks reduction; a surplus lets slots go where the
mixture needs them, at up to several times the cost. A belief records statically
(`banked_parents`) that its components have definite configurations with at most
`mixture_k // M` per configuration; every operation sets the record from what it did. With the
record and no surplus the switching update keeps a configuration's live candidates in their
order and merges only what cannot fit, so a component keeps its slot when nothing merges;
without it the ordinary merge runs. Should a belief carry the record wrongly, the excess is
merged into the nearest kept component and its mass reported as `folded_mass` in
`infer_states(detail=True)`: zero for every belief the library produces.

*Prediction.* The exact step is `p(c', x') = Σ_c ∫ p(c' | c) p(x' | x, c') p(c) p(x | c)`:
component `z` grows into new configuration `c'` with weight `q(z) Σ_c q(c | z) T(c' | c)`, after
absorbing any parent that moved, `T` the product of the own parents' transitions, each read at
the old levels of those of its parents that are among the factor's own and at the beliefs of
its other parents. A parent whose transition reads none of the factor's own keeps its predicted
marginal. An own parent whose transition reads one takes the predicted cluster's marginal, and
the counts a plan learns for its transition read its own-parent levels jointly; a parent that
is an own parent of two clusters keeps the mean-field step and counts.

*The planner's predictive.* A switching modality's predictive weighs a (component, modality
mode) pair by `q(z)` times `q(c | z)` summed over the configurations that mode reads, times the
beliefs of the modality's parents outside the factor's own; the predictive entropy, the
conditional entropy, the utility and the state information gain read that pair table. With the
factor selected and an own parent unselected in a partial selection, the selected entropy is a
guaranteed bracket rather than a value.

*A sampled collapse* draws a cluster's component, then its configuration from that component's
`q(c | z)`, then the state; clusters sharing a parent draw in factor order, a later one given the
levels already drawn.

*A factor read through a cluster's parents.* A mixture factor `v` with no mode parents of its
own, read by a switching modality whose parents `u` include parents a cluster holds, is a leaf
of that cluster (the first holding one of them, the others appended to its table) for the rest
of the tick. The switching update weighs each (component, configuration of `u`) pair by `q(z)`
times the cluster's joint over `u` times the pair's likelihood, and the cluster takes the
per-configuration evidence. `v` then holds a `ModeMixtureGaussian` over `u`, each pair one
component with the one-hot table at its configuration, brought to `mixture_k` by the plain
mixture's reduction with each merged component's `q(u | z)` the weight-average of its members'
(which keeps `v`'s joint over `u`); the pair also keeps a separator, the joint over `u` the two
last agreed on. The leaf and the cluster are two cliques of a junction tree joined by `u`, and
every message between them is the ratio of a new joint over `u` to the separator, which then
becomes the separator (the Hugin form). Before a later update of `v` (a non-switching
modality, a neural one, a recognition measurement) the cluster absorbs its moved parents and
`v`'s tables take the ratio of the cluster's joint to the separator; after it the cluster takes
the ratio of `v`'s joint to the separator and publishes. At the end of the tick, after the
closing exchange and before the appended parents are summed out, `v` takes the cluster's joint
once more and its table is summed out, so it leaves the tick a plain mixture of `mixture_k`
components. With nothing to merge, the parents, both factors' moments and the evidence are
then the exact joint's on a tree, with later linear-Gaussian evidence on either side
(`tests/test_mode_cluster.py`, against enumeration); when nothing later reaches either side
the result is the one the factor had when it was made a plain mixture at once.

A further switching modality on `v` in the same tick (any number of them) updates the joint
through the same cluster. Its parents outside the cluster's table are appended to it,
independent at their beliefs. The cluster absorbs its moved parents and `v` takes its joint.
The parents the leaf's table lacks are then appended to that table through the cluster's
conditional of them given the parents the table holds, so `v`'s joint over its table is the
cluster's, and that joint becomes the separator. On a tree this is exact: the factor is
independent of the new parents given the ones it holds. The update scores each (component,
configuration of the leaf's table) pair under the modality mode the configuration reads. The
pairs are brought to `mixture_k` as at the first switching update, the cluster takes the ratio
of the new joint to the separator, and the modality's evidence includes the messages'
normalisers. The table only grows within the tick, to every parent the switching modalities
on `v` read. The leaf's table is extended whether or not a run-time presence flag keeps the
update, so the factor has one shape either way. The extension carries no information, and its
normalisers enter the tick's evidence on both branches.

The Kalman conditions number the components times the modality's own modes, but the pairs
weighed and then reduced number the components times the leaf's whole table. That table, like
the cluster's beside it, has one configuration for every combination of levels of the distinct
parents read in the tick, so both grow as the product of those parents' level counts: with the
number of distinct parents, not of modalities. The leaf's table is never the larger of the two,
since every parent in it is in the cluster's. Neither has a limit; a factor read through many
distinct parents in one tick is the costly case, and the remedy intended is the discrete
problem solved outside the tables (docs/design/message-passing.md, M3). With nothing to
merge, the parents, both factors' moments and the evidence are the exact joint's for two or
three switching modalities on `v` reading the same, overlapping or disjoint parents, a parent
no cluster held before, and linear neural heads, with later evidence on either side
(`tests/test_mode_cluster.py`). Over the budget, the merge keeps `v`'s moments and its joint
over the parents, so the parents, `x`'s moments and the evidence stay exact with later evidence
on the cluster. `v`'s own moments then drift, because a merged component's state is no longer
independent of the cluster given its table (2e-4 on the case tested). A factor read through
parents no cluster holds takes no table.

*Cost.* Against the positional form, inference is 1.04 to 1.42 times the time on the shapes
measured (4 to 32 components, 2 to 16 configurations, state dimension 2 to 16, one belief and
batches of 16 and 64, with and without an outside parent), prediction and policy scoring
within a few percent, temporary memory within about 1.2 times. Under `"runnalls"`, and for a
factor with no mode parents of its own, nothing changes, except that a leaf (above) carries its
table and separator through the rest of the tick.

*A budget the configurations do not divide.* `mixture_k` need not be a multiple of `M`, and may
be below it. Each configuration keeps `ceil(mixture_k / M) + mixture_surplus` slots and the
merge across configurations brings the belief to `mixture_k`, which keeps the total mass, the
mean and covariance of the state and the joint over the parents (each merge holds the
weight-average `q(c | z)`); a configuration's own moments are kept only while nothing merges
across configurations. A belief records banks only when `M` divides its component count, so
with such a budget the switching update never takes its in-order path and runs the ordinary
merge every tick.

*Not carried yet.* The description format holds neither `mixture_surplus` nor a prior in
banks, and `describe` refuses a System with either (the settings per factor: the note
below). A tabular modality's learned counts
read the joint the factor holds of those of its parents that are the factor's own mode
parents (`learn`, from the tick's posterior), times the beliefs of its other parents; a
parent that is an own parent of two factors enters with the first, and a transition table's
counts still pair the previous tick's marginals with this tick's.

*Per-factor settings.* (2026-12-05) `mixture_k`, `mixture_schedule` and `mixture_surplus` each
take one value, which applies to every mixture-carried state factor, or a mapping by state
factor name. A `mixture_k` mapping names every mixture-carried state factor; a
`mixture_schedule` or `mixture_surplus` mapping may leave factors out, which take `"runnalls"`
and 0. A name that is not a state factor is refused at construction, and one naming a state
factor that is not mixture-carried at validation. Every reader takes the value of the factor it
acts on, so two factors that share no parents, modalities or controls filter, predict and
score as they would alone. The schedule is per factor because it is a choice about one belief:
`"runnalls"` approximates the state's distribution alone, `"mode_aligned"` its joint with its
discrete transition parents (D3), and which factors hold such a joint follows. Neither is
the better everywhere. On the switching demo (two configurations, a state predicted through a
plan and not conditioned) the worst error in expected free energy against the exact value is
0.065 under `"runnalls"` at 4 components, 0.820 under `"mode_aligned"` and 0.567 with a
surplus of 1, 2 or 4; at 8 components 0.028, 0.051 and 0.046. So the schedule is not derived
from the model's structure, and a surplus does not stand in for `"runnalls"`. `merge` takes
each component's values under its prefix: where the components carrying a belief declare one
value alike the composite keeps it, otherwise it holds a mapping over its mixture-carried
factors, and a view takes the values of its own factors. The description format holds single
values until its next version: `describe` writes a mapping whose mixture-carried factors share
one value as that value and refuses one whose values differ.

## Out of scope (phase 2+)

GMM-CAVI (learning-side), MNLR/PG-CAVI (discrete-given-continuous
likelihoods — lifts family purity), smoothing, soft-merge gradients
through Runnalls, RBPF sampling path.

## Build plan (updated 2026-07-23)

D1–D4 are landed (`d42f685`, 507 tests; findings folded into D2/D3 and
the Guidance section above). D5 — the closed-loop probing demo, notebook
section, and the `-m notebook` execution-gate test — is in flight.
Remaining dispatches, in order:

1. Phase 1.5 (once the addendum is confirmed): one build agent for
   E1–E3 + the in-repo half of E4 — conditioned-LG declaration,
   measurement-grow conditioning with the pre-reduce mode message,
   infer_states/info-gain threading, exactness + padding + fidelity
   tests.
2. Coverage agent stage 2 (downstream-side, imports 1.5): replace the v1
   σ-gate wrapper with the modeled pose — the binding E4 acceptance.
