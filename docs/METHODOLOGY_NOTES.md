# Methodology Notes & Design Choices

This document exists because several of the comparison methods below are described
narratively in the manuscript without a fully specified formula, and because a few
methodology bugs were found and fixed during development. Both are documented here
directly rather than left implicit, since a replication package's job is to make the
evaluation reproducible and its assumptions checkable — not just to make numbers
appear.

## 1. The core SH-DIP algorithm

Unmodified from the original implementation except `alpha = 0.6 -> 0.7`. Failed
nodes are represented by replacing their output with injected Gaussian noise,
`N(mean(y_train), std(y_train))` — this matches Algorithm 1 (line 13) and Eq. 8/11/13
in the manuscript exactly. Node failure selection is worst-case/structured: the
top-`p%` most feature-important nodes are removed, not a random subset.

## 2. The extended method set (14 methods)

| Method | Category | Notes |
|---|---|---|
| Central, Oracle | Reference | One model trained on the full, unpartitioned feature set. Not affected by node failure. In this implementation Oracle == Central (identical in every cell), matching how the original results table treats them. |
| FedAvg | Naive | Plain mean of active node outputs. Because "Disaster" is *defined* as this same quantity, FedAvg's Healed == Disaster and RI == 0 by construction — not a measured finding, a tautology of the definitions. This is worth understanding before citing FedAvg's RI as evidence of anything. |
| Random | Naive | Averages a random 50% subset of active nodes. |
| TopK | Selection | Averages the top 50% of active nodes **by the same reliability weight used for Weighted/SH-DIP** (1/variance). The manuscript names this baseline but does not specify the selection criterion or the fraction kept; 50% was chosen as a defensible default. |
| Weighted | Variance-weighted | Eq. 11 without the shrinkage step (Eq. 12) — i.e. the un-shrunk building block SH-DIP is constructed from. |
| Median, TrimmedMean (20%) | Byzantine-robust | Standard coordinate-wise robust aggregators. Added to answer "missing comparison with recent Byzantine-robust methods." |
| Krum | Byzantine-robust | Adapted from its original definition over *gradient* vectors (Blanchard et al.) to operate on node *prediction* vectors instead, since this architecture never shares gradients — picks the single node whose predictions are closest to its neighbors' by sum-of-squared distance. |
| Gossip (Decentralized) | Decentralized | Multi-round pairwise averaging with no central aggregator. **By construction this converges toward the same value as FedAvg** — pairwise averaging is mean-preserving, so a gossip/consensus process cannot reach a different fixed point than the group mean. Verified empirically: max per-point prediction difference from FedAvg was 0.000000 in testing. This is a property of gossip algorithms in general, not a bug in this implementation. |
| Graph-Weighted | Graph-based | Builds a similarity graph from pairwise correlation between node prediction vectors, weights each node by mean similarity to the rest of the graph. A proxy for "graph-based aggregation," not a re-implementation of any specific cited GNN method. |
| SH-DIP (alpha=0.6 / 0.7 / Adaptive) | Proposed | Eq. 12. Adaptive alpha is **not given an exact formula in the manuscript** (Sec. 5.1 describes the mechanism narratively); this implementation scales alpha between 0.3 and 0.9 based on how uneven the reliability weights are (higher spread -> more weight on the reliability-weighted term). This is one reasonable interpretation, not a derivation from the paper text. |

**Safety fallback (Eq. 14)** is applied only to the SH-DIP variants — matching the
manuscript's own results, where other methods (e.g. Top-K, Krum) do show negative RI
in places. Applying the fallback universally would be a different, easier comparison
than the one the tables report.

## 3. A methodology bug found and fixed during development

An earlier draft of the extended comparison gave SH-DIP a reconstruction step
(replacing failed-node noise with the mean of surviving nodes) before aggregating,
while every baseline aggregated over the raw noisy array unmodified. Isolating this
one difference (same aggregation formula, with vs. without the reconstruction step)
accounted for the entire measured gap between SH-DIP and the "Weighted" baseline it's
built from. That version is not in this repository. The current version gives every
method the same input representation (Section 1 above) and lets each one's own
aggregation formula do the work — see `docs/METHODOLOGY_NOTES.md` §5 for what this
changes about relative rankings.

## 4. Statistical framework

- `MAIN_SEED = 42` for headline tables (matches the original code's own fixed seed).
- 10 additional seeds (`1`-`10`) pooled for variance/stability tables and the
  paired significance tests (Table 9-style), since a single run cannot support either.
- Paired t-test and Wilcoxon signed-rank test, paired on (dataset, failure level, seed).
- **RI is a ratio with (Normal - Disaster) in the denominator.** When that denominator
  is small, RI can take extreme values from small numerator noise — this was observed
  directly (one method's RI variance was ~25,000 while its underlying R² variance was
  a normal ~0.13). Any RI-based stability claim should be cross-checked against raw
  R²/Healed variance before being reported, not read off the RI variance alone.

## 5. Known sensitivity: how failed nodes are represented changes the ranking

Two representations were tested during development:

- **Noise-injection** (Algorithm 1, Section 1 above): failed nodes contribute
  `N(mean_y, std_y)` noise, mixed into whatever the aggregator sees.
- **Exclusion**: failed nodes are dropped from the array entirely; aggregators only
  ever see real (if imperfect) model outputs.

These produce **materially different relative rankings** among the aggregation
methods — under exclusion, FedAvg alone moves from "zero resilience by construction"
to a competitive baseline, since it's no longer diluted by literal injected noise.
This repository implements noise-injection throughout (Section 1), matching the
manuscript's stated Algorithm 1. If you change this, expect rankings to shift, and
say explicitly in any write-up which representation was used — the two are not
interchangeable and the manuscript's own text specifies noise-injection.

## 6. Memory/time measurement notes

- Aggregation-strategy choice has a negligible effect on runtime cost (~10^4-10^5x
  cheaper than node-ensemble training in testing) — computational-cost differences
  between methods live in base-learner choice, not aggregation formula.
- **Peak memory during training must be measured in a fresh subprocess**, not
  in-process. `resource.getrusage().ru_maxrss` is a whole-process, monotonic
  high-water mark; in a persistent kernel (Colab/Jupyter, where this pipeline is
  commonly run), it reflects the *entire session's* history, not one script run. This
  was confirmed directly: calling the same measurement twice in one process produced
  a real result the first time and an uninformative ~0 the second, purely from kernel
  reuse, not from anything about the training itself. `src/sh_dip_full_pipeline.py`'s
  `_measure_learner_in_fresh_process()` spawns a genuine new OS process per learner
  specifically to avoid this.
- **Deployed model size** (pickled/serialized, or parameter count for the LSTM) does
  not have this problem and was consistent across every test run — treat it as the
  more trustworthy of the two memory metrics if the two disagree.
- LSTM node models: since this architecture treats each node's feature vector as a
  pseudo-sequence (one step per feature) rather than genuine time-series data, its
  small deployed size does not require a proportionally small *training* footprint —
  in testing, LSTM training needed meaningfully more memory than RF/MLP training
  despite producing the smallest final model. Report both numbers, not just one.

## 7. Table 3 (added in PART 3)

An earlier version of this document said Table 3 was deliberately not built here,
since it implies iterative federated training with communication rounds -- a
different simulation architecture from the node-ensemble/aggregation comparison
used in Parts 1-2. That's still true architecturally, which is why Table 3 is
built as a genuinely separate section (PART 3) rather than folded into the
Part 1/2 method loop -- but it is now built, in two tracks:

- **Track A** (`table3_severe_failure.csv`, `table3_track_a_full_sweep.csv`):
  the *same* feature-partitioned, failure-injected node-ensemble architecture as
  Table 2, restricted to FedAvg / Median / Krum / GraphFL / SH-DIP and reporting
  RMSE/MAE/Latency/CommKB rather than Normal/Disaster/Healed/RI. Directly
  comparable to Table 2's numbers for the same methods.
- **Track B** (`table3_track_b_federated_training.csv`): row-partitioned,
  non-IID (contiguous target-sorted client splits), multi-round (15 rounds, 5
  clients) iterative training -- FedAvg, FedProx (proximal term, mu=0.1), and
  SCAFFOLD (control-variate correction). No node-failure axis: this track
  answers "how does standard iterative FL training compare", not "does it
  survive node loss". **Track A and Track B numbers are not comparable to each
  other** -- Track B has no failures, Track A does; don't read them as the same
  experiment with different methods.

An even earlier draft of this table (predating this repository) had three
implementation defects, found and fixed before the version here: a Krum baseline
that unconditionally returned one fixed client's output regardless of input (no
distance-based selection at all), a GraphFL baseline with fixed index-based
weights (`linspace(1,2,...)`) unrelated to any actual graph structure, and a
communication-cost figure that was the constant size of the input data,
independent of which method was being measured (explaining why all baselines in
that draft showed identical CommKB for a given dataset). Real Krum here scores
each node by summed distance to its nearest neighbours' prediction vectors and
picks the lowest-scoring node's own output. Real GraphFL builds a similarity-
weighted attention over the node communication topology (a 4-neighbour ring),
so a node whose prediction disagrees with its neighbours is actually
down-weighted. CommKB now varies by method's actual communication topology
(GraphFL's multi-edge exchange costs ~4x a star-topology broadcast).

On real data (validated in an earlier round of this project), Krum's Track-A
behavior at severe failure is worth understanding before citing it: its score
is fixed by a design-time Byzantine-tolerance assumption (`BYZANTINE_F_T3`,
30% of nodes here), and at `p=0.7` that assumption is violated by more than 2x
(70% of nodes actually fail). This can produce a genuine collapse in Krum's
R2 on some datasets (observed directly: R2 as low as -0.93 on one real dataset)
while Krum does *well* on others in the same run -- this is not noise, it's the
expected consequence of a fixed-tolerance method being evaluated outside the
regime its guarantee covers, and both directions were observed on real data,
not just the favorable one.

## 8. What is still not built

- **Energy consumption** is not reported anywhere in this pipeline. A simulation
  timing itself has no principled relationship to power draw on real edge hardware;
  a plausible-looking number with no hardware measurement behind it would be
  fabrication, not evidence.
- **A literal LSTM over real time-series** was not built. These datasets are tabular
  snapshots with no explicit time axis after preprocessing; the LSTM implementation
  here (both in PART 2's base-learner comparison and PART 3's Track A modality
  check, if you extend Track A to other node model types) is a genuine recurrent
  architecture (real gates, real cell state) applied to a feature-as-pseudo-sequence
  framing, which is a different thing from temporal modelling and should not be
  described as the latter.
