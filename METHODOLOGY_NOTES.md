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

## 7. What was deliberately not built

- **A literal LSTM over real time-series** was not built. These datasets are tabular
  snapshots with no explicit time axis after preprocessing; the LSTM implementation
  here is a genuine recurrent architecture (real gates, real cell state) applied to a
  feature-as-pseudo-sequence framing, which is a different thing from temporal
  modelling and should not be described as the latter.
- **Table-3-style comparison against FedProx/SCAFFOLD/Median/Krum/GraphFL with
  RMSE/MAE/Latency/CommKB** was not extended here. That table implies iterative
  federated training with communication rounds — a fundamentally different simulation
  from this node-ensemble/aggregation-comparison architecture, not an aggregation
  variant of it.
- **Energy consumption** is not reported anywhere in this pipeline. A simulation
  timing itself has no principled relationship to power draw on real edge hardware;
  a plausible-looking number with no hardware measurement behind it would be
  fabrication, not evidence.
