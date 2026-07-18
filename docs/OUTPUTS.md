# Complete Output Manifest

Verified against the actual code (every `.to_csv()` and figure-saving call), not
estimated. A full run produces exactly **22 table CSVs + 14 figure PNGs = 36 files**.

## Tables (`sh_dip_results/tables/`)

| File | Corresponds to | Notes |
|---|---|---|
| `raw_results_long_format.csv` | — | Every (dataset, seed, failure, method) row; source for all tables below |
| `table2_severe_failure.csv` | Paper Table 2 | All 14 methods at 70% failure, per dataset |
| `table3_severe_failure.csv` | Paper Table 3 | FedAvg/Median/Krum/GraphFL/SH-DIP, Track A (feature-partitioned, p=0.7), see PART 3 |
| `table3_track_a_full_sweep.csv` | Paper Table 3 (extended) | Same 5 methods, all 4 failure levels, not just p=0.7 |
| `table3_track_b_federated_training.csv` | Paper Table 3 | FedAvg/FedProx/SCAFFOLD, Track B (row-partitioned, non-IID, multi-round, no failure axis) |
| `table4_dataset_wise_resilience.csv` | Paper Table 4 | Expanded from 4 to 9 methods |
| `table5_gap_to_central.csv` | Paper Table 5 | All 14 methods |
| `table6_improvement_over_fedavg.csv` | Paper Table 6 | All 14 methods |
| `table7_average_performance.csv` | Paper Table 7 | All 14 methods, + RMSE/MAE |
| `table8_ri_variance_by_method.csv` | Paper Table 8 | All 14 methods; see Methodology Notes §4 on RI variance |
| `table9_significance.csv` | Paper Table 9 | Expanded from 3 to 8 baseline comparisons |
| `table10_failure_vs_ri.csv` | Paper Table 10 | SH-DIP (Adaptive) only |
| `table11_ri_variance_by_dataset.csv` | Paper Table 11 | |
| `table12_dataset_wise_shdip.csv` | Paper Table 12 | |
| `table13_recovery_gain.csv` | Paper Table 13 | |
| `table14_node_variance.csv` | Paper Table 14 | |
| `table15_alpha_ablation.csv` | Paper Table 15 | |
| `tableExtra_computational_cost.csv` | New (Reviewer #2) | Latency, comm-KB estimate, all 14 methods |
| `tableExtra_base_learner_agnosticism.csv` | New (Reviewer #1) | RF vs MLP vs LSTM node models |
| `tableExtra_memory_footprint.csv` | New (Reviewer #1/#2) | Deployed size + training memory, RF/MLP/LSTM |
| `tableExtra_normalization_ablation.csv` | New (Reviewer #1) | Z-score vs Min-Max |
| `tableExtra_complexity_validation.csv` | New (Reviewer #2) | Empirical N/M scaling |

Not produced: **Table 1** (literature summary, not data-derived).

## Figures (`sh_dip_results/figures/`)

| File | Corresponds to | Notes |
|---|---|---|
| `fig2_recovery_comparison.png` | Paper Figure 2 | All 14 methods |
| `fig3_performance_under_failure.png` | Paper Figure 3 | From the original (unmodified) pipeline's own output |
| `fig4_recovery_after_healing.png` | Paper Figure 4 | From the original (unmodified) pipeline's own output |
| `fig5_resilience_index.png` | Paper Figure 5 | Expanded from 4 to 8 lines |
| `fig6_shdip_vs_topk.png` | Paper Figure 6 | Reframed as "vs. selection-based baselines" (Top-K + Krum) |
| `fig7_gap_to_central.png` | Paper Figure 7 | Expanded from 2 to 4 lines |
| `fig8_improvement_over_fedavg.png` | Paper Figure 8 | Expanded from 3 to 7 lines |
| `fig9_alpha_stability.png` | Paper Figure 9 | All 14 methods |
| `table3_fedlearning.png` | Paper Table 3 (companion figure) | Track B: predictive performance + training latency, FedAvg/FedProx/SCAFFOLD |
| `figExtra_computational_cost.png` | New | |
| `figExtra_base_learner_agnosticism.png` | New | |
| `figExtra_memory_footprint.png` | New | |
| `figExtra_normalization_ablation.png` | New | |
| `figExtra_complexity_validation.png` | New | |

Not produced: **Figure 1** (architecture diagram — not data-derived).

Every table and figure in the paper is now covered except the two rows above,
neither of which is data-derived.

