# ⚠️ Synthetic Placeholder Data — Not Real Results

The three images in this folder were generated from randomly-created placeholder
data (see `data/README.md` → "Testing without real data"), purely to show what the
pipeline's output *looks like* — correct structure, correct labels, correct number
of methods/panels — without needing the real datasets.

**Do not cite, screenshot, or reuse the numbers in these images.** They are not
measurements of anything. Once you run the pipeline against the real Flood/Air
Quality/Earthquake/Wildfire datasets (see `data/README.md`), your own
`sh_dip_results/figures/` folder will contain the real versions of these same three
figures, plus the other 10.

| File | Shows the shape of |
|---|---|
| `SYNTHETIC_DATA_EXAMPLE_fig2_recovery_comparison.png` | Figure 2: Disaster vs. Healed bars, all 14 methods |
| `SYNTHETIC_DATA_EXAMPLE_fig5_resilience_index.png` | Figure 5: RI vs. failure ratio, 8 methods, 2x2 by dataset |
| `SYNTHETIC_DATA_EXAMPLE_figExtra_memory_footprint.png` | The memory-footprint comparison (RF vs MLP vs LSTM) |
