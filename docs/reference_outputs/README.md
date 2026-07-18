# Reference outputs (real data, not synthetic)

Unlike `docs/example_outputs/` (synthetic placeholder data, included only to show
output shape), everything in this folder was produced by running this exact
pipeline against the paper's real datasets. `table2_severe_failure.csv` was spot-
checked line-by-line against Table 2 as printed in the manuscript (e.g. Air/
Graph-Weighted: Normal=0.624, Disaster=0.179, Healed=0.568, RI=0.875 -- matches
to 3 decimal places) before being included here, so you have something concrete
to diff your own re-run against.

**Not included:** `table3_*` and `table3_fedlearning.png`. These predate the
Table 3 addition to this repository (see the main README's Provenance section)
-- Table 3 was integrated afterward, using the same real-data validation
process but not yet re-exported into this specific folder. Re-run the pipeline
to generate `table3_*` outputs for your own reference.

If your own re-run doesn't match these numbers, first check you're on
`MAIN_SEED = 42` with the same real datasets loaded under the same variable
names (`flood_train`, `air_city_day`, `earthquake`, `fire_data`) -- see
`data/README.md`. Small floating-point-level differences (10+ significant
figures in) are expected and harmless (observed between two independent runs
of the identical code during preparation of this package, likely from
RandomForest's internal parallelism); differences beyond that are worth
investigating.
