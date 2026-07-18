# SH-DIP Replication Package

Replication package for **"SH-DIP: A Self-Healing Distributed Intelligence Protocol for
Disaster Management under Node Failures"** (Ranjan, Khan, Singh, Zakaria, Ahmadian).

This repository contains the full evaluation pipeline used to generate the paper's
tables and figures, extended to cover reviewer-requested baseline comparisons
(Byzantine-robust, decentralized, graph-based aggregation), a base-learner ablation
(Random Forest / MLP / LSTM), computational-cost and memory-footprint analysis,
statistical significance testing, **and Table 3** (comparison against iterative
federated-training algorithms -- FedAvg, FedProx, SCAFFOLD).

**This is now a complete replication package**: running `src/sh_dip_full_pipeline.py`
against the real datasets reproduces every table and figure in the paper except
Table 1 (literature summary) and Figure 1 (architecture diagram) -- neither of which
is data-derived.

## Contents

```
sh-dip-replication/
├── src/
│   ├── sh_dip_full_pipeline.py     # the complete pipeline (see "Provenance" below)
│   └── download_results_colab.py   # zips + downloads all outputs when run in Colab
├── data/
│   └── README.md                   # what data this needs and how to load it
├── docs/
│   ├── METHODOLOGY_NOTES.md        # every design choice/assumption, stated explicitly
│   ├── OUTPUTS.md                  # full list of every table/figure the code produces
│   ├── reference_outputs/          # REAL outputs from an actual run (Table 2 spot-
│   │                                # checked against the manuscript) -- diff your own
│   │                                # re-run against these
│   └── example_outputs/            # a few SAMPLE images from synthetic placeholder
│                                    # data, so you can see the shape of the output
│                                    # WITHOUT running anything -- not real results,
│                                    # clearly labeled as such
├── requirements.txt
├── LICENSE
├── CITATION.cff
└── .gitignore
```

## Provenance (please read before trusting any specific number)

`src/sh_dip_full_pipeline.py` has three parts, and they were produced differently:

1. **The original SH-DIP algorithm** (`run_shdip()`, from the top import block through
   the third `plt.show()`) is reproduced **byte-for-byte** from the authors' own code,
   with exactly one intentional change: `alpha = 0.6 -> alpha = 0.7`. Nothing else in
   that block has ever been edited, at any point in this file's history.
2. **PART 2 (the "EXTENSION" section)** — the additional baseline methods, the
   multi-seed statistical framework, all supplementary analyses (Tables 2, 4-15,
   Figures 2-9, plus the four `tableExtra_*`/`figExtra_*` analyses) — was built
   afterward to answer specific reviewer comments and to make the comparison
   methodology internally consistent (see `docs/METHODOLOGY_NOTES.md` for exactly
   what that means and why it mattered). That code has been revised multiple times as
   bugs and measurement artifacts were found and fixed during development; the
   version here is the final, tested state, not the first draft.
3. **PART 3 (Table 3)** — comparison against iterative federated-training algorithms
   (FedAvg, FedProx, SCAFFOLD) under a row-partitioned, non-IID, multi-round protocol.
   PART 2 originally, correctly, did not attempt this (see `docs/METHODOLOGY_NOTES.md`
   §7 as it stood before this addition): it requires a genuinely different simulation
   architecture — communication rounds — from the node-ensemble/aggregation-comparison
   used in Parts 1-2, not an aggregation variant of it. This part was built and
   validated separately (against the same real datasets, in an earlier round of this
   project, with three implementation defects in an even-earlier draft found and fixed
   before the version here: a Krum baseline that unconditionally returned one fixed
   client's output, a GraphFL baseline with no actual graph structure, and a
   communication-cost figure that didn't depend on the method being measured) and
   merged in as a clearly delineated, separately-documented section.

If you re-derive numbers from this repository and they don't match a specific number
printed in the manuscript, that is expected in some cases and worth investigating in
others — see `docs/METHODOLOGY_NOTES.md`, which documents this directly rather than
leaving it for someone else to discover.

## Quick start

```bash
git clone <this-repo-url>
cd sh-dip-replication
pip install -r requirements.txt
```

The pipeline assumes four pandas DataFrames already exist before it runs:
`flood_train`, `air_city_day`, `earthquake`, `fire_data` — see `data/README.md` for
what these need to contain and where to obtain them. This mirrors the original
authors' own code, which made the same assumption.

```python
# after loading flood_train, air_city_day, earthquake, fire_data:
exec(open("src/sh_dip_full_pipeline.py").read())
```

or from the command line, in an environment where a short data-loading script runs
first (see `data/README.md` for a template):

```bash
python src/sh_dip_full_pipeline.py
```

Outputs are written to `sh_dip_results/tables/` (22 CSVs) and `sh_dip_results/figures/`
(14 PNGs) — full list in `docs/OUTPUTS.md`. In Google Colab, `src/download_results_colab.py`
zips both folders into one archive and triggers a single browser download.

**No bundled data.** The four source datasets are not included in this repository
(licensing and size). `data/README.md` names the specific public datasets they come
from and the exact column names the pipeline expects.

## Runtime

A full run (11 seeds x 4 datasets x 14 methods, plus all supplementary experiments
and Table 3's two tracks) takes roughly 6-10 minutes on a standard machine; the
isolated-subprocess memory measurement adds a small amount of overhead (see
`METHODOLOGY_NOTES.md`) but is the most reliable way found to measure it correctly
in persistent-kernel environments like Colab/Jupyter.

## Citation

See `CITATION.cff`. If you use this code, please cite the paper above.

## License

MIT — see `LICENSE`. The original SH-DIP algorithm block retains its provenance as
described above regardless of the license file's terms.

