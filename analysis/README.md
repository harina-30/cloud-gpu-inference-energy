# Reproducible analysis

Install the analysis dependencies:

```bash
python -m pip install numpy pandas scipy
```

Run from the repository root:

```bash
python analysis/reproduce_tables.py
```

The script writes the primary energy summary, the secondary estimator comparison, and the bootstrap comparison intervals into this directory.

The primary data contains five repeats per configuration (30 runs). Gross energy per request is recalculated as `energy_total_J / n_requests`; two-sided 95% Student-t intervals are reported for the five-repeat means.

The estimator pass has three repeats per configuration (18 runs) and is analysed separately. CodeCarbon energy is divided by the duration recorded by CodeCarbon. The CCF utilization estimate uses the per-run mean utilization samples in `data/utilization_per_secondary_run.csv`. It must not be reconstructed from utilization rounded to whole percentages in the paper table.

The bootstrap intervals are percentile intervals from 100,000 independent within-configuration resamples with seed 20261218. They describe repeatability within this single measurement session, not variation across instances, boards, or dates.
