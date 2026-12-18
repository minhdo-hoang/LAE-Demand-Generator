# LAE

Frozen, reproducible synthetic demand generator for six Low-Altitude Economy service classes. This repository is a **scenario benchmark**, not an estimate of observed demand in Hanoi or any other real city.

## Release contents

| File | Role |
|---|---|
| `main.py` | Single executable containing the accepted baseline, stochastic utilities and orchestration. It does not import or read `code.py`, `code_v5.py` or `code_v6.py`. |
| `parameter.json` | One parameter record: the runtime B-v2 temporal matrix plus the frozen scenario configuration, baseline profiles and request-mark assumptions. |
| `requirements.txt` | Python dependencies. |

The model source is self-contained but still uses NumPy, pandas, SciPy and Matplotlib. No input CSV is needed to generate the synthetic dataset.

## Quick start

Use Python 3.11 or newer:

```bash
python -m venv .venv
# Activate the virtual environment for your shell.
python -m pip install -r requirements.txt
python main.py --check-parameters
python main.py --smoke-test
python main.py --replications 200
```

On Windows PowerShell, run `.venv\Scripts\Activate.ps1` before installing dependencies.

The default is already 200 replications, so `python main.py` runs the full experiment. The complete run produces a representative request-level CSV of roughly 730,000 rows (the exact count depends on the seeded realization); allow several minutes and at least 1 GB of free disk space for CSVs, tables, figures and temporary files.

## Outputs

Generated files are intentionally ignored by Git:

- `data/lae_service_requests_365d_revised.csv`: request-level realization from replication 1, **not** the mean of 200 replications.
- `data/`: companion daily, area, service, hour and comparison tables.
- `output/seed_20260818/tables/ablation_by_replication.csv`: per-replication diagnostics for four paired conditions.
- `output/seed_20260818/tables/ablation_summary.csv`: 200-replication means and quantiles.
- `output/seed_20260818/tables/paired_ablation_effects.csv`: means and empirical quantiles of within-replication U and V contrasts.
- `output/seed_20260818/figures/`: diagnostic figures.
- `figure_final/`: the five diagnostic PDFs, the ten established EDA PDFs, and `fig_mc_variance.pdf`. The mean and variance Monte Carlo PDFs use the same 1,000-replication daily-moment experiment. A single `python main.py` run regenerates all 16 PDFs.
- `output/seed_20260818/monte_carlo_paper_protocol/`: daily moments, annual replication metrics, and summary in CSV; summary JSON and mean/variance PNG diagnostics from the same run.
- `output/seed_20260818/manifest.json`: seeds, parameter fingerprint, source hashes, spatial audit and export metadata.

The four conditions are `REFERENCE_BC` (B-v2 + C_h), `BC_PLUS_U` (+ U), `BC_PLUS_V` (+ exact-normalized V), and `BC_PLUS_UV` (+ U and V). The request CSV comes from the representative `BC_PLUS_UV` replication.

## Frozen scenario

- 365 days in 2026; annual baseline target 730,000 requests.
- 64 cells on an 8 x 8 grid, 15 km² per cell, with interleaved archetypes: Residential 18, Commercial 16, Industrial 10, Tourism 8, Environmental 8, High Risk 4.
- Six services: Emergency, Public Safety, Inspection, Monitoring, Logistics and Tourism.
- Area activity power mean `p=2`, target max/min contrast 5, mean normalized service entropy 0.8.
- B-v2 uses one global 8-feature, 43-column temporal matrix. Service-specific strengths are 2, 3, 2, 5, 4 and 5 in service order. B changes service composition, not area-time total volume.
- Hourly `C_h` uses one independent Markov chain per area. Each local episode has mean active duration 6 hours and mean inactive duration 18 hours; it selects 3 of all 8 features (`P, B, V, T, R, 1-H, I, E`). The stationary active fraction is 25% per area. Each selected response amplitude is drawn from Normal(0, 0.35²), then **clipped to [-1, 1]** and held fixed throughout the episode. Episodes can overlap across areas, but each episode affects only one area. C_h changes composition only.
- The 6/18 values are mean run lengths, not a fixed 24-hour schedule. They imply roughly one local episode per area-day and about 16 simultaneously active areas on average, so `C_h` represents recurrent local context rather than a rare citywide emergency.
- Across 200 replications, the demand-weighted composition change from `C_h` averages 1.016 percentage points of TVD over all area-hours and 4.065 points within active area-hours. These are configured-scenario diagnostics, not measured predictive gains.
- Persistent citywide `U` changes total daily volume; persistent area-specific `V` redistributes spatial volume and is exactly normalized to preserve the citywide daily expected total.
- The V ablation reports daily total variation distance between conditional area shares before and after V, averaged over the year. It is a direct spatial redistribution effect size in percentage points, separate from the latent-versus-realized visibility correlation. The no-U and with-U paired effects are equal by exact normalization.
- Daily totals are sampled with Poisson and allocated to area-service cells by multinomial sampling.

All configuration values are scenario assumptions. The raw B coefficients in `parameter.json` are calendar-centered and row-normalized during execution; they are not direct percentage changes in request volume.

## Reproducibility and parameter edits

The release has fixed seeds and checks conservation, geometry, B structure, C_h clipping and V normalization. The active scenario parameters and B-v2 matrix are loaded from `parameter.json`. Baseline values still embedded in the standalone Python file are checked against that JSON before execution. `--check-parameters` verifies consistency; any future parameter change should be treated as a **new version** and followed by a full rerun. Do not silently edit this final scenario.

The full historical workspace, notebooks, old versions and generated large datasets are not part of this minimal release.
