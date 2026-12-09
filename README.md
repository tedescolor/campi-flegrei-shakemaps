# Replication package

*Statistical data fusion of crowdsourced and seismological data for enhanced ground motion fields
and ShakeMaps in Campi Flegrei*, by Lorenzo Tedesco, Jacopo Rodeschini and Francesco Finazzi.

This repository contains the data, the code that reproduces the results, tables and figures of the
paper, and all the results it produces.

## 1. Data

| File | Content | In this repository |
|---|---|---|
| `data/earthquakes.csv` | The 34 earthquakes (2 Oct 2023 – 21 May 2026), one per row: `event_id`, origin time, time of the detection by the Earthquake Network, magnitude, epicentre (latitude, longitude) and depth (km). | Yes |
| `data/station_records.csv` | The 901 station records: `event_id`, station code, station coordinates and PGA (g), as published in the station lists of the INGV ShakeMaps. | Yes |
| `data/smartphone_records.csv` | The 5492 smartphone peak accelerations (PSmA) collected by the Earthquake Network (EQN) initiative: `event_id`, coordinates and peak acceleration (m/s²). | Yes |
| `data/felt_reports.csv` | The 20,655 felt reports collected by the EQN initiative: `event_id`, coordinates and intensity (II–XII). | Yes |
| `campi_flegrei_map.geojson` | Coastline and municipal borders of the study area, for the map grid and the figures. | Yes |

The station PGA values are those of the station lists of the INGV ShakeMaps
(<https://shakemap.ingv.it>). The smartphone and felt-report data were collected by the Earthquake
Network initiative. To protect the privacy of the participants, the files contain only the fields
used by the analysis: user identifiers and the times of the individual smartphone records and felt
reports are not included. The rows of each file are in the order of the original dataset, which
the notebook reproduces exactly. The notebook also writes a cache of the data,
`results_paper/events.pkl`, which is read by the scripts that draw the figures and compute the
numbers in the text.

The 901 station records come from 39 stations. In the INGV station lists, the coordinates of two
of them (IT.NAP and IV.CAWE) differ by about 10 m between earthquakes. When the data are read, every
record of a station is given the coordinates that the station has in most of its records
(`harmonise_station_coordinates` in the notebook), so that each station is one site of the model
and of the validation.

## 2. Code

| File | Role |
|---|---|
| `eq_paper.ipynb` | **The complete analysis.** Reads the data, builds the cells, estimates the six model variants (ECM algorithm), the profile likelihood of the range, the validation (195 folds × 6 variants × 4 analyses; in every fold each variant is re-estimated once for each held-out record, that is, 901 fits per variant and radius), the paired tests, the sensitivity analyses, the intensity validation and the residual diagnostics, and saves the fitted models. The saved outputs show every intermediate result. |
| `run_eq_paper.py` | Runs the notebook from the command line, saving it after every cell. |
| `shakemap_predict.py` | Self-contained module that loads a fitted model and computes the GMF and the ShakeMap of an earthquake (used by the figures). |
| `fit_rolling.py` | Estimates `3DS+S2S` on the earthquakes that precede the K-th one, with the code of the notebook. With K = 34 it gives the model used for the maps of the earthquake of 21 May 2026 (Section 5.4). |
| `get_ingv_grid.py` | Downloads the INGV ShakeMap of the earthquake of 21 May 2026 (Figure 8C). |
| `paper_figures.py` | Style and drawing functions of every figure. |
| `make_paper_figures.py` | Draws all the figures and writes the LaTeX tables, from the saved results only. |
| `extra_numbers.py` | Numbers quoted in the paper that the notebook does not write (see Section 4). |
| `requirements.txt` | Python packages, with the versions used. |

Model names in the code, `1ds`, `1ds+r`, ..., correspond to `1DS`, `1DS+S2S`, ... in the paper
(`r` denotes the site amplification term δS2S). Prediction types: `marginal` is the GMF and
`conditional` the ShakeMap.

## 3. How to reproduce the results

Requirements: Python ≥ 3.11 and the packages in `requirements.txt`:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Run the steps from this folder, in this order.

1. **Main analysis**. From scratch it takes about 20 hours on a
   64-core server with 48 processes, because the validation re-estimates each model variant once
   for each held-out record (108,120 fits in total). With the checkpoints in
   `results_paper/checkpoints_refit/` it takes well under an hour.
   ```bash
   EQ_N_PROCESSES=48 EQ_BLAS_THREADS=1 .venv/bin/python run_eq_paper.py
   ```
   Parallelism is read from the environment variables `EQ_N_PROCESSES` and `EQ_BLAS_THREADS`
   (defaults 20 and 6).

2. **Model for the maps of 21 May 2026** (about 10 minutes):
   ```bash
   .venv/bin/python fit_rolling.py 34
   ```

3. **INGV ShakeMap of the same earthquake** (needs an internet connection):
   ```bash
   .venv/bin/python get_ingv_grid.py
   ```

4. **Figures and LaTeX tables** (about 1 minute):
   ```bash
   .venv/bin/python make_paper_figures.py --out-dir results_paper/figures
   ```
   With `--no-keys`, the figures are drawn without their keys, as in the journal version of the
   paper, where the keys are described in the captions.

5. **Numbers quoted in the text** (about 2 minutes, because of the permutation tests):
   ```bash
   .venv/bin/python extra_numbers.py
   ```

The computations are deterministic: rerunning reproduces the saved results up to numerical noise
(differences of about 10⁻⁴ between machines with different BLAS libraries).

## 4. Where each result of the paper comes from

All the files are in `results_paper/tables/` and `results_paper/figures/`. Tables and figures numbered
with the prefix S are in the Supplementary material of the paper.

### Tables

| Paper | Source |
|---|---|
| Table 1 (model variants) | No computation |
| Table 2 (parameter estimates) | `reference_fits_primary.csv` and the saved models; β_PSmA and α₀ from `extra_numbers.csv` |
| Table 3 (intensity at selected PGA levels) | `extra_numbers.csv` |
| Table 4 (exclusion radii) | `extra_numbers.csv` |
| Table 5 (comparisons of the model variants) | `comparisons_paper.tex`, from `paired_comparisons_primary.csv` and `paired_comparisons_marginal_primary.csv` |
| Table S1 (held-out RMSE) | `conditioning_gain.csv` |
| Table S2 (sensitivity analyses) | `sensitivity_paper.tex`, from `paired_comparisons_*` of the four analyses (`primary`, `range-lo`, `range-hi`, `cell-50`) |
| Table S3 (earthquake catalogue) | `catalogue_paper_appendix.tex`, from `catalogue_paper.csv`, `catalogue_by_earthquake.csv` and `residuals_by_earthquake.csv` |
| Table S4 (felt-report intensity levels) | Levels and descriptions of the EQN app (no computation) |

### Figures

| Paper | File |
|---|---|
| Figure 1 | `fig_catalogue_map.pdf` |
| Figure 2 | `fig_catalogue_station_pga.pdf` |
| Figure 3 | `fig_catalogue_counts_sources.pdf` |
| Figure 4 | `fig_catalogue_counts_vs_magnitude_sources.pdf` |
| Figure 5 | `fig_decay_curves.pdf` |
| Figure 6 | `fig_site_field_panels.pdf` |
| Figure 7 | `fig_event_terms_panels.pdf` |
| Figure 8 | `fig_example_comparison.pdf` |
| Figure 9 | `fig_conditioning_gain_panels.pdf` |
| Figure 10 | `fig_ablation_panels.pdf` |
| Figures S1–S5 | `fig_catalogue_magnitudes.pdf`, `fig_catalogue_amplitudes.pdf`, `fig_catalogue_felt_intensity.pdf`, `fig_event_term_vs_magnitude_s2s.pdf`, `fig_residuals_vs_magnitude_3ds+r.pdf` |
| Figures S6–S7 | `fig_intensity_predicted_observed.pdf`, `fig_intensity_by_earthquake.pdf` |

### Numbers in the text

Most numbers are printed by the notebook, whose outputs are saved in `eq_paper.ipynb`, or are in
the CSV tables. The others are in `extra_numbers.csv`: the felt reports excluded by each rule, the
correlations between magnitude and number of observations, β_PSmA and α₀ in Table 2, Tables 3
and 4, the reduction of the mean squared error from the GMF to the ShakeMap, and the distance
correlation tests of the between-event terms (Section 4.2.3).

## 5. Results included

| Folder / file | Content |
|---|---|
| `results_paper/checkpoints_refit/` | One file per validation fold (780), with the predictions and the parameter estimates of every fit. The notebook reuses them; delete them to recompute everything from scratch. |
| `results_paper/model/shakemap_model_{1ds,2ds,3ds}+r.pkl` | Model variants with the site amplification term, estimated on the complete catalogue. |
| `results_paper/model/rolling/rolling_34_45927482.pkl` | `3DS+S2S` estimated on the 33 earthquakes preceding that of 21 May 2026, used for Figure 8 (`fit_rolling.py 34`). |
| `results_paper/tables/` | All the numerical results (CSV) and the LaTeX tables. |
| `results_paper/tables/refit_parameters_<arm>.csv` | Parameter estimates of every fit in the validation (108,120 fits), with iterations and convergence. |
| `results_paper/figures/` | The 17 figure files of the paper (PDF). The notebook also writes working figures to `results_paper/figures_notebook/`, which are not part of the package. |
| `run_eq_paper_20261203_39sites.log` | Log of the run that computed the validation from scratch (all the fits of the folds). |
| `run_eq_paper_20261209_from_checkpoints.log` | Log of the final run of the notebook, which starts from the CSV files in `data/` and reuses the checkpoints; it reproduces the previous results exactly. |
