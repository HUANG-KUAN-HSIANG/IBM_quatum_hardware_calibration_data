# IBM Quantum Hardware: Calibration Data Analysis

Final project analyzing historical calibration data of three IBM quantum computers (`ibm_fez`, `ibm_kingston`, `ibm_marrakesh`) and what it means for the reliability of the hardware.

## Research Questions

1. How stable are $T_1$ and $T_2$ over 30, 60, 90, and 180 days?
2. Are high-error qubits clustered together physically on the chip, or distributed uniformly?
3. How often does a qubit experience sudden "glitches" (dramatic spikes in error rates) between calibration snapshots?

## Repository Content

| File / Folder | Purpose |
| :--- | :--- |
| `run.sh` | **Bash management script** which handles setup, data processing, plotting, and dashboard execution. |
| `get_ibm.py` | Downloads the calibration history from IBM Quantum and saves it as `ibm_calibration_history.csv`. Needs an IBM Quantum account. |
| `summarize_ibm.py` | Checks data quality, cleans the data, and prints/saves the summary statistics for the three research questions. Can also download the qubit connections (`--fetch-coupling`). |
| `plot_ibm.py` | Draws the figures: chip maps, feature distributions, qubit-by-time heatmaps, correlation matrices. |
| `common.py` | Shared by all scripts: colors, metric definitions, the color-range rule, the heavy-hex chip layout, and detection of chip-wide events (stale data, chip-wide shifts). |
| `coupling_map.csv` | Qubit connections (`backend,q1,q2`) of the three chips. |
| `ibm_calibration_history.csv` | Raw dataset (about 44 MB), so you can run the analysis without an IBM account. |
| `figures/` | Screenshots of the dashboard used in this README. The figures made by `plot_ibm.py` are also saved here (not kept in git, see below). |
| `dashboard.py` | Interactive Plotly Dash dashboard for exploring the data (see [Dashboard](#dashboard)). |
| `prepare_dashboard_data.py` | Builds the small data files in `dashboard_data/` that the dashboard reads. |
| `requirements.txt` | Python packages needed (used by `run.sh`). |
| `pyproject.toml`, `uv.lock`, `.python-version` | The same packages for the `uv` tool, with exact versions. |
| `.gitignore` | Keeps credentials, caches and generated files out of the repository. |

**Generated files (not in git).** `./run.sh` creates these folders from `ibm_calibration_history.csv` every time it runs, so they are not stored in the repository:

| Folder | Made by | Content |
| :--- | :--- | :--- |
| `ibm_summary/` | `summarize_ibm.py` | Cleaned data, `summary.txt`, tables for the three research questions, chip-wide events. |
| `figures/fig*.png` | `plot_ibm.py` | Chip maps, distributions, qubit-by-time heatmaps, correlations. |
| `dashboard_data/` | `prepare_dashboard_data.py` | Small pre-computed files the dashboard reads (daily medians, every calibration, glitch events, chip layout). |

## The Dataset

`ibm_calibration_history.csv` is longitudinal (panel) data: the same qubits are observed repeatedly at different calibration snapshots.

**One row = one qubit of one backend at one snapshot**.

- **Size:** 305,292 rows, 17 columns, 156 qubits per backend.
- **Snapshots:** 649 (`ibm_fez`), 673 (`ibm_kingston`), 635 (`ibm_marrakesh`), i.e. 1,957 backend-snapshots ($1,957 \times 156 = 305,292$).
- **Period:** 31 March 2026 to 27 September 2026 (180 days).
- **Sampling:** the script queries the calibration active every 6 hours and keeps only distinct snapshots. Changes faster than 6 hours cannot be observed.

### Variable Meaning
| Variable           | Meaning                                                      |
| ------------------ | ------------------------------------------------------------ |
| `backend`          | IBM quantum computer on which the qubit is located           |
| `snapshot_time`    | Timestamp (UTC) of the calibration snapshot                  |
| `qubit`            | Index of the physical qubit (0-155 on each backend)          |
| `T1`               | Relaxation time, in microseconds                             |
| `T2`               | Phase coherence (dephasing) time, in microseconds            |
| `readout_error`    | Average probability of an incorrect measurement              |
| `prob_meas0_prep1` | Probability of measuring 0 when the qubit was prepared in state 1 |
| `prob_meas1_prep0` | Probability of measuring 1 when the qubit was prepared in state 0 |
| `readout_length`   | Duration of the readout, in nanoseconds                      |
| `init_error`       | Initialization error (missing for about 77% of rows)         |
| `*_unit`           | Metadata with the unit of each variable                      |

The three chips share the same design (156 qubits, 176 couplers), so the same qubit index is the same physical position on every chip. The chips themselves are different physical devices with different noise.

## Setup & Execution	

Requires Python 3.10 or newer.

1. Make the script executable:
```bash
  chmod +x run.sh
```

2. Run the complete pipeline and launch the dashboard:
```bash
./run.sh dashboard
```

### Individual Commands

- **Setup virtual environment & dependencies:**
```bash
./run.sh setup
```


- **(Optional) Download data again:** *(Requires an IBM Quantum account with saved credentials. Never commit your API token.)*
```bash
./run.sh download
```


- **(Optional) Download qubit connections:**
```bash
./run.sh fetch-coupling
```


- **Clean data and compute summary statistics:**
```bash
./run.sh analyze
```


*(Output goes to `ibm_summary/`: `ibm_calibration_clean.csv`, `summary.txt` and several CSV tables for T1/T2 windows, high-error qubits, chip-wide events (`chip_events.csv`) and glitches.)*
- **Draw the figures:**
```bash
./run.sh plot
```
*(Figures are saved in `figures/`)*

- **Run the full analysis pipeline without launching the dashboard:**
```bash
./run.sh all
```

## Dashboard

An interactive dashboard to explore the calibration data of the three chips. It opens on an overview of all three backends; click your way down to one backend, then to one qubit.

![Dashboard: overview](figures/dashboard.png)

| Backend view | Qubit view |
| :---: | :---: |
| ![Dashboard: backend view](figures/dashboard_backend.png) | ![Dashboard: qubit view](figures/dashboard_qubit.png) |

### What the data is

- To keep it small and fast, the dashboard does not read the 305,292 raw snapshot rows. It reads a summary of the **daily median of each qubit** (3 backends x 156 qubits x about 175 days = 80,808 rows), for the six variables (T1, T2, readout error, the two measurement-error probabilities, readout length).

- `init_error` (77% missing) and the unit columns are left out.

- The Qubit view can also show **every calibration** (each distinct value, as a step line, from `calib.csv.gz`) instead of the daily median, so short jumps and glitch markers line up with the curve.

- Glitch events come from `summarize_ibm.py` (one row per event; a level shift is counted once, its return to normal is not a second event). The dashed *expected* line is the glitch baseline, from `ibm_summary/glitch_expected.csv.gz`.

- Chip-wide events come from `summarize_ibm.py` (`chip_events.csv`) and are drawn in every view: **stale data** (gray) and **chip-wide shifts** of the selected metric (amber).

### Run the dashboard

```bash
./run.sh dashboard
```
This command automatically sets up the virtual environment, processes the data, generates figures, prepares dashboard assets, and starts the server. Open the URL it prints (normally `http://127.0.0.1:8050`) in a browser. Stop it with `Ctrl+C`.

- If port 8050 is already taken (for example by an older dashboard still running in the background, which would show you the old version), the dashboard warns you and moves to the next free port. Use `PORT=8060 ./run.sh dashboard` to choose a port.

- To rebuild `dashboard_data/` manually (for example after downloading new data), run: `./run.sh prepare-dashboard`.

### What the dashboard shows

The dashboard has three views, each about one screen high: **Overview → Backend → Qubit**.

- The **top bar** stays visible in every view. It holds the settings that apply to all views (metric, linear/log scale, date range) and a breadcrumb such as `Overview › Backend: ibm_fez › Qubit 11 on ibm_fez`. Click a crumb to jump to that view.
- Settings are kept when you switch views. For example, if you change the metric in the Qubit view, the Overview also shows that metric when you go back.

| View | How to get there | What it shows |
| ---- | ---------------- | ------------- |
| **Overview** | Start page, or the *Overview* crumb | One card per backend (median, 10th–90th percentile and glitch count of the selected metric). The **backend comparison** chart shows the daily median per backend, with the 10th–90th percentile across qubits as a band. A **worst qubits across the fleet** list ranks the ten worst qubits of all three backends together. |
| **Backend** | Click a backend card, or change *Backend* in this view | Tiles for the selected metric on that backend: median, spread, worst qubit and glitch events. The **chip map** shows the 156 qubits placed by their physical connections (same layout as `fig1`), either as the median over the date range or for a **single day**. Drag the slider to pick a day, **Play** steps through the days, and **Range median** goes back. The **qubit × day heatmap** sits next to it: horizontal streaks are qubits that stay bad or good, and vertical stripes are events that hit the whole chip at once. |
| **Qubit** | Click a qubit on the chip map, a row of the heatmap, the *worst qubit* tile, or a row of the fleet list | The selected metric (always first) and any other ticked metrics for one qubit over time against the chip median, with the **expected value** as a dashed line and glitch events marked: ▲▼ triangles = spike, arrow with a bar = level shift (the bar shows how long it lasted); red = worse, green = better. Next to it is a table of that qubit's glitch events (type, duration, value, expected). |

- Glitch detection covers T1, T2 and readout error only. For the other metrics the glitch tiles say so instead of showing 0.

- Colors use **one fixed range per metric** for all backends, days and figures (static PNGs included): the 2nd–98th percentile of all per-qubit daily medians over the whole period (`common.color_range`). The same color always means the same value; values outside the range use the end colors.
- The chip map shows the qubits on the physical **heavy-hex lattice** (rows of qubits joined by bridge qubits), derived from the coupling map in `common.chip_layout`; the static `fig1` uses the same layout.
- Days without data are shown as gray columns in the heatmaps (static and dashboard), so the time axis is never compressed.

## Methods in Brief

- **Cleaning:** Drop duplicates, convert T1/T2 to microseconds, flag impossible values (for example T2 > 2 x T1), drop the unit columns.
- **Q1 (stability):** Per backend and per window (30/60/90/180 days back from the last snapshot), the per-qubit coefficient of variation of T1 and T2 and the trend of the backend median.
- **Q2 (spatial clustering):** A qubit is "high-error" if its mean readout error is above median + 3 x MAD within its backend. A permutation test (10,000 shuffles) compares the number of adjacent high-error pairs on the coupling map with chance.
- **Chip-wide events:** *Stale data* = the chip reports exactly the same calibration (≥ 95% of qubits unchanged) for ≥ 3 days over ≥ 8 snapshots (found 6–13 May 2026 on all three chips). *Chip-wide shift* = the chip's daily median differs from its centered 61-day rolling median by more than 20% (T1, T2) or 40% (readout error) for ≥ 3 days (e.g. T1 −28% on ibm_fez and −32% on ibm_kingston from 15 May).
- **Q3 (glitches):** Each value is first divided by the chip median of the same snapshot, so chip-wide changes cancel out. Only distinct calibrations are used (IBM repeats the same calibration in about 4 snapshots; the copies are counted once). The *expected value* is the median of the previous 14 normal calibrations. An event starts when the value moves away from it by more than 30% (T1, T2) or by more than a factor 2 (readout error: ×2 or ÷2, since error rates vary on a log scale), **and** either the robust z-score is above 3.5 or the value stays away for 3 calibrations in a row (so a noisy qubit's lasting move still counts).
  - **Spike:** back to the expected value within 2 days.
  - **Level shift:** stays away longer. It is counted once; the return to normal is not a second event. If it has not come back after 14 days, the new level becomes the new expected value.

## Known Limitations

- Snapshots are sampled every 6 hours, so glitches shorter than that are invisible.
- IBM calibrates when its hourly monitoring detects drift, not on a fixed schedule (IBM documentation).
- T1/T2 values close to 0 and readout errors around 0.4-0.5 look like failed measurements and should be treated separately.
- Some changes affect a whole chip at once (for example in May on ibm_fez and ibm_kingston). They are now detected separately as chip-wide events, and glitches are measured relative to the chip median; the thresholds are still preliminary.
- During stale-data periods the reported values are old calibrations, not new measurements.
- `readout_error` is essentially the average of the two measurement-error columns, so they are strongly correlated by construction.

## Data Source

Calibration data from the IBM Quantum Platform, retrieved with `qiskit-ibm-runtime`.