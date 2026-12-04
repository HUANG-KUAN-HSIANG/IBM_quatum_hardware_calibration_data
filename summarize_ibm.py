"""
Summary + cleaning script for ibm_calibration_history.csv (output of get_ibm.py).

Usage
-----
    python summarize_ibm.py ibm_calibration_history.csv
    python summarize_ibm.py ibm_calibration_history.csv --coupling coupling_map.csv
    python summarize_ibm.py --fetch-coupling          # one-off: needs your IBM account, writes coupling_map.csv

Outputs (in --outdir, default ./ibm_summary)
-------------------------------------------
    ibm_calibration_clean.csv    cleaned data (no *_unit columns, T1/T2 in microseconds)
    summary.txt                  everything printed to the terminal
    t1t2_windows.csv             Q1: T1/T2 stability per backend x window
    high_error_qubits.csv        Q2: per-qubit mean error + high-error flag
    chip_events.csv              chip-wide events: stale data periods + chip-wide shifts
    glitches.csv                 Q3: every glitch event: spike or level shift (relative to the chip median)
    glitch_expected.csv.gz       Q3: expected value of every qubit at every snapshot (dashboard line)
    glitch_rates.csv             Q3: glitch counts per backend x metric

Only needs pandas + numpy (qiskit_ibm_runtime only for --fetch-coupling).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import (BACKENDS, SHIFT_THRESHOLD, SHIFT_WINDOW_DAYS, STALE_MIN_DAYS, detect_chip_events,
                    undirected_edges)

# ----------------------------- config ---------------------------------------
WINDOWS_DAYS = [30, 60, 90, 180]
QUESTION_METRICS = ["T1", "T2", "readout_error"]   # variables used for the 3 research questions
                                                  # (common.METRICS lists all six)
HIGH_ERR_METRIC = "readout_error"
HIGH_ERR_MAD_K = 3.0                          # high error = median + K * MAD (across qubits)
GLITCH_WINDOW = 14                            # distinct calibrations in the rolling baseline
GLITCH_MIN_PERIODS = 7
GLITCH_Z = 3.5                                # robust z-score threshold (one calibration)
GLITCH_CONFIRM = 3                            # ... or this many calibrations in a row away
GLITCH_MIN_REL_CHANGE = 0.30                  # T1, T2: and at least 30% away from baseline
GLITCH_LOG_METRICS = {"readout_error": 2.0}   # these use a factor instead: x2 or /2 of baseline
GLITCH_SPIKE_MAX_DAYS = 2.0                   # back to baseline within 2 days -> spike
GLITCH_TRACK_DAYS = 14.0                      # still away after 14 days -> new level (persistent)
GAP_DAYS = 1.5                                # flag gaps between snapshots longer than this
N_PERM = 10000
# ----------------------------------------------------------------------------

UNIT_TO_US = {"s": 1e6, "ms": 1e3, "us": 1.0, "µs": 1.0, "μs": 1.0, "ns": 1e-3}


class Tee:
    """Print to terminal and keep text for summary.txt."""

    def __init__(self):
        self.lines = []

    def __call__(self, *args):
        text = " ".join(str(a) for a in args)
        print(text)
        self.lines.append(text)


out = Tee()


def section(title):
    out("\n" + "=" * 70)
    out(title)
    out("=" * 70)


def df_str(d, **kw):
    with pd.option_context("display.width", 200, "display.max_columns", 50,
                           "display.max_rows", 200, "display.float_format", "{:,.3f}".format):
        return d.to_string(**kw)


def mad(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return np.median(np.abs(x - np.median(x))) if len(x) else np.nan


# ----------------------------- fetch coupling map ----------------------------
def fetch_coupling(path="coupling_map.csv", backends=BACKENDS):
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    rows = []
    for name in backends:
        be = service.backend(name)
        for a, b in be.coupling_map.get_edges():
            rows.append({"backend": name, "q1": a, "q2": b})
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved {len(rows)} edges to {path}")


# ----------------------------- 1. load + quality ----------------------------
def load_and_check(path):
    section("1. DATA QUALITY CHECK")
    size_mb = Path(path).stat().st_size / 1e6
    df = pd.read_csv(path, low_memory=False)
    out(f"File: {path}  ({size_mb:,.1f} MB)")
    out(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns "
        f"(memory {df.memory_usage(deep=True).sum() / 1e6:,.1f} MB)")

    required = ["backend", "snapshot_time", "qubit"]
    missing_req = [c for c in required if c not in df.columns]
    if missing_req:
        out(f"!! Missing required columns: {missing_req}")
        sys.exit(1)

    unit_cols = [c for c in df.columns if c.endswith("_unit")]
    value_cols = [c for c in df.columns if c not in required + unit_cols]
    out(f"Value columns ({len(value_cols)}): {value_cols}")
    out(f"Unit columns  ({len(unit_cols)}): {unit_cols}")
    missing_metrics = [m for m in QUESTION_METRICS if m not in df.columns]
    if missing_metrics:
        out(f"!! Expected metric columns not found: {missing_metrics} (they will be skipped)")

    # time parsing
    df["snapshot_time"] = pd.to_datetime(df["snapshot_time"], utc=True, errors="coerce")
    n_bad_time = df["snapshot_time"].isna().sum()
    out(f"\nUnparseable snapshot_time: {n_bad_time:,}")

    # units consistency
    out("\nUnits (unique values per unit column):")
    for c in unit_cols:
        out(f"  {c:28s} {df[c].dropna().unique().tolist()}")

    # missing values
    na = df[value_cols].isna().sum()
    na = pd.DataFrame({"n_missing": na, "pct": 100 * na / len(df)})
    out("\nMissing values (value columns, only those > 0):")
    out(df_str(na[na.n_missing > 0]) if (na.n_missing > 0).any() else "  none")

    # duplicates
    dup = df.duplicated(["backend", "snapshot_time", "qubit"]).sum()
    full_dup = df.duplicated().sum()
    out(f"\nDuplicate (backend, snapshot_time, qubit): {dup:,}   fully identical rows: {full_dup:,}")

    # coverage
    cov = df.groupby("backend").agg(
        rows=("qubit", "size"),
        qubits=("qubit", "nunique"),
        snapshots=("snapshot_time", "nunique"),
        first=("snapshot_time", "min"),
        last=("snapshot_time", "max"),
    )
    cov["span_days"] = (cov["last"] - cov["first"]).dt.total_seconds() / 86400
    out("\nCoverage per backend:")
    out(df_str(cov))

    # snapshots with an incomplete qubit set
    per_snap = df.groupby(["backend", "snapshot_time"])["qubit"].nunique().rename("n_qubits").reset_index()
    full = per_snap.groupby("backend")["n_qubits"].transform("max")
    incomplete = per_snap[per_snap.n_qubits < full]
    out(f"\nSnapshots with fewer qubits than the backend max: {len(incomplete)}")
    if len(incomplete):
        out(df_str(incomplete.head(10)))

    # gaps between snapshots
    out(f"\nGaps between consecutive snapshots > {GAP_DAYS} days:")
    gap_found = False
    for b, g in per_snap.groupby("backend"):
        t = g["snapshot_time"].sort_values()
        d = t.diff().dt.total_seconds() / 86400
        big = d[d > GAP_DAYS]
        if len(big):
            gap_found = True
            out(f"  {b}: {len(big)} gaps, largest {big.max():.1f} d "
                f"(e.g. ending {t.loc[big.index[0]]:%Y-%m-%d})")
        med = d.median()
        out(f"  {b}: median spacing {med:.2f} d  ({len(t)} snapshots)")
    if not gap_found:
        out("  none")

    return df, unit_cols, value_cols


# ----------------------------- cleaning -------------------------------------
def clean(df, unit_cols):
    section("2. CLEANING")
    n0 = len(df)
    log = []

    # convert T1/T2 to microseconds using their unit column
    for m in ("T1", "T2"):
        u = f"{m}_unit"
        if m in df.columns and u in df.columns:
            factor = df[u].map(UNIT_TO_US)
            unknown = factor.isna() & df[m].notna()
            if unknown.any():
                log.append(f"{m}: {unknown.sum()} rows with unknown unit -> left as NaN")
            df[m] = pd.to_numeric(df[m], errors="coerce") * factor
    log.append("T1/T2 converted to microseconds")

    df = df.dropna(subset=["snapshot_time"])
    log.append(f"dropped rows with bad snapshot_time: {n0 - len(df)}")

    n1 = len(df)
    df = df.drop_duplicates(["backend", "snapshot_time", "qubit"], keep="last")
    log.append(f"dropped duplicate (backend, snapshot_time, qubit): {n1 - len(df)}")

    # physically impossible values -> set to NaN (flag, don't lose the row)
    flags = {}
    for m in ("T1", "T2"):
        if m in df.columns:
            bad = df[m] <= 0
            flags[f"{m} <= 0"] = int(bad.sum())
            df.loc[bad, m] = np.nan
    if "T1" in df.columns and "T2" in df.columns:
        bad = df["T2"] > 2 * df["T1"] * 1.001           # physical limit T2 <= 2*T1
        flags["T2 > 2*T1 (unphysical, kept but flagged)"] = int(bad.sum())
        df["flag_T2_gt_2T1"] = bad
    for m in ("readout_error", "prob_meas0_prep1", "prob_meas1_prep0"):
        if m in df.columns:
            bad = (df[m] < 0) | (df[m] > 1)
            flags[f"{m} outside [0,1]"] = int(bad.sum())
            df.loc[bad, m] = np.nan
    # extreme T1/T2 outliers for information only
    for m in ("T1", "T2"):
        if m in df.columns:
            hi = df[m] > 1000
            flags[f"{m} > 1000 us (suspicious, kept)"] = int(hi.sum())

    for k, v in flags.items():
        log.append(f"flag: {k}: {v}")

    # drop rows with no T1 and no T2 and no readout_error (dead qubits / empty rows)
    present = [m for m in QUESTION_METRICS if m in df.columns]
    n2 = len(df)
    df = df.dropna(subset=present, how="all")
    log.append(f"dropped rows where all of {present} are missing: {n2 - len(df)}")

    df = df.drop(columns=unit_cols).sort_values(["backend", "qubit", "snapshot_time"]).reset_index(drop=True)
    for line in log:
        out("  -", line)
    out(f"\nRows: {n0:,} -> {len(df):,}   columns: {df.shape[1]}")
    return df


# ----------------------------- 3. Q1: T1/T2 stability -----------------------
def t1t2_windows(df, outdir):
    section("3. Q1  T1 / T2 STABILITY OVER 30 / 60 / 90 / 180 DAYS")
    out("Windows end at the last snapshot of each backend. CV = std / mean per qubit "
        "(then the median over qubits is reported).")
    out("median_abs_daily_change is the median, across qubits, of the absolute relative change "
        "between consecutive calendar days (each day is that qubit's median).\n")
    rows = []
    for b, g in df.groupby("backend"):
        end = g["snapshot_time"].max()
        for w in WINDOWS_DAYS:
            gw = g[g["snapshot_time"] > end - pd.Timedelta(days=w)]
            for m in ("T1", "T2"):
                if m not in gw.columns:
                    continue
                per_q = gw.groupby("qubit")[m].agg(["mean", "std", "count"])
                per_q = per_q[per_q["count"] >= 3]
                cv = per_q["std"] / per_q["mean"]
                # day-to-day relative change (one median per qubit per calendar day)
                s = gw.sort_values("snapshot_time")
                daily_q = (
                    s.assign(day=s["snapshot_time"].dt.floor("D"))
                    .groupby(["qubit", "day"], sort=True)[m]
                    .median()
                )
                rel = daily_q.groupby(level="qubit").pct_change().abs()
                # backend-level trend: slope of the daily median, in % per 30 days
                daily = s.groupby(s["snapshot_time"].dt.floor("D"))[m].median().dropna()
                slope_pct = np.nan
                if len(daily) >= 5:
                    x = (daily.index - daily.index[0]).days.values.astype(float)
                    slope = np.polyfit(x, daily.values, 1)[0]
                    slope_pct = 100 * slope * 30 / daily.mean()
                rows.append({
                    "backend": b, "window_days": w, "metric": m,
                    "n_snapshots": gw["snapshot_time"].nunique(),
                    "mean_us": gw[m].mean(), "median_us": gw[m].median(),
                    "p10_us": gw[m].quantile(0.10), "p90_us": gw[m].quantile(0.90),
                    "median_qubit_CV": cv.median(),
                    "p90_qubit_CV": cv.quantile(0.90),
                    "median_abs_daily_change": rel.median(),
                    "trend_pct_per_30d": slope_pct,
                })
    res = pd.DataFrame(rows)
    res.to_csv(outdir / "t1t2_windows.csv", index=False)
    out(df_str(res, index=False))
    out("\nReading guide: lower CV / daily change = more stable. trend_pct_per_30d > 0 means the "
        "backend median is improving; < 0 degrading.")


# ----------------------------- 4. Q2: high-error qubits ---------------------
def high_error(df, outdir, coupling_path):
    section("4. Q2  HIGH-ERROR QUBITS (and spatial clustering)")
    m = HIGH_ERR_METRIC
    if m not in df.columns:
        out(f"{m} not in data, skipped")
        return
    out(f"High-error rule: per-qubit mean {m} over all snapshots > median + {HIGH_ERR_MAD_K} x MAD "
        "(computed across the qubits of one backend).\n")

    per_q = df.groupby(["backend", "qubit"])[[c for c in QUESTION_METRICS if c in df.columns]].mean().reset_index()
    flags = []
    for b, g in per_q.groupby("backend"):
        thr = g[m].median() + HIGH_ERR_MAD_K * mad(g[m])
        g = g.assign(high_error=g[m] > thr, threshold=thr)
        flags.append(g)
        out(f"{b}: threshold {thr:.4f}, high-error qubits {int(g.high_error.sum())}/{len(g)}")
        top = g.sort_values(m, ascending=False).head(10)
        out("  top 10 qubits:", top[["qubit", m]].round(4).values.tolist())
    flagged = pd.concat(flags, ignore_index=True)
    flagged.to_csv(outdir / "high_error_qubits.csv", index=False)

    # distribution of the metric
    q = df.groupby("backend")[m].describe(percentiles=[.5, .9, .99])
    out("\nDistribution of per-row " + m + ":")
    out(df_str(q))

    # spatial test
    if coupling_path is None or not Path(coupling_path).exists():
        out("\nSpatial clustering test SKIPPED: no coupling map.")
        out("  Run `python summarize_ibm.py --fetch-coupling` once (needs your IBM account), then pass "
            "--coupling coupling_map.csv.")
        out("  Note: qubit index order is NOT physical position, so neighbours must come from the coupling map.")
        return

    cm = pd.read_csv(coupling_path)
    out("\nSpatial test: are high-error qubits adjacent to each other more often than chance?")
    out(f"  statistic = number of coupled pairs where BOTH qubits are high-error; "
        f"null = {N_PERM:,} random relabelings of the same number of high-error qubits.\n")
    rng = np.random.default_rng(0)
    rows = []
    for b, g in flagged.groupby("backend"):
        edges = undirected_edges(cm[cm.backend == b])[["q1", "q2"]].values
        n_q = int(max(g.qubit.max(), edges.max())) + 1
        hi = np.zeros(n_q, dtype=bool)
        hi[g.loc[g.high_error, "qubit"].values] = True
        k = int(hi.sum())
        obs = int((hi[edges[:, 0]] & hi[edges[:, 1]]).sum())
        null = np.empty(N_PERM)
        for i in range(N_PERM):
            r = np.zeros(n_q, dtype=bool)
            r[rng.choice(n_q, k, replace=False)] = True
            null[i] = (r[edges[:, 0]] & r[edges[:, 1]]).sum()
        p = (np.sum(null >= obs) + 1) / (N_PERM + 1)
        rows.append({"backend": b, "n_high": k, "adjacent_high_pairs": obs,
                     "expected_by_chance": null.mean(), "p_value_clustered": p})
    out(df_str(pd.DataFrame(rows), index=False))
    out("\nSmall p (< 0.05) = high-error qubits cluster; large p = consistent with uniform scatter. "
        "With few high-error qubits the test has low power.")


# ----------------------------- 4b. chip-wide events -------------------------
def chip_events(df, outdir):
    section("4b. CHIP-WIDE EVENTS (stale data, chip-wide shifts)")
    out(f"Stale = the same calibration is reported for >= {STALE_MIN_DAYS:g} days (not new measurements).")
    out(f"Shift = chip daily median differs from its centered {SHIFT_WINDOW_DAYS}-day rolling median by "
        + ", ".join(f"{m} > {t:.0%}" for m, t in SHIFT_THRESHOLD.items()) + " for >= 3 days.\n")
    ev = detect_chip_events(df)
    ev.to_csv(outdir / "chip_events.csv", index=False)
    out(df_str(ev, index=False) if len(ev) else "No chip-wide events found.")
    return ev


# ----------------------------- 5. Q3: glitches ------------------------------
def _detect_series(t, x, log, factor):
    """Glitch events in one qubit's series (x = qubit / chip-median ratio, in time order).

    Walks forward through the calibrations. The baseline is the median of the previous
    GLITCH_WINDOW *normal* values (values inside an event are left out, so the baseline
    does not follow a dip and the return to normal is not flagged as a second glitch).
    A value starts an event if it is > the minimum change away from the baseline AND either
    > GLITCH_Z robust z-scores away or still away for GLITCH_CONFIRM calibrations in a row. The baseline is then frozen and the event lasts until the
    series comes back within the minimum change:
      - back within GLITCH_SPIKE_MAX_DAYS          -> 'spike'
      - back later, within GLITCH_TRACK_DAYS       -> 'shift' (returned)
      - not back within GLITCH_TRACK_DAYS / at end -> 'shift' (persistent; the new level
                                                      becomes the baseline)
    Returns (events, expected) - expected = baseline ratio at every snapshot (NaN before
    enough history), drawn as the "expected" line in the dashboard.
    """
    y = np.log10(x) if log else x
    n = len(y)
    expected = np.full(n, np.nan)
    hist, events = [], []          # hist: normal values only -> baseline level

    def away(v, base, sign):
        d = (v - base) if log else (v - base) / abs(base)
        thr = np.log10(factor) if log else GLITCH_MIN_REL_CHANGE
        return sign * d > thr

    i = 0
    while i < n:
        h = np.asarray(hist[-GLITCH_WINDOW:])
        if len(h) < GLITCH_MIN_PERIODS:
            hist.append(y[i])
            i += 1
            continue
        base = np.median(h)
        # noise scale (MAD) from ALL recent values, events included: leaving the jumps out
        # would make a noisy qubit look calm and flag its normal ups and downs
        w = y[max(0, i - GLITCH_WINDOW):i]
        floor = np.log10(1.02) if log else 0.02 * abs(base)     # noise floor: 2% of baseline
        scale = max(1.4826 * np.median(np.abs(w - np.median(w))), floor)
        z = (y[i] - base) / scale
        sign = 1 if z > 0 else -1
        expected[i] = base
        big = abs(z) > GLITCH_Z and away(y[i], base, sign)
        # a noisy qubit can move a lot without a big z-score: a move that lasts
        # GLITCH_CONFIRM calibrations in a row is real anyway
        lasts = (i + GLITCH_CONFIRM <= n
                 and all(away(v, base, sign) for v in y[i:i + GLITCH_CONFIRM]))
        if not (big or lasts):
            hist.append(y[i])
            i += 1
            continue
        # event starts at i: follow it with the baseline frozen
        j = i + 1
        while j < n and away(y[j], base, sign) and (t[j] - t[i]).total_seconds() / 86400 <= GLITCH_TRACK_DAYS:
            j += 1
        returned = j < n and not away(y[j], base, sign)
        end = t[j] if j < n else t[n - 1]
        days = (end - t[i]).total_seconds() / 86400
        expected[i:j] = base
        events.append(dict(i=i, base=base, z=z, sign=sign, end=end, days=days, returned=returned,
                           kind="spike" if returned and days <= GLITCH_SPIKE_MAX_DAYS else "shift"))
        if not returned:                       # persistent new level: let the baseline follow it
            hist.extend(y[i:j])
        i = j
    if log:
        expected = 10 ** expected
    return events, expected


def glitches(df, outdir):
    section("5. Q3  GLITCHES (sudden changes of one qubit relative to the rest of its chip)")
    out("Each value is first divided by the chip median of the same snapshot, so changes that hit "
        "the whole chip at once (see section 4b) cancel out and only qubit-level changes remain.")
    out(f"Only distinct calibrations are used (a calibration repeated in several snapshots counts once). "
        f"An event starts when this ratio changed by > {GLITCH_MIN_REL_CHANGE:.0%} (T1, T2) or by a factor > "
        + ", ".join(f"{f:g} for {m}" for m, f in GLITCH_LOG_METRICS.items())
        + f" from the median of the previous {GLITCH_WINDOW} normal calibrations, AND it is either "
        f"> {GLITCH_Z} robust z-scores away or stays away for {GLITCH_CONFIRM} calibrations in a row.")
    out(f"Spike = back to the baseline within {GLITCH_SPIKE_MAX_DAYS:g} days. Level shift = stays away "
        f"longer; counted once (the return to normal is not a second event).")
    out("CAUTION: IBM publishes about one calibration per day, so this finds jumps between "
        "consecutive calibrations, not spikes inside a day.\n")

    events, expected = [], []
    for m in [c for c in QUESTION_METRICS if c in df.columns]:
        log = m in GLITCH_LOG_METRICS
        factor = GLITCH_LOG_METRICS.get(m, 1 + GLITCH_MIN_REL_CHANGE)
        chip = df.groupby(["backend", "snapshot_time"])[m].transform("median")
        ratio_all = df[m] / chip.where(chip > 0)
        if log:
            ratio_all = ratio_all.where(ratio_all > 0)
        for (b, q), g in df.assign(_ratio=ratio_all, _chip=chip).groupby(["backend", "qubit"]):
            g_all = g.sort_values("snapshot_time").dropna(subset=[m, "_ratio"])
            # one value per calibration: IBM repeats the same calibration in ~4 snapshots, and
            # counting the copies as separate measurements would make the noise look too small
            g = g_all[g_all[m].diff().ne(0)]
            if len(g) < GLITCH_MIN_PERIODS + 1:
                continue
            t = list(g["snapshot_time"])
            ev_q, exp_q = _detect_series(t, g["_ratio"].to_numpy(float), log, factor)
            chip_q = g["_chip"].to_numpy(float)
            # expected ratio carried forward to the repeated snapshots, times their chip median
            exp_ratio = pd.Series(exp_q, index=g.index).reindex(g_all.index).ffill()
            expected.append(pd.DataFrame({"backend": b, "qubit": q, "snapshot_time": g_all["snapshot_time"],
                                          "metric": m, "expected": exp_ratio * g_all["_chip"]}))
            for e in ev_q:
                i = e["i"]
                base_ratio = 10 ** e["base"] if log else e["base"]
                ratio = g["_ratio"].iat[i]
                up = e["sign"] > 0
                events.append({"backend": b, "qubit": q, "metric": m, "snapshot_time": t[i],
                               "end_time": e["end"], "duration_days": round(e["days"], 2),
                               "kind": e["kind"], "returned": e["returned"],
                               "value": g[m].iat[i], "baseline": base_ratio * chip_q[i],
                               "chip_median": chip_q[i], "rel_change": ratio / base_ratio - 1,
                               "robust_z": e["z"], "direction": "up" if up else "down",
                               # worse = lower coherence time or higher error
                               "worse": (not up) if m in ("T1", "T2") else up})
    ev = pd.DataFrame(events)
    ev.to_csv(outdir / "glitches.csv", index=False)
    # expected value of every qubit at every snapshot (for the dashboard), wide: one column per metric
    exp = (pd.concat(expected).pivot_table(index=["backend", "qubit", "snapshot_time"], columns="metric",
                                          values="expected").add_prefix("expected_").reset_index())
    exp.to_csv(outdir / "glitch_expected.csv.gz", index=False, float_format="%.6g")
    if ev.empty:
        out("No glitches detected with these thresholds.")
        return

    obs = (df.melt(id_vars=["backend", "qubit", "snapshot_time"],
                   value_vars=[c for c in QUESTION_METRICS if c in df.columns], var_name="metric")
             .dropna(subset=["value"]).groupby(["backend", "metric"]).size().rename("n_obs"))
    rate = (ev.assign(col=ev["kind"] + "_" + ev["direction"])
              .groupby(["backend", "metric", "col"]).size().unstack(fill_value=0)
              .assign(total=lambda d: d.sum(axis=1)).join(obs))
    rate["events_per_1000_obs"] = 1000 * rate["total"] / rate["n_obs"]
    rate = rate.reset_index()
    rate.to_csv(outdir / "glitch_rates.csv", index=False)
    out(df_str(rate, index=False))

    out("\nMedian duration (days) by kind:")
    out(df_str(ev.groupby(["metric", "kind"])["duration_days"].median().unstack()))

    out("\nQubits with the most events (top 10 per backend, all metrics):")
    top = ev.groupby(["backend", "qubit"]).size().rename("n_events").reset_index()
    for b, g in top.groupby("backend"):
        out(f"  {b}: {g.sort_values('n_events', ascending=False).head(10)[['qubit', 'n_events']].values.tolist()}")

    share = ev.groupby(["backend", "qubit"]).ngroups
    out(f"\nQubit-backend pairs with >= 1 event: {share}")
    out("Largest 5 events:")
    out(df_str(ev.reindex(ev.rel_change.abs().sort_values(ascending=False).index).head(5), index=False))


# ----------------------------- main -----------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="ibm_calibration_history.csv")
    ap.add_argument("--coupling", default=None, help="coupling_map.csv (backend,q1,q2)")
    ap.add_argument("--outdir", default="ibm_summary")
    ap.add_argument("--fetch-coupling", action="store_true")
    args = ap.parse_args()

    if args.fetch_coupling:
        fetch_coupling()
        return

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df, unit_cols, _ = load_and_check(args.csv)
    df = clean(df, unit_cols)
    df.to_csv(outdir / "ibm_calibration_clean.csv", index=False)
    out(f"Saved cleaned data to {outdir / 'ibm_calibration_clean.csv'}")

    t1t2_windows(df, outdir)
    high_error(df, outdir, args.coupling)
    chip_events(df, outdir)
    glitches(df, outdir)

    (outdir / "summary.txt").write_text("\n".join(out.lines), encoding="utf-8")
    print(f"\nAll outputs in {outdir}/  (paste summary.txt back to me to interpret)")


if __name__ == "__main__":
    main()