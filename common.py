"""
Settings and helpers shared by summarize_ibm.py, plot_ibm.py, prepare_dashboard_data.py
and dashboard.py, so the static figures and the dashboard always use the same
colors, color ranges, chip layout and event definitions.

Only needs pandas + numpy (networkx only for the fallback chip layout).
"""

import numpy as np
import pandas as pd

# ----------------------------- style -----------------------------------------
BACKENDS = ["ibm_fez", "ibm_kingston", "ibm_marrakesh"]
BACKEND_COLORS = {            # categorical slots 1-3 (colorblind-validated order)
    "ibm_fez": "#2a78d6",       # blue
    "ibm_kingston": "#eb6834",  # orange
    "ibm_marrakesh": "#1baf7a", # aqua
}
INK, INK_2, MUTED, GRID, SURFACE, PAGE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#ffffff", "#f6f5f2"
NODATA = "#dddcd7"            # cells / qubits without data (darker than the lightest color step)
FONT = "Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"

# Event colors (stale data, chip-wide shifts) - used as light bands / strips
STALE_COLOR = "#8a8984"
SHIFT_COLOR = "#c98a00"

LOG_FLOOR = 1e-4              # probabilities can be exactly 0; clip before log10

# One-hue sequential scales, trimmed so the lightest step is still a visible tint
# (pure white would be confused with the background or with "no data").
SEQ_BLUE = [[0, "#d4e4f7"], [0.5, "#5b9bd9"], [1, "#0b3d7a"]]
SEQ_ORANGE = [[0, "#fde0c8"], [0.5, "#f08a4b"], [1, "#8a2c06"]]
SEQ_PURPLE = [[0, "#e4dcf3"], [0.5, "#9a7fd0"], [1, "#43257f"]]

METRICS = {
    # key: label, unit, log by default, colorscale, which direction is better, description
    "T1": dict(label="T1", unit="µs", log=False, cmap=SEQ_BLUE, better="high",
               desc="Relaxation time (longer is better)"),
    "T2": dict(label="T2", unit="µs", log=False, cmap=SEQ_BLUE, better="high",
               desc="Dephasing time (longer is better)"),
    "readout_error": dict(label="Readout error", unit="", log=True, cmap=SEQ_ORANGE, better="low",
                          desc="Probability of a wrong measurement (lower is better)"),
    "prob_meas0_prep1": dict(label="P(meas 0 | prep 1)", unit="", log=True, cmap=SEQ_ORANGE,
                             better="low",
                             desc="Prepared |1>, measured 0 - mostly decay during readout"),
    "prob_meas1_prep0": dict(label="P(meas 1 | prep 0)", unit="", log=True, cmap=SEQ_ORANGE,
                             better="low",
                             desc="Prepared |0>, measured 1 - thermal excitation / misassignment"),
    "readout_length": dict(label="Readout length", unit="ns", log=False, cmap=SEQ_PURPLE,
                           better=None, desc="Duration of the measurement pulse"),
}
PROB_METRICS = {"readout_error", "prob_meas0_prep1", "prob_meas1_prep0"}


def mlabel(m):
    u = METRICS[m]["unit"]
    return f"{METRICS[m]['label']} ({u})" if u else METRICS[m]["label"]


# Word for the "worst" end of each metric, matching worst_qubits() below.
WORST_WORD = {"high": "lowest", "low": "highest", None: "longest"}


def worst_qubits(values, metric, n=1):
    """The n worst entries of `values` (a Series indexed by qubit, or by (backend, qubit)):
    lowest if higher is better (T1, T2), highest if lower is better (errors); for
    metrics without a better direction (readout length) the longest."""
    v = values.dropna()
    return v.nsmallest(n) if METRICS[metric]["better"] == "high" else v.nlargest(n)


def mpl_cmap(metric):
    """Matplotlib version of the metric's colorscale (NaN drawn in NODATA gray)."""
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list(metric, [(p, c) for p, c in METRICS[metric]["cmap"]])
    cm.set_bad(NODATA)
    return cm


# ----------------------------- color range -----------------------------------
# ONE rule everywhere: the color range of a metric is the 2nd-98th percentile of
# all per-qubit DAILY medians, pooled over the three backends and the full period.
# So the same color means the same value in every figure, every backend and every
# dashboard view (values outside the range are drawn in the end colors).
COLOR_PCT = (2, 98)


def color_range(values, log=False):
    """(lo, hi) in data units."""
    v = pd.Series(values).dropna().to_numpy(dtype=float)
    if log:
        v = v[v > 0]
    lo, hi = np.percentile(v, COLOR_PCT)
    if log:
        lo = max(lo, LOG_FLOOR)
    return float(lo), float(hi if hi > lo else lo * 1.001 + 1e-12)


def daily_medians(df, metrics):
    """Per (backend, qubit, calendar day UTC) median of each metric; `date` as ISO string."""
    t = pd.to_datetime(df["snapshot_time"], utc=True)
    d = df.assign(date=t.dt.strftime("%Y-%m-%d"))
    return (d.groupby(["backend", "qubit", "date"], as_index=False)[metrics].median()
             .sort_values(["backend", "date", "qubit"]))


def all_days(first, last):
    """Every calendar day between two dates (ISO strings) - days without data included."""
    return list(pd.date_range(first[:10], last[:10], freq="D").strftime("%Y-%m-%d"))


# ----------------------------- coupling map ----------------------------------
def undirected_edges(cm):
    """coupling_map.csv lists every coupler twice (q1->q2 and q2->q1); keep each once,
    as (backend, q1, q2) with q1 < q2, sorted."""
    q1 = cm[["q1", "q2"]].min(axis=1)
    q2 = cm[["q1", "q2"]].max(axis=1)
    return (pd.DataFrame({"backend": cm["backend"], "q1": q1, "q2": q2})
              .drop_duplicates().sort_values(["backend", "q1", "q2"]).reset_index(drop=True))


# ----------------------------- chip layout -----------------------------------
def chip_layout(edges):
    """Positions of the qubits on the physical heavy-hex lattice.

    `edges`: iterable of (q1, q2). Heron chips are rows of consecutively numbered
    qubits (q, q+1 coupled) joined by single "bridge" qubits; rows are drawn as
    horizontal lines (row i at y = -2i) and each bridge sits between the two row
    qubits it connects. Falls back to a kamada-kawai layout for any other topology.
    Returns {qubit: (x, y)}.
    """
    pairs = {tuple(sorted((int(a), int(b)))) for a, b in edges if a != b}
    nodes = sorted({q for p in pairs for q in p})
    nbr = {q: set() for q in nodes}
    for a, b in pairs:
        nbr[a].add(b)
        nbr[b].add(a)

    # rows = maximal runs of consecutive integers that are coupled (q, q+1), length >= 4
    rows, run = [], [nodes[0]]
    for q in nodes[1:]:
        if q == run[-1] + 1 and (run[-1], q) in pairs:
            run.append(q)
        else:
            rows.append(run)
            run = [q]
    rows.append(run)
    rows = [r for r in rows if len(r) >= 4]

    pos = {}
    for i, r in enumerate(rows):
        for k, q in enumerate(r):
            pos[q] = (float(k), -2.0 * i)
    ok = len(rows) >= 2
    for q in nodes:
        if q in pos:
            continue
        placed = [pos[n] for n in nbr[q] if n in pos]
        if len(placed) == 2 and placed[0][0] == placed[1][0] and abs(placed[0][1] - placed[1][1]) == 2:
            pos[q] = (placed[0][0], (placed[0][1] + placed[1][1]) / 2)
        else:
            ok = False
            break
    if ok:
        return pos

    import networkx as nx         # unknown topology: generic graph layout
    g = nx.Graph(list(pairs))
    try:
        return {q: tuple(p) for q, p in nx.kamada_kawai_layout(g).items()}
    except Exception:
        return {q: tuple(p) for q, p in nx.spring_layout(g, seed=0, iterations=500).items()}


# ----------------------------- chip-wide events ------------------------------
# Stale data: the chip keeps reporting exactly the same calibration (>= 95% of
# qubits unchanged) for at least STALE_MIN_DAYS, over at least STALE_MIN_SNAPSHOTS
# snapshots (so a plain gap in the download, with few snapshots, is not "stale").
STALE_SAME_SHARE = 0.95
STALE_MIN_DAYS = 3.0
STALE_MIN_SNAPSHOTS = 8
# Chip-wide shift: the chip's daily median differs from its own centered
# SHIFT_WINDOW_DAYS rolling median by more than SHIFT_THRESHOLD, for at least
# SHIFT_MIN_DAYS days in a row (one missing/normal day inside a run is bridged).
SHIFT_WINDOW_DAYS = 61
SHIFT_THRESHOLD = {"T1": 0.20, "T2": 0.20, "readout_error": 0.40}
SHIFT_MIN_DAYS = 3


def _fmt_t(t):
    return pd.Timestamp(t).strftime("%Y-%m-%d %H:%M")


def detect_chip_events(df):
    """Chip-wide events per backend. `df`: one row per (backend, snapshot_time, qubit).

    Returns columns: backend, kind ('stale' | 'shift'), metric ('all' for stale),
    start, end ('YYYY-MM-DD HH:MM', UTC, end exclusive), days, rel_change, note.
    """
    df = df.assign(snapshot_time=pd.to_datetime(df["snapshot_time"], utc=True))
    rows = []
    for b, g in df.groupby("backend"):
        # --- stale: same T1 vector reported over and over
        w = g.pivot(index="snapshot_time", columns="qubit", values="T1").sort_index()
        same = (w.eq(w.shift()) | (w.isna() & w.shift().isna())).mean(axis=1) >= STALE_SAME_SHARE
        run_id = (~same).cumsum().to_numpy()
        times = w.index.to_series()
        nxt = times.shift(-1)
        for _, idx in times.groupby(run_id).groups.items():
            first, last = idx[0], idx[-1]
            end = nxt[last] if pd.notna(nxt[last]) else last
            days = (end - first).total_seconds() / 86400
            if days >= STALE_MIN_DAYS and len(idx) >= STALE_MIN_SNAPSHOTS:
                rows.append(dict(backend=b, kind="stale", metric="all", start=_fmt_t(first),
                                 end=_fmt_t(end), days=round(days, 2), rel_change=np.nan,
                                 note=f"same calibration reported in {len(idx)} snapshots"))

        # --- shift: chip daily median far from its rolling baseline
        day = g.snapshot_time.dt.floor("D")
        for m, thr in SHIFT_THRESHOLD.items():
            if m not in g.columns:
                continue
            med = g.groupby(day)[m].median()
            med = med.reindex(pd.date_range(med.index.min(), med.index.max(), freq="D"))
            base = med.rolling(SHIFT_WINDOW_DAYS, center=True, min_periods=15).median()
            rel = med / base - 1
            flag = (rel.abs() > thr).astype(float).where(med.notna())   # NaN = no data that day
            sign = np.sign(rel).where(flag == 1)
            # bridge single missing / normal days inside a run with the same sign
            fill = flag.copy()
            for i in range(1, len(flag) - 1):
                if flag.iloc[i] != 1 and flag.iloc[i - 1] == 1 and flag.iloc[i + 1] == 1 \
                        and sign.iloc[i - 1] == sign.iloc[i + 1]:
                    fill.iloc[i] = 1
            on = (fill == 1).to_numpy()
            i = 0
            while i < len(on):
                if not on[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                if j - i + 1 >= SHIFT_MIN_DAYS:
                    r = rel.iloc[i:j + 1]
                    rows.append(dict(backend=b, kind="shift", metric=m,
                                     start=_fmt_t(rel.index[i]),
                                     end=_fmt_t(rel.index[j] + pd.Timedelta(days=1)),
                                     days=j - i + 1, rel_change=round(float(r.median()), 3),
                                     note=f"chip median {r.median():+.0%} vs. {SHIFT_WINDOW_DAYS}-day baseline"))
                i = j + 1
    cols = ["backend", "kind", "metric", "start", "end", "days", "rel_change", "note"]
    return pd.DataFrame(rows, columns=cols).sort_values(["backend", "start", "kind"]).reset_index(drop=True)


def events_for(events, backend, metric):
    """Events relevant to one backend + metric (stale periods affect every metric)."""
    if events is None or events.empty:
        return events
    e = events[(events.backend == backend) & ((events.metric == metric) | (events.kind == "stale"))]
    return e
