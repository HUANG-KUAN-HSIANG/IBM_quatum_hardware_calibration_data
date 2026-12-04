"""
Build the small data files used by dashboard.py.

Run once (needs the outputs of summarize_ibm.py):

    python prepare_dashboard_data.py

Inputs
    ibm_summary/ibm_calibration_clean.csv   one row per (backend, snapshot, qubit), ~305k rows
    ibm_summary/glitches.csv                glitch events detected by summarize_ibm.py
    ibm_summary/chip_events.csv             stale periods + chip-wide shifts (summarize_ibm.py)
    coupling_map.csv                        qubit connections (backend, q1, q2)

Outputs in dashboard_data/
    daily.csv.gz      per (backend, qubit, day) median of each metric  (~81k rows)
    calib.csv.gz      every distinct calibration of each qubit (a row only when a value
                      changed since the previous snapshot) - for the qubit view
    chip.csv.gz       chip median of each metric per snapshot - reference line in the qubit view
    glitches.csv.gz   glitch events, one row per event (repeated snapshots of the
                      same calibration are collapsed into one event)
    events.csv        chip-wide events (stale data, chip-wide shifts)
    layout.csv        2-D position of every qubit on the heavy-hex lattice (same as plot_ibm.py)
    edges.csv         coupling map, each coupler once (q1 < q2)
"""

from pathlib import Path

import pandas as pd

from common import METRICS, chip_layout, daily_medians, detect_chip_events, undirected_edges

ROOT = Path(__file__).resolve().parent
CLEAN = ROOT / "ibm_summary" / "ibm_calibration_clean.csv"
GLITCHES = ROOT / "ibm_summary" / "glitches.csv"
EVENTS = ROOT / "ibm_summary" / "chip_events.csv"
COUPLING = ROOT / "coupling_map.csv"
OUT = ROOT / "dashboard_data"

COLS = list(METRICS)


def load_clean():
    return pd.read_csv(CLEAN, usecols=["backend", "snapshot_time", "qubit", *COLS])


def build_daily(df):
    daily = daily_medians(df, COLS)
    daily.to_csv(OUT / "daily.csv.gz", index=False, float_format="%.6g")
    print(f"daily.csv.gz      {len(daily):>7} rows (from {len(df)} snapshot rows)")


def build_calibrations(df):
    df = df.assign(snapshot_time=pd.to_datetime(df["snapshot_time"], utc=True))
    df = df.sort_values(["backend", "qubit", "snapshot_time"])
    prev = df.groupby(["backend", "qubit"])[COLS].shift()
    same = ((df[COLS] == prev) | (df[COLS].isna() & prev.isna())).all(axis=1)
    calib = df[~same].copy()
    calib["snapshot_time"] = calib["snapshot_time"].dt.strftime("%Y-%m-%d %H:%M")
    calib.to_csv(OUT / "calib.csv.gz", index=False, float_format="%.6g")
    print(f"calib.csv.gz      {len(calib):>7} distinct calibrations")

    chip = (df.groupby(["backend", "snapshot_time"], as_index=False)[COLS].median())
    chip["snapshot_time"] = chip["snapshot_time"].dt.strftime("%Y-%m-%d %H:%M")
    chip.to_csv(OUT / "chip.csv.gz", index=False, float_format="%.6g")
    print(f"chip.csv.gz       {len(chip):>7} snapshots")


def build_glitches():
    g = pd.read_csv(GLITCHES)
    g = g[[c for c in ["backend", "qubit", "metric", "snapshot_time", "value", "baseline",
                       "chip_median", "direction"] if c in g.columns]]
    g["snapshot_time"] = pd.to_datetime(g["snapshot_time"], utc=True)
    g = g.sort_values(["backend", "qubit", "metric", "snapshot_time"])
    # The same calibration value is often reported in several consecutive 6-hour
    # snapshots; keep only the first snapshot of each run -> one row per event.
    key = ["backend", "qubit", "metric"]
    same_as_prev = (g[key + ["value"]] == g.groupby(key)[key + ["value"]].shift()).all(axis=1)
    events = g[~same_as_prev].copy()
    events["date"] = events["snapshot_time"].dt.strftime("%Y-%m-%d")
    events["snapshot_time"] = events["snapshot_time"].dt.strftime("%Y-%m-%d %H:%M")
    events.to_csv(OUT / "glitches.csv.gz", index=False, float_format="%.6g")
    print(f"glitches.csv.gz   {len(events):>7} events (from {len(g)} flagged snapshots)")


def build_events(df):
    ev = pd.read_csv(EVENTS) if EVENTS.exists() else detect_chip_events(df)
    ev.to_csv(OUT / "events.csv", index=False)
    print(f"events.csv        {len(ev):>7} chip-wide events")


def build_layout():
    cm = undirected_edges(pd.read_csv(COUPLING))
    pos = chip_layout(cm[["q1", "q2"]].values)
    pd.DataFrame([(q, x, y) for q, (x, y) in pos.items()], columns=["qubit", "x", "y"]) \
      .sort_values("qubit").to_csv(OUT / "layout.csv", index=False, float_format="%.5f")
    cm.to_csv(OUT / "edges.csv", index=False)
    print(f"layout.csv        {len(pos):>7} qubits; edges.csv {len(cm)} couplers")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    clean = load_clean()
    build_daily(clean)
    build_calibrations(clean)
    build_glitches()
    build_events(clean)
    build_layout()
    print("done ->", OUT)
