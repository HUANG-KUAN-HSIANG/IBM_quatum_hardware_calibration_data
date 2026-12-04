"""
Build the small data files used by dashboard.py.

Run once (needs the outputs of summarize_ibm.py):

    python prepare_dashboard_data.py

Inputs
    ibm_summary/ibm_calibration_clean.csv   one row per (backend, snapshot, qubit), ~305k rows
    ibm_summary/glitches.csv                glitch events (spikes, level shifts) from summarize_ibm.py
    ibm_summary/glitch_expected.csv.gz      expected value of each qubit (glitch baseline) per snapshot
    ibm_summary/chip_events.csv             stale periods + chip-wide shifts (summarize_ibm.py)
    coupling_map.csv                        qubit connections (backend, q1, q2)

Outputs in dashboard_data/
    daily.csv.gz      per (backend, qubit, day) median of each metric and of its expected
                      value (~81k rows)
    calib.csv.gz      every distinct calibration of each qubit (a row only when a value
                      changed since the previous snapshot) + expected values - qubit view
    chip.csv.gz       chip median of each metric per snapshot - reference line in the qubit view
    glitches.csv.gz   glitch events, one row per event (spike or level shift)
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
EXPECTED = ROOT / "ibm_summary" / "glitch_expected.csv.gz"
EVENTS = ROOT / "ibm_summary" / "chip_events.csv"
COUPLING = ROOT / "coupling_map.csv"
OUT = ROOT / "dashboard_data"

COLS = list(METRICS)


def load_clean():
    """Cleaned snapshots + the expected value (glitch baseline) of every qubit."""
    df = pd.read_csv(CLEAN, usecols=["backend", "snapshot_time", "qubit", *COLS])
    exp = pd.read_csv(EXPECTED)
    return df.merge(exp, on=["backend", "qubit", "snapshot_time"], how="left")


def exp_cols(df):
    return [c for c in df.columns if c.startswith("expected_")]


def build_daily(df):
    daily = daily_medians(df, COLS + exp_cols(df))
    daily.to_csv(OUT / "daily.csv.gz", index=False, float_format="%.6g")
    print(f"daily.csv.gz      {len(daily):>7} rows (from {len(df)} snapshot rows)")


def build_calibrations(df):
    df = df.assign(snapshot_time=pd.to_datetime(df["snapshot_time"], utc=True))
    df = df.sort_values(["backend", "qubit", "snapshot_time"])
    cols = COLS + exp_cols(df)
    prev = df.groupby(["backend", "qubit"])[cols].shift()
    same = ((df[cols] == prev) | (df[cols].isna() & prev.isna())).all(axis=1)
    calib = df[~same].copy()
    calib["snapshot_time"] = calib["snapshot_time"].dt.strftime("%Y-%m-%d %H:%M")
    calib.to_csv(OUT / "calib.csv.gz", index=False, float_format="%.6g")
    print(f"calib.csv.gz      {len(calib):>7} distinct calibrations")

    chip = (df.groupby(["backend", "snapshot_time"], as_index=False)[COLS].median())
    chip["snapshot_time"] = chip["snapshot_time"].dt.strftime("%Y-%m-%d %H:%M")
    chip.to_csv(OUT / "chip.csv.gz", index=False, float_format="%.6g")
    print(f"chip.csv.gz       {len(chip):>7} snapshots")


def build_glitches():
    # summarize_ibm.py already writes one row per event (a run of repeated snapshots
    # of the same calibration belongs to the event that it is part of).
    events = pd.read_csv(GLITCHES)[["backend", "qubit", "metric", "snapshot_time", "end_time",
                                    "duration_days", "kind", "returned", "value", "baseline",
                                    "chip_median", "direction", "worse"]]
    events = events.sort_values(["backend", "qubit", "metric", "snapshot_time"])
    for c in ("snapshot_time", "end_time"):
        events[c] = pd.to_datetime(events[c], utc=True)
    events["date"] = events["snapshot_time"].dt.strftime("%Y-%m-%d")
    for c in ("snapshot_time", "end_time"):
        events[c] = events[c].dt.strftime("%Y-%m-%d %H:%M")
    events.to_csv(OUT / "glitches.csv.gz", index=False, float_format="%.6g")
    print(f"glitches.csv.gz   {len(events):>7} events (spikes + level shifts)")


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
