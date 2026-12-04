"""
Visualisations for the IBM calibration data: qubit connection map + qubit features.

Needs:  pip install pandas numpy matplotlib seaborn networkx scipy

Usage
-----
    python plot_ibm.py                                   # uses defaults below
    python plot_ibm.py --clean ibm_summary/ibm_calibration_clean.csv \
                       --coupling coupling_map.csv --outdir figures

Inputs
    --clean     cleaned CSV written by summarize_ibm.py
    --coupling  coupling_map.csv (backend,q1,q2) written by `summarize_ibm.py --fetch-coupling`
    --events    chip_events.csv written by summarize_ibm.py (recomputed if missing)

Figures (PNG, 200 dpi) in --outdir
    fig1_chip_map_T1.png / _T2.png / _readout_error.png   chip graph, nodes colored by per-qubit median
    fig2_distributions.png                                 histograms + box plots per backend
    fig3_heatmap_T1.png / _readout_error.png               qubit x day heatmap (drift + chip-wide events)
    fig4_correlations.png                                  Spearman correlation of per-qubit features

Colors, color ranges and the chip layout come from common.py and are the same as in the dashboard.
"""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Patch, Rectangle

from common import (BACKEND_COLORS, GRID, INK, INK_2, METRICS, SHIFT_COLOR, STALE_COLOR, all_days,
                    chip_layout, color_range, daily_medians, detect_chip_events, events_for, mlabel,
                    mpl_cmap)

CMAP_DIV = LinearSegmentedColormap.from_list(   # blue <-> grey <-> red, grey midpoint
    "div", ["#256abf", "#f0efec", "#e34948"])

FEATURES = ["T1", "T2", "readout_error"]


def set_style():
    sns.set_theme(style="whitegrid", rc={
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "grid.color": GRID, "grid.linewidth": 0.6,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2,
        "ytick.color": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False,
    })


def save(fig, outdir, name):
    path = outdir / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def make_norm(feat, daily):
    """Shared color normalisation (common.color_range rule: P2-P98 of daily per-qubit medians)."""
    log = METRICS[feat]["log"]
    lo, hi = color_range(daily[feat], log)
    return LogNorm(vmin=lo, vmax=hi) if log else Normalize(lo, hi)


def style_colorbar(cb, feat, label):
    cb.set_label(label)
    if METRICS[feat]["log"]:
        cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    cb.outline.set_visible(False)


# ----------------------------- data -----------------------------------------
def load(clean_path, coupling_path):
    df = pd.read_csv(clean_path, low_memory=False)
    df["snapshot_time"] = pd.to_datetime(df["snapshot_time"], utc=True)
    cm = pd.read_csv(coupling_path)
    backends = [b for b in BACKEND_COLORS if b in df.backend.unique()]
    graphs = {}
    for b in backends:
        e = cm[cm.backend == b][["q1", "q2"]].values
        g = nx.Graph()
        g.add_nodes_from(sorted(df[df.backend == b].qubit.unique()))
        g.add_edges_from(map(tuple, e))
        graphs[b] = g
    return df, graphs, backends


def shared_layout(graphs):
    """One layout for all chips (the physical heavy-hex lattice) so the panels are comparable."""
    edges = set()
    for g in graphs.values():
        edges |= set(g.edges)
    return chip_layout(edges)


# ----------------------------- fig 1: chip maps -----------------------------
def fig_chip_maps(df, daily, graphs, backends, pos, outdir):
    for feat in FEATURES:
        if feat not in df.columns:
            continue
        meta = METRICS[feat]
        med = df.groupby(["backend", "qubit"])[feat].median()
        norm = make_norm(feat, daily)
        cmap = mpl_cmap(feat)

        fig, axes = plt.subplots(1, len(backends), figsize=(5.6 * len(backends), 3.9), squeeze=False)
        for ax, b in zip(axes[0], backends):
            g = graphs[b]
            nodes = list(g.nodes)
            v = med[b].reindex(nodes).to_numpy(dtype=float)
            nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#b9b8b2", width=1.0)
            coll = nx.draw_networkx_nodes(g, pos, nodelist=nodes, ax=ax, node_size=95,
                                          node_color=cmap(norm(np.ma.masked_invalid(v))),
                                          edgecolors="#9a9994", linewidths=0.6)
            coll.set_zorder(2)
            # label the 5 worst qubits (lowest coherence / highest error) next to the node
            worst = (med[b].nlargest(5) if meta["better"] == "low" else med[b].nsmallest(5)).index
            for q in worst:
                x, y = pos[q]
                ax.annotate(str(q), (x, y), xytext=(0, 7), textcoords="offset points", ha="center",
                            va="bottom", fontsize=7, fontweight="bold", color=INK, zorder=3)
            ax.set_title(f"{b}  ({g.number_of_edges()} couplers)")
            ax.set_aspect("equal")
            ax.set_axis_off()
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02, aspect=30, extend="both")
        style_colorbar(cb, feat, f"Median {mlabel(feat)}, full period")
        fig.suptitle(f"Chip connectivity colored by median {mlabel(feat)}  (numbers = 5 worst qubits, gray = no data)",
                     x=0.01, y=1.06, ha="left", fontsize=12, fontweight="bold", color=INK)
        save(fig, outdir, f"fig1_chip_map_{feat}.png")


# ----------------------------- fig 2: distributions -------------------------
def fig_distributions(df, backends, outdir):
    feats = [f for f in FEATURES if f in df.columns]
    fig, axes = plt.subplots(2, len(feats), figsize=(4.6 * len(feats), 7))
    axes = np.atleast_2d(axes).reshape(2, -1)
    for j, feat in enumerate(feats):
        meta = METRICS[feat]
        data = df[["backend", feat]].dropna()
        if meta["log"]:
            data = data[data[feat] > 0]
        ax = axes[0, j]
        sns.histplot(data=data, x=feat, hue="backend", hue_order=backends, palette=BACKEND_COLORS,
                     element="step", fill=False, stat="proportion", common_norm=False,
                     log_scale=meta["log"], bins=60, linewidth=1.6, ax=ax, legend=(j == 0))
        ax.set_xlabel(mlabel(feat))
        ax.set_ylabel("Proportion of rows" if j == 0 else "")
        ax.set_title(f"Distribution of {mlabel(feat)}")
        ax = axes[1, j]
        sns.boxplot(data=data, y="backend", x=feat, order=backends, palette=BACKEND_COLORS, hue="backend",
                    legend=False, width=0.5, linewidth=1.0, fliersize=1.5, flierprops={"alpha": 0.35},
                    ax=ax)
        if meta["log"]:
            ax.set_xscale("log")
        ax.set_xlabel(mlabel(feat))
        ax.set_ylabel("")
        ax.set_title("Median, IQR, outliers")
    fig.suptitle("Qubit features by backend (all calibrations, all qubits)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, outdir, "fig2_distributions.png")


# ----------------------------- fig 3: qubit x time heatmaps -----------------
def draw_events(ax, ev):
    """Strip above a heatmap panel: gray = stale data, amber = chip-wide shift of this metric."""
    tr = ax.get_xaxis_transform()            # x in data (dates), y in axes fraction
    for e in ev.itertuples():
        x0 = mdates.date2num(pd.Timestamp(e.start))
        x1 = mdates.date2num(pd.Timestamp(e.end))
        color = STALE_COLOR if e.kind == "stale" else SHIFT_COLOR
        y0 = 1.075 if e.kind == "stale" else 1.015
        ax.add_patch(Rectangle((x0, y0), x1 - x0, 0.05, transform=tr, color=color, alpha=0.85,
                               clip_on=False, linewidth=0))
        # dotted guides down through the heatmap so the event lines up with the stripe
        for x in (x0, x1):
            ax.axvline(x, color=color, lw=0.8, ls=(0, (2, 2)), alpha=0.9)


def fig_heatmaps(df, daily, events, backends, outdir):
    days = all_days(daily.date.min(), daily.date.max())      # every calendar day, gaps included
    t0 = mdates.date2num(pd.Timestamp(days[0]))
    t1 = mdates.date2num(pd.Timestamp(days[-1]) + pd.Timedelta(days=1))
    for feat in ("T1", "readout_error"):
        if feat not in df.columns:
            continue
        norm = make_norm(feat, daily)
        cmap = mpl_cmap(feat)
        fig, axes = plt.subplots(len(backends), 1, figsize=(13, 3.8 * len(backends)), sharex=True)
        axes = np.atleast_1d(axes)
        for ax, b in zip(axes, backends):
            p = (daily[daily.backend == b].pivot(index="qubit", columns="date", values=feat)
                 .reindex(columns=days).sort_index())             # missing days -> NaN (gray)
            im = ax.imshow(np.ma.masked_invalid(p.to_numpy(dtype=float)), aspect="auto", cmap=cmap,
                           norm=norm, interpolation="nearest",
                           extent=[t0, t1, p.index.max() + 0.5, p.index.min() - 0.5])
            ax.xaxis_date()
            ax.set_ylabel("Qubit")
            ax.set_title(b, pad=18)
            ax.grid(False)
            draw_events(ax, events_for(events, b, feat))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        cb = fig.colorbar(im, ax=axes.tolist(), shrink=0.6, pad=0.01, aspect=30, extend="both")
        style_colorbar(cb, feat, f"Daily median {mlabel(feat)}")
        fig.legend(handles=[Patch(color=STALE_COLOR, label="stale data (same calibration repeated)"),
                            Patch(color=SHIFT_COLOR, label=f"chip-wide shift of {METRICS[feat]['label']}"),
                            Patch(facecolor=cmap.get_bad(), edgecolor=GRID, label="no data")],
                   loc="upper right", ncol=3, fontsize=8, bbox_to_anchor=(0.9, 0.965))
        fig.suptitle(f"{mlabel(feat)} per qubit over time  (vertical stripes = chip-wide events, "
                     "horizontal stripes = persistently bad qubits)",
                     x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
        save(fig, outdir, f"fig3_heatmap_{feat}.png")


# ----------------------------- fig 4: correlations --------------------------
def fig_correlations(df, graphs, backends, outdir):
    cols = [c for c in ["T1", "T2", "readout_error", "prob_meas0_prep1", "prob_meas1_prep0", "readout_length"]
            if c in df.columns]
    fig, axes = plt.subplots(1, len(backends), figsize=(5.6 * len(backends), 5.6), squeeze=False,
                             constrained_layout=True)
    for ax, b in zip(axes[0], backends):
        q = df[df.backend == b].groupby("qubit")[cols].median()
        q["degree"] = pd.Series(dict(graphs[b].degree())).reindex(q.index)
        q = q.loc[:, q.nunique() > 1]                 # drop constant columns (correlation undefined)
        corr = q.corr(method="spearman")
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(corr, mask=mask, cmap=CMAP_DIV, vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
                    annot_kws={"size": 8}, linewidths=1.5, linecolor="white", square=True,
                    cbar=False, ax=ax)
        ax.set_title(b)
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        ax.grid(False)
    sm = plt.cm.ScalarMappable(norm=Normalize(-1, 1), cmap=CMAP_DIV)
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.6, aspect=25)
    cb.set_label("Spearman ρ")
    cb.outline.set_visible(False)
    fig.suptitle("Correlation between per-qubit median features (blue = negative, red = positive)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    save(fig, outdir, "fig4_correlations.png")


# ----------------------------- main -----------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="ibm_summary/ibm_calibration_clean.csv")
    ap.add_argument("--coupling", default="coupling_map.csv")
    ap.add_argument("--events", default="ibm_summary/chip_events.csv")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    set_style()
    df, graphs, backends = load(args.clean, args.coupling)
    pos = shared_layout(graphs)
    daily = daily_medians(df, [f for f in FEATURES if f in df.columns])
    events = (pd.read_csv(args.events) if Path(args.events).exists()
              else detect_chip_events(df))

    fig_chip_maps(df, daily, graphs, backends, pos, outdir)
    fig_distributions(df, backends, outdir)
    fig_heatmaps(df, daily, events, backends, outdir)
    fig_correlations(df, graphs, backends, outdir)
    print(f"\nDone. Figures in {outdir}/")


if __name__ == "__main__":
    main()