"""
Make every figure, table and number used in the reports.

    python report/make_figures.py          (after summarize_ibm.py has run)

Writes
    report/figures/fig*.pdf          figures of the visual report (vector PDF)
    report/tables/*.tex              tables of the technical report (booktabs)
    report/key_numbers.txt           every number quoted in the text, in one place
"""

import sys
from pathlib import Path

import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis as A  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plot_ibm import chip_layout  # noqa: E402  (same heavy-hex layout as the dashboard)

FIG = HERE / "figures"
TAB = HERE / "tables"

# ----------------------------- style ------------------------------------------
INK, INK_2, MUTED, GRID = "#1f1f1f", "#555555", "#8a8a8a", "#e4e4e4"
BACKEND_COLORS = {"ibm_fez": "#2a78d6", "ibm_kingston": "#eb6834", "ibm_marrakesh": "#1baf7a"}
WORSE, BETTER = "#c8372d", "#9aa5b1"              # glitch direction
HIGH, NORMAL = "#c8372d", "#cfcfcf"               # high-error / other qubits
LABEL = {"T1": "T$_1$ (µs)", "T2": "T$_2$ (µs)", "readout_error": "Readout error"}
SHORT = {"T1": "T$_1$", "T2": "T$_2$", "readout_error": "Readout error"}
WIDTH = 6.3                                         # text width of the report, inches

plt.rcParams.update({
    "font.family": "FreeSans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": MUTED,
    "axes.labelcolor": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.frameon": False, "legend.fontsize": 7.5, "text.color": INK,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "FreeSans", "mathtext.it": "FreeSans:italic",
    "mathtext.bf": "FreeSans:bold", "mathtext.cal": "FreeSans", "mathtext.sf": "FreeSans",
})


def pct(x, nd=0):
    return f"{100 * x:.{nd}f} %"


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("  wrote", FIG / f"{name}.pdf")


def log_axis(ax, axis="x", fmt=None):
    """Log axis with plain-number tick labels (1, 2, 5 steps)."""
    loc = mticker.LogLocator(base=10, subs=(1, 2, 5))
    f = mticker.FuncFormatter(fmt or (lambda v, _: f"{v:g}"))
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    a.set_major_locator(loc)
    a.set_major_formatter(f)
    a.set_minor_formatter(mticker.NullFormatter())


def end_labels(ax, items, min_gap):
    """Direct labels at the right end of lines, pushed apart so they do not overlap.
    items: list of (text, x, y)."""
    items = sorted(items, key=lambda t: t[2])
    ys = [t[2] for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for (txt, x, _), y in zip(items, ys):
        ax.annotate(txt, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK_2, annotation_clip=False)


def date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


# ----------------------------- figures ----------------------------------------
def fig1_overview(df, numbers):
    """Per-qubit 180-day medians: the spread between qubits and between chips."""
    med = df.groupby(["backend", "qubit"])[A.METRICS].median().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.9), sharey=True)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, A.METRICS):
        for i, b in enumerate(A.BACKENDS):
            v = med.loc[med.backend == b, m].dropna()
            y = i + rng.uniform(-0.22, 0.22, len(v))
            ax.scatter(v, y, s=7, color=BACKEND_COLORS[b], alpha=0.55, lw=0)
            ax.plot([v.median()] * 2, [i - 0.33, i + 0.33], color=INK, lw=1.6)
            numbers[f"median_{m}_{b}"] = v.median()
            numbers[f"p10_p90_ratio_{m}_{b}"] = v.quantile(.9) / v.quantile(.1)
        if m == "readout_error":
            ax.set_xscale("log")
            ax.set_xticks([0.003, 0.01, 0.03, 0.1, 0.3], ["0.3 %", "1 %", "3 %", "10 %", "30 %"])
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        else:
            ax.set_xscale("log")
            t = [10, 30, 100, 300] if m == "T1" else [3, 10, 30, 100, 300]
            ax.set_xticks(t, [str(v) for v in t])
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel(LABEL[m] + ", log scale")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(3), A.BACKENDS)
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig1_overview")


def fig2_timeline(tl, numbers):
    """Chip median and 10-90 % band of T1 and T2 over time."""
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.0), sharex=True)
    for ax, m in zip(axes, ["T1", "T2"]):
        labels = []
        for b in A.BACKENDS:
            x = tl.loc[b]
            full = pd.date_range(x.index.min(), x.index.max(), freq="D")   # gaps -> breaks
            x = x.reindex(full)
            ax.plot(x.index, x[("median", m)], color=BACKEND_COLORS[b], lw=1.5)
            last = x[("median", m)].dropna()
            labels.append((b, last.index[-1], last.iloc[-7:].mean()))
        end_labels(ax, labels, min_gap=34)
        ax.set_ylabel("Chip median\n" + LABEL[m])
        ax.set_ylim(0, 320)
        ax.axvline(pd.Timestamp("2026-05-14", tz="UTC"), color=MUTED, lw=0.8, ls=(0, (3, 2)))
    axes[0].annotate("14–15 May: T$_1$ of fez and kingston\ndrops by about a third overnight",
                     xy=(pd.Timestamp("2026-05-14", tz="UTC"), 62), xytext=(5, 0),
                     textcoords="offset points", fontsize=7, color=INK_2, va="top")
    date_axis(axes[1])
    axes[1].set_xlim(pd.Timestamp("2026-03-31", tz="UTC"), pd.Timestamp("2026-10-12", tz="UTC"))
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig2_timeline")
    # numbers: change of chip median around 14 May (median 10-4 days before vs 4-10 days after)
    for b in A.BACKENDS:
        x = tl.loc[b][("median", "T1")]
        x.index = x.index.tz_convert(None)
        before = x["2026-05-04":"2026-05-10"].median()
        after = x["2026-05-18":"2026-05-24"].median()
        numbers[f"T1_chip_median_change_mid_may_{b}"] = after / before - 1


def fig3_stability(vs, rp, numbers):
    """(a) where the variation comes from, (b) does a good qubit stay good."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.75), gridspec_kw=dict(width_ratios=[1.25, 1]))
    parts = [("qubit", "Which qubit", "#3c3c3c"), ("day", "Which day (whole chip)", "#6a4ce2"),
             ("rest", "Qubit changing on its own", "#d6d6d6")]
    rows = [(m, bk) for m in A.METRICS for bk in A.BACKENDS]
    ypos, labels, y = [], [], 0
    for i, (m, bk) in enumerate(rows):
        if i == 0 or rows[i - 1][0] != m:
            y += 0.35 if i else 0
            a.text(0, y - 0.1, SHORT[m], fontsize=8.5, fontweight="bold", va="center")
            y += 0.85
        ypos.append(y)
        labels.append(bk.replace("ibm_", ""))
        r = vs[(vs.metric == m) & (vs.backend == bk)].iloc[0]
        left = 0
        for key, _, col in parts:
            a.barh(y, r[key], left=left, color=col, height=0.78, edgecolor="white", lw=0.8)
            if key == "qubit":
                a.text(left + 0.02, y, f"{r[key]:.0%}", va="center", fontsize=7.5, color="white")
            left += r[key]
        y += 1
    a.set_yticks(ypos, labels, fontsize=7.5)
    a.set_ylim(y - 0.4, -0.6)
    a.set_xlim(0, 1)
    a.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    a.set_xlabel("Share of the variation of the daily values (log scale)")
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", length=0)
    a.set_title("a   What makes a value high or low?")
    a.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts], [n for _, n, _ in parts],
             loc="upper center", bbox_to_anchor=(0.42, -0.19), ncol=2, fontsize=7.5,
             handlelength=1, columnspacing=1)

    avg = rp.groupby(["metric", "lag_weeks"]).rho.mean().unstack(0)
    for m, mk in zip(A.METRICS, ["o", "s", "^"]):
        b.plot(avg.index, avg[m], color=INK_2, lw=1.4, marker=mk, ms=3.5)
    end_labels(b, [(SHORT[m], avg.index[-1], avg[m].iloc[-1]) for m in A.METRICS], min_gap=0.08)
    b.set_ylim(0, 1)
    b.set_xlim(0, 21)
    b.set_xticks([1, 4, 8, 12, 16, 20])
    b.set_xlabel("Weeks between the two weeks compared")
    b.set_ylabel("Rank correlation (Spearman)")
    b.set_title("b   Does a good qubit stay good?")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig3_stability")
    for m in A.METRICS:
        x = vs[vs.metric == m]
        numbers[f"var_share_qubit_{m}_min"], numbers[f"var_share_qubit_{m}_max"] = x.qubit.min(), x.qubit.max()
        numbers[f"var_share_day_{m}_max"] = x.day.max()
        numbers[f"rank_rho_{m}_lag1"], numbers[f"rank_rho_{m}_lag20"] = avg[m].loc[1], avg[m].loc[20]


def fig4_clustering(df, he, tests, numbers):
    """Chip maps of the high-error qubits + permutation test."""
    cm = pd.read_csv(A.COUPLING)
    fig = plt.figure(figsize=(WIDTH, 3.15))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.6, 1], hspace=0.3, wspace=0.12)
    for j, b in enumerate(A.BACKENDS):
        e = A.edges(b, cm)
        pos = chip_layout(e)
        h = he[he.backend == b].set_index("qubit").high.reindex(range(A.N_QUBITS), fill_value=False)
        ax = fig.add_subplot(gs[0, j])
        for q1, q2 in e:
            both = h[q1] and h[q2]
            (x1, y1), (x2, y2) = pos[q1], pos[q2]
            ax.plot([x1, x2], [y1, y2], color=HIGH if both else "#d9d9d9", lw=2.2 if both else 0.7,
                    zorder=2 if both else 1, solid_capstyle="round")
        xy = np.array([pos[q] for q in range(A.N_QUBITS)])
        ax.scatter(xy[~h.values, 0], xy[~h.values, 1], s=9, color=NORMAL, zorder=3, lw=0)
        ax.scatter(xy[h.values, 0], xy[h.values, 1], s=14, color=HIGH, zorder=4, lw=0.4, edgecolor="white")
        ax.set_aspect("equal")
        ax.axis("off")
        t = tests[b]
        ax.set_title(f"$\\bf{{{b.replace('_', chr(92) + '_')}}}$\n{t['n_high']} high-error qubits,"
                     f"\n{t['observed']} adjacent pairs", fontsize=7.5, fontweight="normal",
                     color=INK, loc="center")

        hx = fig.add_subplot(gs[1, j])
        null = t["null"]
        bins = np.arange(null.min() - 0.5, max(null.max(), t["observed"]) + 1.5)
        hx.hist(null, bins=bins, color="#bdbdbd", edgecolor="white", lw=0.5)
        hx.axvline(t["observed"], color=HIGH, lw=1.6)
        hx.text(0.99, 0.97, f"observed {t['observed']}\nchance {t['expected']:.1f}\np = {t['p']:.2f}",
                color=INK_2, fontsize=7, va="top", ha="right", transform=hx.transAxes)
        hx.set_yticks([])
        hx.spines["left"].set_visible(False)
        hx.grid(False)
        hx.set_xlabel("Adjacent high-error pairs", fontsize=7.5)
        if j == 0:
            hx.set_ylabel("Random\nplacements", fontsize=7.5)
        numbers[f"q2_{b}"] = dict(n_high=t["n_high"], observed=t["observed"],
                                  expected=round(t["expected"], 1), p=round(t["p"], 3))
    save(fig, "fig4_clustering")


def fig5_glitch_example(df, numbers, backend="ibm_fez", qubit=51,
                        start="2026-03-31", end="2026-05-31"):
    """How a glitch is detected, on one qubit."""
    ev = numbers["_events"]
    t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.2), sharex=True)
    for ax, m in zip(axes, ["readout_error", "T1"]):
        sc = A.glitch_scores(df, m)
        q = sc[(sc.backend == backend) & (sc.qubit == qubit) & (sc.snapshot_time.between(t0, t1))]
        chip = df[df.backend == backend].groupby("snapshot_time")[m].median()
        chip = chip[(chip.index >= t0) & (chip.index <= t1)]
        ax.step(chip.index, chip.values, where="post", color=MUTED, lw=0.9, ls=(0, (1, 1.2)),
                label="Chip median")
        ax.step(q.snapshot_time, q.expected, where="post", color=INK, lw=0.9, ls=(0, (4, 2)),
                label="Expected value (rolling median × chip median)")
        ax.step(q.snapshot_time, q[m], where="post", color=BACKEND_COLORS[backend], lw=1.3,
                label=f"Qubit {qubit} (every snapshot)")
        g = ev[(ev.backend == backend) & (ev.qubit == qubit) & (ev.metric == m)
               & ev.snapshot_time.between(t0, t1)]
        for worse, col in ((True, WORSE), (False, "white")):
            gg = g[g.worse == worse]
            up = gg.change > 0
            for sel, mk in ((up, "^"), (~up, "v")):
                ax.scatter(gg.snapshot_time[sel], gg.value[sel], marker=mk, s=34, color=col,
                           edgecolor=WORSE if worse else INK, lw=0.8, zorder=5)
        if m == "readout_error":
            log_axis(ax, "y", lambda v, _: f"{100 * v:g} %")
            ax.set_ylim(0.007, 0.8)
        else:
            ax.set_ylim(0, 190)
        ax.set_ylabel(LABEL[m])
        numbers[f"example_{m}"] = g[["snapshot_time", "value", "expected"]].assign(
            snapshot_time=g.snapshot_time.dt.strftime("%Y-%m-%d %H:%M")).values.tolist()
    axes[0].text(pd.Timestamp("2026-04-03", tz="UTC"), 0.032,
                 "April: single snapshots at 40–50 % while ≈ 9 % is expected → glitches (worse)",
                 fontsize=7, color=INK_2, va="center")
    axes[1].annotate("14 May: only this qubit drops\n→ glitch", xy=(pd.Timestamp("2026-05-14 02:30", tz="UTC"), 60),
                     xytext=(-112, -18), textcoords="offset points", fontsize=7, color=INK_2,
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    axes[1].annotate("15 May: the whole chip drops\n→ not a glitch", xy=(pd.Timestamp("2026-05-15 08:00", tz="UTC"), 102),
                     xytext=(22, 30), textcoords="offset points", fontsize=7, color=INK_2,
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    h, lab = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], marker="^", ls="", color=WORSE, ms=5),
          plt.Line2D([], [], marker="v", ls="", mfc="white", mec=INK, ms=5)]
    lab += ["Glitch, worse", "Glitch, better"]
    axes[1].legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7)
    axes[1].xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    axes[1].set_xlim(t0, t1)
    fig.tight_layout(h_pad=0.5)
    save(fig, "fig5_glitch_example")


def fig6_glitch_rates(rates, numbers):
    fig, ax = plt.subplots(figsize=(WIDTH, 2.25))
    y, ticks, labels = 0, [], []
    for m in A.METRICS:
        for b in A.BACKENDS:
            r = rates[(rates.metric == m) & (rates.backend == b)].set_index("worse").per_qubit_month
            w, bt = r.get(True, 0), r.get(False, 0)
            ax.barh(y, w, color=WORSE, height=0.75, edgecolor="white", lw=0.8)
            ax.barh(y, bt, left=w, color=BETTER, height=0.75, edgecolor="white", lw=0.8)
            ax.text(w + bt + 0.03, y, f"{w + bt:.1f}", va="center", fontsize=7, color=INK_2)
            ticks.append(y)
            labels.append(b.replace("ibm_", ""))
            numbers[f"rate_{m}_{b}"] = w + bt
            y += 1
        ax.text(-0.17, y - 2, SHORT[m], ha="right", va="center", fontsize=8, fontweight="bold",
                transform=ax.get_yaxis_transform())
        y += 0.6
    ax.set_yticks(ticks, labels, fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Glitches per qubit per month (30 days)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=WORSE), plt.Rectangle((0, 0), 1, 1, color=BETTER)],
              ["Qubit got worse (shorter T$_1$/T$_2$, higher error)", "Qubit got better"],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7)
    fig.tight_layout()
    save(fig, "fig6_glitch_rates")


def fig7_glitch_when_who(ev, per_day, numbers):
    fig = plt.figure(figsize=(WIDTH, 2.7))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.3, 1], hspace=0.25, wspace=0.28)
    for i, b in enumerate(A.BACKENDS):
        ax = fig.add_subplot(gs[i, 0])
        x = per_day[per_day.backend == b].set_index("day").n_qubits
        ax.bar(x.index, x.values, width=0.9, color=BACKEND_COLORS[b], lw=0)
        ax.set_ylim(0, 120)
        ax.set_yticks([0, 50, 100])
        ax.text(0.99, 0.92, b, transform=ax.transAxes, fontsize=7.5, va="top", ha="right", color=INK_2)
        ax.set_xlim(pd.Timestamp("2026-03-31", tz="UTC"), pd.Timestamp("2026-09-28", tz="UTC"))
        date_axis(ax)
        if i < 2:
            ax.tick_params(labelbottom=False)
        if i == 1:
            ax.set_ylabel("Qubits with a glitch that day (of 156)")
        top = x.idxmax()
        ax.annotate(f"{x.max()}", (top, x.max()), xytext=(3, -2), textcoords="offset points",
                    fontsize=6.8, color=INK_2, va="top")
        numbers[f"glitch_day_max_{b}"] = (top.strftime("%Y-%m-%d"), int(x.max()))
        numbers[f"glitch_day_median_{b}"] = float(x.median())
    hx = fig.add_subplot(gs[:, 1])
    n = ev.groupby(["backend", "qubit"]).size().reindex(
        pd.MultiIndex.from_product([A.BACKENDS, range(A.N_QUBITS)]), fill_value=0)
    hx.hist(n, bins=np.arange(0, n.max() + 4, 3), color="#9a9a9a", edgecolor="white", lw=0.5)
    hx.axvline(n.median(), color=INK, lw=1)
    hx.text(n.median(), hx.get_ylim()[1] * 0.97, f" median {n.median():.0f}", fontsize=7, va="top")
    hx.set_xlabel("Glitches per qubit in 6 months\n(T$_1$ + T$_2$ + readout)")
    hx.set_ylabel("Qubits (all 3 chips)")
    hx.grid(axis="x", visible=False)
    s = n.sort_values(ascending=False)
    numbers.update(glitches_per_qubit_median=n.median(), glitches_per_qubit_min=int(n.min()),
                   glitches_per_qubit_max=int(n.max()), qubits_without_glitch=int((n == 0).sum()),
                   top10pct_share=s.head(len(s) // 10).sum() / s.sum())
    fig.tight_layout()
    save(fig, "fig7_glitch_when_who")


def fig8_profiles(d, ev, numbers):
    """Qubit profiles: PCA of 7 per-qubit features and k-means with silhouette scores."""
    f = A.qubit_profiles(d, ev)
    z = A.standardise_within_chip(f)
    scores, load, var = A.profile_pca(z)
    scan, labels = A.kmeans_scan(z)
    best = int(scan.loc[scan.silhouette.idxmax(), "k"])
    lab = labels[best]
    odd = lab == lab.value_counts().idxmin()          # smallest k-means group

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.75), gridspec_kw=dict(width_ratios=[1.45, 1]))
    a.scatter(scores.PC1[~odd], scores.PC2[~odd], s=7, color=NORMAL, lw=0, label="other qubits")
    a.scatter(scores.PC1[odd], scores.PC2[odd], s=12, color=WORSE, lw=0,
              label=f"smallest k-means group ({odd.sum()} qubits)")
    a.set_xlabel(f"PC1 ({var[0]:.0%} of variance): more variability and glitches  →")
    a.set_ylabel(f"PC2 ({var[1]:.0%}): higher T$_1$, T$_2$,\nlower readout error  →")
    a.set_title("a   One cloud, plus a few erratic qubits")
    a.legend(loc="lower left", fontsize=6.5, handletextpad=0.2, markerscale=1.3)

    b.fill_between(scan.k, 0, scan.null_max, color=GRID, lw=0)
    b.plot(scan.k, scan.null_mean, color=MUTED, lw=1, ls="--")
    b.plot(scan.k, scan.silhouette, color=INK, lw=1.6, marker="o", ms=3.5)
    b.axhline(0.25, color=WORSE, lw=0.8, ls=":")
    b.text(8, 0.256, "below 0.25: no substantial structure", fontsize=6.5, color=WORSE, va="bottom", ha="right")
    b.annotate(f"real qubits (best: k = {best})", (best, scan.silhouette.max()), xytext=(0, 7),
               textcoords="offset points", fontsize=6.5, color=INK, ha="center")
    b.text(8, 0.02, "cloud without clusters\n(20 simulations)", fontsize=6.5, color=INK_2, ha="right")
    b.set_ylim(0, 0.32)
    b.set_xlabel("Number of k-means clusters k")
    b.set_ylabel("Silhouette score")
    b.set_title("b   No clear qubit types")
    fig.tight_layout(w_pad=2)
    save(fig, "fig8_profiles")

    g = f.assign(group=np.where(odd, "small", "rest")).groupby("group")
    numbers.update(
        profile_n_qubits=len(f), profile_pca_var=[round(v, 3) for v in var[:4]],
        profile_best_k=best,
        profile_silhouette=scan.set_index("k").silhouette.round(3).to_dict(),
        profile_null_max=scan.set_index("k").null_max.round(3).to_dict(),
        profile_cluster_sizes=scan.set_index("k").sizes.to_dict(),
        profile_small_group=sorted(f"{b[4:]} {q}" for b, q in lab[odd].index),
        profile_small_vs_rest_median=g.median().round(3).to_dict())
    numbers["_profile_scan"], numbers["_profile_load"] = scan, load


# ----------------------------- tables (technical report) ----------------------
def tex_table(name, header, rows, align):
    TAB.mkdir(exist_ok=True)
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MID" else " & ".join(str(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("  wrote", TAB / f"{name}.tex")


def tables(df, d, he_tests, numbers):
    # Q1: CV by window
    cv = A.cv_by_window(df)
    rows = []
    for m in ("T1", "T2"):
        for b in A.BACKENDS:
            x = cv[(cv.metric == m) & (cv.backend == b)].set_index("window").cv
            rows.append([SHORT[m], b.replace("_", r"\_")] + [f"{x[w]:.2f}" for w in (30, 60, 90, 180)])
        if m == "T1":
            rows.append("MID")
    tex_table("tab_cv_windows", ["Metric", "Backend", "30 d", "60 d", "90 d", "180 d"], rows, "llrrrr")
    numbers["cv_range_T1"] = (cv[cv.metric == "T1"].cv.min(), cv[cv.metric == "T1"].cv.max())
    numbers["cv_range_T2"] = (cv[cv.metric == "T2"].cv.min(), cv[cv.metric == "T2"].cv.max())
    ch = A.day_to_day_change(d)
    numbers["day_to_day_change"] = ch.round(3).to_dict()

    # Q2: sensitivity of the clustering test to the high-error rule
    rows = []
    cm = pd.read_csv(A.COUPLING)
    for log in (False, True):
        for k in (2, 3, 4, 5):
            he = A.high_error(df, k=k, log=log)
            cells = [("log$_{10}$" if log else "linear"), f"{k:g}"]
            for b in A.BACKENDS:
                h = he[he.backend == b].set_index("qubit").high.reindex(range(A.N_QUBITS), fill_value=False)
                t = A.adjacency_test(h.values, A.edges(b, cm), n=5000, seed=k)
                cells.append(f"{t['n_high']} / {t['observed']} / {t['expected']:.1f} / {t['p']:.2f}")
            rows.append(cells)
        if not log:
            rows.append("MID")
    tex_table("tab_q2_sensitivity", ["Scale", "$k$"] + [b.replace("_", r"\_") for b in A.BACKENDS],
              rows, "lrccc")

    # Q2: threshold-free checks
    he = A.high_error(df)
    rows = []
    for b in A.BACKENDS:
        v = he[he.backend == b].set_index("qubit").mean_err.reindex(range(A.N_QUBITS)).values
        e = A.edges(b, cm)
        nc = A.neighbour_correlation(v, e)
        deg = np.bincount(e.ravel(), minlength=A.N_QUBITS)
        lv = np.log10(v)
        ratio = 10 ** (lv[deg == 3].mean() - lv[deg == 2].mean())
        rows.append([b.replace("_", r"\_"), f"{nc['r']:+.2f}", f"{nc['p']:.3f}", f"{ratio:.2f}"])
        numbers[f"neighbour_corr_{b}"] = (round(nc["r"], 3), round(nc["p"], 3))
        numbers[f"deg3_vs_deg2_readout_ratio_{b}"] = round(ratio, 2)
    tex_table("tab_q2_neighbour", ["Backend", "Neighbour corr.", "$p$ (one-sided)",
                                   "Readout error, 3 vs.\\ 2 couplers"], rows, "lrrr")
    ov = A.cross_chip_overlap(he)
    numbers["cross_chip_overlap"] = dict(observed=ov["observed"], expected=round(ov["expected"], 1),
                                         p=round(ov["p"], 3), all_three=ov["all_three"])

    # Q3: sensitivity of the glitch counts to every parameter (one at a time)
    variants = [("Baseline (as in the report)", {}),
                ("$z > 3.5$", dict(z=3.5)), ("$z > 7$", dict(z=7.0)),
                ("T$_1$/T$_2$ change $> 20\\,\\%$", dict(rel=0.2)), ("T$_1$/T$_2$ change $> 50\\,\\%$", dict(rel=0.5)),
                ("Readout factor $> 1.5$", dict(factor=1.5)), ("Readout factor $> 3$", dict(factor=3.0)),
                ("Window 7 snapshots", dict(window=7, min_periods=4)),
                ("Window 28 snapshots", dict(window=28, min_periods=14))]
    rows = []
    for name, kw in variants:
        ev = A.glitches(df, **kw)
        n = ev.groupby("metric").size()
        worse_ro = ev[ev.metric == "readout_error"].worse.mean()
        per = len(ev) / (3 * A.N_QUBITS) / 6
        rows.append([name] + [f"{n.get(m, 0):,}" for m in A.METRICS]
                    + [f"{per:.1f}", f"{100 * worse_ro:.0f}\\,\\%"])
        if not kw:
            rows.append("MID")
            numbers["glitch_total"] = int(len(ev))
    tex_table("tab_q3_sensitivity", ["Setting", "T$_1$", "T$_2$", "Readout", "per qubit-month",
                                     "readout worse"], rows, "lrrrrr")

    # qubit profiles: PCA loadings and the smallest k-means group against the rest
    load, scan = numbers["_profile_load"], numbers["_profile_scan"]
    med = numbers["profile_small_vs_rest_median"]
    names = {"level_T1": r"T$_1$ level", "level_T2": r"T$_2$ level",
             "level_readout_error": "readout-error level", "var_T1": r"T$_1$ variability",
             "var_T2": r"T$_2$ variability", "var_readout_error": "readout-error variability",
             "glitches": "glitch count"}
    rows = [[names[f], f"{load.PC1[f]:+.2f}", f"{load.PC2[f]:+.2f}",
             f"{med[f]['rest']:.2f}" if f != "glitches" else f"{med[f]['rest']:.0f}",
             f"{med[f]['small']:.2f}" if f != "glitches" else f"{med[f]['small']:.0f}"] for f in names]
    tex_table("tab_profiles", ["Feature", "PC1", "PC2", "Median, others", "Median, small group"],
              rows, "lrrrr")
    rows = [[int(r.k), f"{r.silhouette:.3f}", f"{r.null_mean:.3f}", f"{r.null_max:.3f}",
             " / ".join(str(n) for n in r.sizes)] for r in scan.itertuples()]
    tex_table("tab_kmeans", ["$k$", "Silhouette", "Null mean", "Null max", "Cluster sizes"],
              rows, "rrrrl")


# ----------------------------- main -------------------------------------------
def main():
    print("loading", A.CLEAN)
    df = A.load()
    d = A.daily(df)
    numbers = {"n_rows": len(df), "n_snapshots": df.groupby("backend").snapshot_time.nunique().to_dict(),
               "first": str(df.snapshot_time.min()), "last": str(df.snapshot_time.max())}

    # how often a snapshot repeats the previous value of the same qubit (= not re-measured)
    prev = df.groupby(["backend", "qubit"])[A.METRICS].shift()
    numbers["share_repeated_value"] = (df[A.METRICS] == prev).mean().round(3).to_dict()
    days = df.groupby("backend").snapshot_time.agg(lambda t: (t.max() - t.min()).days)
    new = (df[A.METRICS] != prev).groupby([df.backend, df.qubit]).sum()     # new values per qubit
    numbers["new_values_per_qubit_day"] = new.div(days, axis=0, level=0).mean().round(2).to_dict()

    ev = A.glitches(df)
    numbers["_events"] = ev
    fig1_overview(df, numbers)
    fig2_timeline(A.chip_timeline(d), numbers)
    fig3_stability(A.variance_split(d), A.rank_persistence(df), numbers)

    he = A.high_error(df)
    cm = pd.read_csv(A.COUPLING)
    tests = {b: A.adjacency_test(he[he.backend == b].set_index("qubit").high
                                 .reindex(range(A.N_QUBITS), fill_value=False).values, A.edges(b, cm))
             for b in A.BACKENDS}
    fig4_clustering(df, he, tests, numbers)

    fig5_glitch_example(df, numbers)
    rates = A.glitch_rates(ev, df)
    fig6_glitch_rates(rates, numbers)
    fig7_glitch_when_who(ev, A.qubits_glitching_per_day(ev), numbers)
    fig8_profiles(d, ev, numbers)
    numbers["glitch_counts"] = ev.groupby("metric").size().to_dict()
    numbers["glitch_share_worse"] = ev.groupby("metric").worse.mean().round(3).to_dict()

    tables(df, d, tests, numbers)

    for k in ("_events", "_profile_scan", "_profile_load"):
        numbers.pop(k)
    def plain(v):
        """numpy scalars -> plain Python numbers, floats rounded (readable text file)."""
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(plain(x) for x in v)
        if isinstance(v, np.generic):
            v = v.item()
        return round(v, 4) if isinstance(v, float) else v

    with open(HERE / "key_numbers.txt", "w") as f:
        for k, v in numbers.items():
            f.write(f"{k}: {plain(v)}\n")
    print("  wrote", HERE / "key_numbers.txt")


if __name__ == "__main__":
    main()
