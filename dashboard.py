"""
Interactive dashboard for exploring the IBM quantum calibration data.

Setup (once):
    pip install pandas numpy networkx scipy dash
    python prepare_dashboard_data.py      # only if dashboard_data/ is missing

Run:
    python dashboard.py
then open http://127.0.0.1:8050 in a browser.

The dashboard reads the small files in dashboard_data/ (per-qubit DAILY medians,
~80k rows), not the 305k-row raw snapshot file, so it starts in a few seconds.

Layout logic - an overview you can drill into, one screen per view:
    Top bar (all views)   Metric, Log scale, Date range, and the breadcrumb
                          Overview > Backend > Qubit  (click a crumb to go back)
    Overview              3 backend cards, backend comparison, worst qubits of the fleet
    Backend               tiles, chip map + qubit x day heatmap      (click a card to open)
    Qubit                 time series + glitch events of one qubit   (click a qubit to open)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from common import (BACKEND_COLORS, BACKENDS, FONT, GRID, INK, INK_2, LOG_FLOOR, METRICS, MUTED,
                    NODATA, PAGE, PROB_METRICS, SHIFT_COLOR, STALE_COLOR, SURFACE, WORST_WORD,
                    all_days, color_range, events_for, mlabel, worst_qubits)

DATA = Path(__file__).resolve().parent / "dashboard_data"
ACCENT = "#2a78d6"
WORSE = "#c8372d"        # glitch made the qubit worse (lower T1/T2, higher error)
BETTER = "#2e8540"       # glitch made it better
GLITCH_SYM = {("spike", "up"): "triangle-up", ("spike", "down"): "triangle-down",
              ("shift", "up"): "arrow-bar-up", ("shift", "down"): "arrow-bar-down"}
KIND_NAME = {"spike": "Spike", "shift": "Level shift"}


def fmt(metric, v):
    if v is None or pd.isna(v):
        return "–"
    if metric in PROB_METRICS:
        return f"{v * 100:.2f} %"
    return f"{v:.0f} {METRICS[metric]['unit']}"


# ----------------------------- data ------------------------------------------
if not (DATA / "daily.csv.gz").exists():
    sys.exit("dashboard_data/ not found - run `python prepare_dashboard_data.py` first.")

DAILY = pd.read_csv(DATA / "daily.csv.gz")
CALIB = pd.read_csv(DATA / "calib.csv.gz")            # every distinct calibration per qubit
CALIB["t"] = pd.to_datetime(CALIB["snapshot_time"])
CHIP = pd.read_csv(DATA / "chip.csv.gz")              # chip median per snapshot
CHIP["t"] = pd.to_datetime(CHIP["snapshot_time"])
EVENTS = pd.read_csv(DATA / "events.csv") if (DATA / "events.csv").exists() else pd.DataFrame(
    columns=["backend", "kind", "metric", "start", "end", "days", "rel_change", "note"])
GLITCH = pd.read_csv(DATA / "glitches.csv.gz")
GLITCH["t"] = pd.to_datetime(GLITCH["snapshot_time"])
GLITCH["t_end"] = pd.to_datetime(GLITCH["end_time"])
LAYOUT = pd.read_csv(DATA / "layout.csv").set_index("qubit")
EDGES = pd.read_csv(DATA / "edges.csv")

DATES = all_days(DAILY["date"].min(), DAILY["date"].max())   # every calendar day, gaps included
QUBITS = list(range(156))
GLITCH_METRICS = set(GLITCH.metric.unique())    # glitch detection only covers some metrics


# Fixed color range per metric (common.color_range: P2-P98 of the daily per-qubit
# medians of all three backends over the whole period) - the same rule as the static
# figures, so a color means the same value on every backend, day and figure.
def _range(m, log):
    lo, hi = color_range(DAILY[m], log)
    return (float(np.log10(lo)), float(np.log10(hi))) if log else (lo, hi)


CRANGE = {(m, lg): _range(m, lg) for m in METRICS for lg in (False, True)}


# Edge coordinates (union of couplers of one backend), built once per backend
def _edge_xy(backend):
    e = EDGES[EDGES.backend == backend]
    xs, ys = [], []
    for q1, q2 in zip(e.q1, e.q2):
        xs += [LAYOUT.at[q1, "x"], LAYOUT.at[q2, "x"], None]
        ys += [LAYOUT.at[q1, "y"], LAYOUT.at[q2, "y"], None]
    return xs, ys


EDGE_XY = {b: _edge_xy(b) for b in BACKENDS}

# Default qubit: the one with the most glitch events on the first backend
DEFAULT_QUBIT = int(GLITCH[GLITCH.backend == BACKENDS[0]].qubit.value_counts().idxmax())
DEFAULT_QUBIT_METRICS = ["T1", "T2", "readout_error"]


def transform(v, log):
    return np.log10(np.clip(v, LOG_FLOOR, None)) if log else v


def log_ticks(*series):
    """Tick values for a log axis covering the given data: 1-2-5 in every decade
    (e.g. 20, 50, 100, 200); finer steps (1-2-3-5-7, then 1..9) when that leaves fewer
    than three ticks inside the data; Plotly's own ticks for very narrow ranges.
    With only powers of ten a range like 30-150 µs would get a single tick (100)."""
    v = pd.concat([pd.Series(np.asarray(x, dtype=float)) for x in series]).dropna()
    v = v[v > 0]
    if v.empty:
        return {}
    lo, hi = v.min(), v.max()
    decades = range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
    for steps in ((1, 2, 5), (1, 2, 3, 5, 7), (1, 2, 3, 4, 5, 6, 7, 8, 9)):
        ticks = [k * 10.0 ** e for e in decades for k in steps]
        # keep the ticks inside the data, plus one on each side so the ends are labelled
        inside = [t for t in ticks if lo <= t <= hi]
        below = [t for t in ticks if t < lo][-1:]
        above = [t for t in ticks if t > hi][:1]
        if len(inside) >= 3:
            break
    else:
        return {}           # very narrow range: let Plotly choose the ticks
    vals = below + inside + above
    return dict(tickvals=vals, ticktext=[f"{t:g}" for t in vals])


def colorbar(metric, log, lo, hi):
    cb = dict(title=dict(text=mlabel(metric), side="right", font=dict(size=11, color=INK_2)),
              thickness=10, len=0.85, outlinewidth=0, tickfont=dict(size=10, color=INK_2))
    if log:
        ticks = np.arange(np.floor(lo), np.ceil(hi) + 0.01, 1.0)
        fine = sorted({t + np.log10(k) for t in ticks for k in (1, 2, 5)})
        fine = [t for t in fine if lo - 1e-9 <= t <= hi + 1e-9] or [lo, hi]
        cb.update(tickvals=fine, ticktext=[f"{10 ** t:.2g}" for t in fine])
    return cb


def base_layout(fig, **kw):
    kw.setdefault("margin", dict(l=50, r=20, t=10, b=40))
    kw.setdefault("plot_bgcolor", SURFACE)
    fig.update_layout(template="plotly_white", font=dict(family=FONT, size=11, color=INK_2),
                      paper_bgcolor=SURFACE,
                      hoverlabel=dict(bgcolor="white", font=dict(family=FONT, color=INK)), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def filt(backend, start, end):
    d = DAILY[(DAILY.backend == backend) & (DAILY.date >= start) & (DAILY.date <= end)]
    g = GLITCH[(GLITCH.backend == backend) & (GLITCH.date >= start) & (GLITCH.date <= end)]
    return d, g


def stats(metric, d, g):
    """Median, P10-P90 text and this metric's glitch events (None if glitch detection does
    not cover the metric) of one backend - shared by the overview cards and backend tiles."""
    v = d[metric]
    spread = f"{fmt(metric, v.quantile(.1))} – {fmt(metric, v.quantile(.9))}"
    glitches = g[g.metric == metric] if metric in GLITCH_METRICS else None
    return fmt(metric, v.median()), spread, glitches


def date_bounds(start, end):
    """Slider index range covered by the selected date range."""
    start, end = max(start, DATES[0]), min(end, DATES[-1])
    lo = next((i for i, d in enumerate(DATES) if d >= start), 0)
    hi = next((i for i in range(len(DATES) - 1, -1, -1) if DATES[i] <= end), len(DATES) - 1)
    return lo, max(lo, hi)


def day_marks(lo, hi):
    marks = {i: pd.Timestamp(DATES[i]).strftime("%b") for i in range(lo, hi + 1)
             if DATES[i].endswith("-01")}
    if len(marks) < 2:            # short range: label both ends instead
        marks = {lo: DATES[lo][5:], hi: DATES[hi][5:]}
    return marks


# ----------------------------- chip-wide events ------------------------------
EVENT_STYLE = {"stale": (STALE_COLOR, "stale data"), "shift": (SHIFT_COLOR, "chip-wide shift")}


def _events(backend, metric, start, end):
    e = events_for(EVENTS, backend, metric)
    return e[(e.end.str[:10] >= start) & (e.start.str[:10] <= end)]


def _span(e, start, end):
    """Event start/end as timestamps, clipped to the selected date range so a band that
    began earlier does not stretch the x axis. Returns (x0, x1, x0_clipped, x1_clipped)."""
    lo, hi = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    x0, x1 = pd.Timestamp(e.start), pd.Timestamp(e.end)
    return max(x0, lo), min(x1, hi), x0 < lo, x1 > hi


def add_event_bands(fig, backend, metric, start, end, label=True, **kw):
    """Light background bands (time-series charts) for stale data and chip-wide shifts."""
    for e in _events(backend, metric, start, end).itertuples():
        color, name = EVENT_STYLE[e.kind]
        text = dict(annotation_text=name, annotation_font=dict(size=10, color=color),
                    annotation_position="top left" if e.kind == "stale" else "bottom left") \
            if label else {}
        x0, x1, _, _ = _span(e, start, end)
        fig.add_vrect(x0=x0, x1=x1, fillcolor=color,
                      opacity=0.13, line_width=0, layer="below", **text, **kw)


def add_event_strip(fig, backend, metric, start, end):
    """Colored strip above a heatmap (bands on top of the cells would hide the colors)."""
    for e in _events(backend, metric, start, end).itertuples():
        color, _ = EVENT_STYLE[e.kind]
        y0 = 1.055 if e.kind == "stale" else 1.01
        x0, x1, cut0, cut1 = _span(e, start, end)
        fig.add_shape(type="rect", xref="x", yref="paper", x0=x0, x1=x1, y0=y0, y1=y0 + 0.035,
                      fillcolor=color, line_width=0)
        for x, cut in ((x0, cut0), (x1, cut1)):
            if not cut:          # dotted guide only at the event's real start / end
                fig.add_vline(x=x, line=dict(color=color, width=1, dash="dot"))


# ----------------------------- figures ---------------------------------------
def fig_compare(metric, log, start, end, sel_backend):
    d = DAILY[(DAILY.date >= start) & (DAILY.date <= end)]
    q = (d.groupby(["backend", "date"])[metric]
           .quantile([0.1, 0.5, 0.9]).unstack().reset_index())
    q["t"] = pd.to_datetime(q.date)
    fig = go.Figure()
    # draw the selected backend last so it sits on top
    for b in sorted(BACKENDS, key=lambda b: b == sel_backend):
        s = q[q.backend == b]
        sel = b == sel_backend
        rgb = tuple(int(BACKEND_COLORS[b][i:i + 2], 16) for i in (1, 3, 5))
        band = "rgba({},{},{},{})".format(*rgb, 0.16 if sel else 0.05)
        line = BACKEND_COLORS[b] if sel else "rgba({},{},{},0.45)".format(*rgb)
        name = f"{b} (selected)" if sel else b
        fig.add_trace(go.Scatter(x=s.t, y=s[0.9], mode="lines", line=dict(width=0),
                                 legendgroup=b, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=s.t, y=s[0.1], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=band, legendgroup=b, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=s.t, y=s[0.5], mode="lines", name=name, legendgroup=b,
                                 line=dict(color=line, width=2.5 if sel else 1.5),
                                 customdata=np.c_[s[0.1], s[0.9]],
                                 hovertemplate=f"{b}: %{{y:.4g}} "
                                               "(10–90%: %{customdata[0]:.3g}–%{customdata[1]:.3g})"
                                               "<extra></extra>"))
    add_event_bands(fig, sel_backend, metric, start, end)
    base_layout(fig, height=330, hovermode="x unified",
                legend=dict(orientation="h", y=1.1, x=0, traceorder="normal"))
    fig.update_yaxes(title=f"{mlabel(metric)} across qubits", type="log" if log else "linear",
                     **(log_ticks(q[0.1], q[0.9]) if log else {}))
    return fig


def fig_chip(backend, metric, log, start, end, mode, day, sel_q):
    d, g = filt(backend, start, end)
    if mode == "day":
        vals = DAILY[(DAILY.backend == backend) & (DAILY.date == day)].set_index("qubit")[metric]
        g = g[g.date == day]
        title_txt = f"Single day: {day}"
    else:
        vals = d.groupby("qubit")[metric].median()
        title_txt = f"Median over {start} → {end}"
    vals = vals.reindex(QUBITS)
    gcount = g.groupby("qubit").size().reindex(QUBITS, fill_value=0)
    lo, hi = CRANGE[(metric, log)]
    ex, ey = EDGE_XY[backend]

    have = vals.notna()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#cfcec9", width=1),
                             hoverinfo="skip", showlegend=False))
    if (~have).any():        # qubits with no data
        q = vals.index[~have]
        fig.add_trace(go.Scatter(
            x=LAYOUT.loc[q, "x"], y=LAYOUT.loc[q, "y"], mode="markers", customdata=list(q),
            marker=dict(size=13, color=NODATA, line=dict(color="#b9b8b2", width=1)),
            hovertemplate="Qubit %{customdata}<br>no data<extra></extra>", showlegend=False))
    q = vals.index[have]
    hover = [f"<b>Qubit {qq}</b><br>{mlabel(metric)}: {v:.4g}<br>glitch events: {gcount[qq]}"
             for qq, v in zip(q, vals[have])]
    fig.add_trace(go.Scatter(
        x=LAYOUT.loc[q, "x"], y=LAYOUT.loc[q, "y"], mode="markers", customdata=list(q),
        text=hover, hovertemplate="%{text}<extra></extra>", showlegend=False,
        marker=dict(size=13, color=transform(vals[have].to_numpy(), log),
                    colorscale=METRICS[metric]["cmap"], cmin=lo, cmax=hi,
                    colorbar=colorbar(metric, log, lo, hi),
                    line=dict(color="#9a9994", width=0.8))))
    if sel_q is not None:    # ring around the selected qubit
        fig.add_trace(go.Scatter(
            x=[LAYOUT.at[sel_q, "x"]], y=[LAYOUT.at[sel_q, "y"]], mode="markers",
            hoverinfo="skip", showlegend=False,
            marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(color=INK, width=2))))
    base_layout(fig, height=480, margin=dict(l=10, r=10, t=30, b=10),
                title=dict(text=title_txt, x=0.01, y=0.98, font=dict(size=12, color=INK_2)))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return fig


def fig_heatmap(backend, metric, log, start, end, sel_q, mode, day):
    d, _ = filt(backend, start, end)
    days = [x for x in DATES if start <= x <= end]          # missing days stay as gray columns
    piv = d.pivot(index="qubit", columns="date", values=metric).reindex(index=QUBITS, columns=days)
    lo, hi = CRANGE[(metric, log)]
    z = transform(piv.to_numpy(dtype=float), log)
    fig = go.Figure(go.Heatmap(
        z=z, x=pd.to_datetime(piv.columns), y=piv.index, customdata=piv.to_numpy(),
        colorscale=METRICS[metric]["cmap"], zmin=lo, zmax=hi,
        colorbar=colorbar(metric, log, lo, hi), xgap=0, ygap=0,
        hovertemplate="Qubit %{y}<br>%{x|%Y-%m-%d}<br>" + mlabel(metric)
                      + ": %{customdata:.4g}<extra></extra>"))
    if sel_q is not None:
        fig.add_hrect(y0=sel_q - 0.5, y1=sel_q + 0.5, line=dict(color=INK, width=1.5),
                      fillcolor="rgba(0,0,0,0)")
    if mode == "day":        # mark the day the chip map is showing
        fig.add_vline(x=pd.Timestamp(day), line=dict(color=INK, width=1.5, dash="dot"))
    add_event_strip(fig, backend, metric, start, end)
    base_layout(fig, height=480, margin=dict(l=55, r=20, t=40, b=40), plot_bgcolor=NODATA)
    fig.update_yaxes(title="Qubit index", autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def fig_qubit(backend, qubit, metrics, focus, log, start, end, resolution):
    """resolution 'calib': every calibration as a step line (value holds until the next
    calibration) against the chip median of each snapshot - glitch markers sit on the line.
    resolution 'daily': daily medians, smoother but hides jumps inside a day."""
    _, g = filt(backend, start, end)
    g = g[g.qubit == qubit]
    t_lo, t_hi = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    if resolution == "calib":
        one = CALIB[(CALIB.backend == backend) & (CALIB.qubit == qubit)
                    & (CALIB.t >= t_lo) & (CALIB.t < t_hi)]
        chip = CHIP[(CHIP.backend == backend) & (CHIP.t >= t_lo) & (CHIP.t < t_hi)].set_index("t")
        shape, qname = "hv", f"Qubit {qubit} (each calibration)"
    else:
        d, _ = filt(backend, start, end)
        d = d.assign(t=pd.to_datetime(d.date))
        one = d[d.qubit == qubit]
        chip = d.groupby("t")[metrics].median()
        shape, qname = "linear", f"Qubit {qubit} (daily median)"
    n = len(metrics)
    height = 130 * n + 110
    titles = [(f"<b>{mlabel(m)}</b>  ← selected metric" if m == focus else mlabel(m)) for m in metrics]
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True,
                        vertical_spacing=min(0.08, 45 / height), subplot_titles=titles)
    col = BACKEND_COLORS[backend]
    for i, m in enumerate(metrics, start=1):
        first = i == 1
        fig.add_trace(go.Scatter(x=chip.index, y=chip[m], mode="lines", name="Chip median",
                                 line=dict(color=MUTED, width=1.3, dash="dot", shape=shape),
                                 legendgroup="chip", showlegend=first,
                                 hovertemplate="chip median: %{y:.4g}<extra></extra>"), row=i, col=1)
        s1 = one[["t", m]].dropna()
        fig.add_trace(go.Scatter(x=s1.t, y=s1[m], mode="lines", name=qname,
                                 line=dict(color=col, width=2.0 if m == focus else 1.4, shape=shape),
                                 legendgroup="q", showlegend=first,
                                 hovertemplate=f"qubit {qubit}: %{{y:.4g}}<extra></extra>"), row=i, col=1)
        ecol = f"expected_{m}"
        if ecol in one.columns:
            se = one[["t", ecol]].dropna()
            fig.add_trace(go.Scatter(x=se.t, y=se[ecol], mode="lines", name="Expected (no glitch)",
                                     line=dict(color=INK_2, width=1.2, dash="dash", shape=shape),
                                     legendgroup="exp", showlegend=False,
                                     hovertemplate="expected: %{y:.4g}<extra></extra>"), row=i, col=1)
        gm = g[g.metric == m]
        # how long each level shift lasted: a bar at its first value, from start to end
        sh = gm[gm.kind == "shift"]
        for worse, c in ((True, WORSE), (False, BETTER)):
            ss = sh[sh.worse == worse]
            if len(ss):
                xs = [v for r in ss.itertuples() for v in (r.t, r.t_end, None)]
                ys = [v for r in ss.itertuples() for v in (r.value, r.value, None)]
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=c, width=3),
                                         opacity=0.45, showlegend=False, hoverinfo="skip"),
                              row=i, col=1)
        for (kind, direction), sym in GLITCH_SYM.items():
            for worse, c in ((True, WORSE), (False, BETTER)):
                gg = gm[(gm.kind == kind) & (gm.direction == direction) & (gm.worse == worse)]
                name = f"{KIND_NAME[kind]} – {'worse' if worse else 'better'}"
                fig.add_trace(go.Scatter(
                    x=gg.t, y=gg.value, mode="markers", name=name, legendgroup=name, showlegend=False,
                    marker=dict(symbol=sym, size=12 if kind == "spike" else 13, color=c,
                                line=dict(color=c if kind == "shift" else "white", width=1 if kind == "spike" else 1.5)),
                    customdata=np.c_[gg.baseline, gg.duration_days],
                    hovertemplate=f"<b>{KIND_NAME[kind].lower()} {'▲' if direction == 'up' else '▼'}"
                                  f" ({'worse' if worse else 'better'})</b> %{{x|%Y-%m-%d %H:%M}}"
                                  "<br>value: %{y:.4g} · expected: %{customdata[0]:.4g}"
                                  "<br>lasted %{customdata[1]:.1f} days<extra></extra>"),
                    row=i, col=1)
        use_log = log if m == focus else METRICS[m]["log"]
        if use_log:
            fig.update_yaxes(type="log", **log_ticks(s1[m], chip[m], gm.value), row=i, col=1)
    add_event_bands(fig, backend, focus, start, end, label=False, row="all", col=1)
    # one legend entry per glitch type / expected line, if it appears at all
    seen = set()
    for tr in fig.data:
        if tr.legendgroup and tr.legendgroup not in ("chip", "q") and tr.x is not None and len(tr.x):
            tr.showlegend = tr.name not in seen
            seen.add(tr.name)
    base_layout(fig, height=height, margin=dict(l=55, r=15, t=30, b=60), hovermode="x unified",
                legend=dict(orientation="h", y=-50 / height, x=0, font=dict(size=10)))
    for a, m in zip(fig.layout.annotations, metrics):
        a.update(x=0, xanchor="left", font=dict(size=11, color=INK if m == focus else INK_2))
    return fig


# ----------------------------- layout helpers --------------------------------
CARD = dict(background=SURFACE, border=f"1px solid {GRID}", borderRadius="10px", padding="14px 16px")
H2 = dict(margin="0 0 2px 0", fontSize="15px", color=INK, fontWeight=600)
SUB = dict(margin="0 0 8px 0", fontSize="12px", color=INK_2)
LBL = dict(fontSize="11px", color=INK_2, fontWeight=600, textTransform="uppercase",
           letterSpacing="0.04em", marginBottom="4px")
BTN = dict(fontSize="12px", padding="4px 10px", cursor="pointer", border=f"1px solid {GRID}",
           borderRadius="6px", background=PAGE, color=INK)
BTN_ON = {**BTN, "background": INK, "color": "white", "border": f"1px solid {INK}"}
NAV = dict(fontSize="13px", padding="6px 14px", cursor="pointer", border=f"1px solid {GRID}",
           borderRadius="999px", background=SURFACE, color=INK_2, fontFamily=FONT)
NAV_ON = {**NAV, "background": INK, "color": "white", "border": f"1px solid {INK}", "fontWeight": 600}
TILE_VAL = dict(fontSize="22px", fontWeight=600, color=INK)
TILE_SUB = dict(fontSize="12px", color=INK_2, marginTop="2px")
VIEWS = ["overview", "backend", "qubit"]


def control(label, comp, width):
    return html.Div([html.Div(label, style=LBL), comp], style=dict(width=width))


def card(title, sub, *children, style=None):
    head = [html.H2(title, style=H2)] + ([html.P(sub, style=SUB)] if sub else [])
    return html.Div([*head, *children], style={**CARD, **(style or {})})


def page(view, title, controls, *children):
    """One view: header row (title + live status left, the page's own controls
    right) followed by its content. Shown/hidden by the navigation."""
    header = html.Div(style=dict(display="flex", justifyContent="space-between", alignItems="flex-end",
                                 flexWrap="wrap", gap="12px", marginBottom="12px"), children=[
        html.Div([
            html.Div(title, style=dict(fontSize="18px", fontWeight=700, color=INK)),
            html.Div(id=f"{view}-status", style=dict(fontSize="12px", color=INK_2, marginTop="2px")),
        ]),
        html.Div(controls, style=dict(display="flex", gap="16px", alignItems="flex-end",
                                      flexWrap="wrap")),
    ])
    return html.Div([header, *children], id=f"page-{view}")


def tile(tile_id, clickable=False):
    style = {**CARD, **({"cursor": "pointer"} if clickable else {})}
    return html.Div(id=tile_id, n_clicks=0, style=style)


def tile_body(label, value, sub=None, hint=None):
    out = [html.Div(label, style=LBL), html.Div(value, style=TILE_VAL)]
    if sub:
        out.append(html.Div(sub, style=TILE_SUB))
    if hint:
        out.append(html.Div(hint, style={**TILE_SUB, "color": MUTED}))
    return out


def graph(gid):
    return dcc.Graph(id=gid, config=dict(displaylogo=False))


# ----------------------------- layout ----------------------------------------
app = Dash(__name__, title="IBM Quantum Calibration Explorer")

top_bar = html.Div(style=dict(position="sticky", top="0", zIndex=20, background=PAGE,
                              padding="12px 0 10px 0", borderBottom=f"1px solid {GRID}",
                              marginBottom="16px"), children=[
    html.Div(style=dict(display="flex", gap="18px", flexWrap="wrap", alignItems="flex-end"), children=[
        control("Metric · all views",
                dcc.Dropdown([{"label": mlabel(m), "value": m} for m in METRICS],
                             "T1", id="metric", clearable=False), "240px"),
        control("Scale", dcc.RadioItems(
            [{"label": " Linear", "value": "lin"}, {"label": " Log", "value": "log"}], "lin",
            id="scale", inline=True, inputStyle=dict(marginLeft="8px"),
            style=dict(fontSize="13px", paddingBottom="8px", whiteSpace="nowrap")), "150px"),
        control("Date range · all views", dcc.DatePickerRange(
            id="dates", min_date_allowed=DATES[0], max_date_allowed=DATES[-1],
            start_date=DATES[0], end_date=DATES[-1], display_format="YYYY-MM-DD"), "300px"),
        html.Div(id="metric-desc", style=dict(fontSize="12px", color=INK_2, paddingBottom="8px")),
    ]),
    # breadcrumb navigation: Overview › backend › qubit (each crumb is a button)
    html.Div(style=dict(display="flex", gap="8px", alignItems="center", marginTop="12px"), children=[
        html.Button("Overview", id="nav-overview", n_clicks=0, style=NAV_ON),
        html.Span("›", style=dict(color=MUTED)),
        html.Button(id="nav-backend", n_clicks=0, style=NAV),
        html.Span("›", style=dict(color=MUTED)),
        html.Button(id="nav-qubit", n_clicks=0, style=NAV),
        html.Span("Click a card, a qubit or a heatmap row to go one level deeper.",
                  style=dict(fontSize="12px", color=MUTED, marginLeft="10px")),
    ]),
])

page_overview = page(
    "overview", "Overview — all three backends", [],
    html.Div(style=dict(display="grid", gridTemplateColumns="repeat(3, 1fr)", gap="12px",
                        marginBottom="12px"),
             children=[tile(f"fleet-{b}", clickable=True) for b in BACKENDS]),
    html.Div(style=dict(display="flex", flexWrap="wrap", gap="14px"), children=[
        card("Backend comparison", "Chip-wide median per day (line) and 10th–90th percentile across "
                                   "the 156 qubits (band). The current backend is highlighted; its "
                                   "stale-data / chip-wide-shift periods are shaded.",
             graph("compare"), style=dict(flex="3 1 600px", minWidth="0")),
        card("Worst qubits across the fleet", None, html.Div(id="worst-list"),
             style=dict(flex="1 1 300px", minWidth="0")),
    ]),
)

page_backend = page(
    "backend", "Backend",
    [control("Backend", dcc.Dropdown(BACKENDS, BACKENDS[0], id="backend", clearable=False), "190px")],
    html.Div(style=dict(display="grid", gridTemplateColumns="repeat(4, 1fr)", gap="12px",
                        marginBottom="12px"),
             children=[tile("bk-median"), tile("bk-spread"), tile("bk-worst", clickable=True),
                       tile("bk-glitch")]),
    html.Div(style=dict(display="flex", flexWrap="wrap", gap="14px"), children=[
        card("Chip map", "Qubits on the physical heavy-hex lattice. Gray = no data. "
                         "Click a qubit to open it.",
             graph("chip"),
             html.Div(style=dict(display="flex", gap="8px", alignItems="center"), children=[
                 html.Button("Range median", id="median-btn", n_clicks=0, style=BTN_ON),
                 html.Button("▶ Play", id="play", n_clicks=0, style=BTN),
                 html.Div(dcc.Slider(0, len(DATES) - 1, 1, value=len(DATES) - 1, id="day",
                                     marks=day_marks(0, len(DATES) - 1), updatemode="drag",
                                     allow_direct_input=False,
                                     tooltip=dict(placement="bottom", always_visible=False)),
                          style=dict(flex="1", minWidth="160px")),
             ]),
             html.Div(id="day-label", style=dict(fontSize="12px", color=INK_2, marginTop="4px")),
             dcc.Interval(id="tick", interval=350, disabled=True),
             style=dict(flex="2 1 420px", minWidth="0")),
        card("Qubit × day heatmap", "Rows = qubits, columns = days. Horizontal streaks = persistently "
                                    "bad/good qubits; vertical stripes = chip-wide events (strip above: gray = "
                                    "stale data, amber = chip-wide shift). Gray columns = no data. "
                                    "Click a row to open that qubit.",
             graph("heatmap"), style=dict(flex="3 1 560px", minWidth="0")),
    ]),
)

page_qubit = page(
    "qubit", "Qubit",
    [control("Qubit", dcc.Dropdown(QUBITS, DEFAULT_QUBIT, id="qubit", clearable=False), "100px"),
     control("Resolution", dcc.RadioItems(
         [{"label": " Each calibration", "value": "calib"}, {"label": " Daily median", "value": "daily"}],
         "calib", id="resolution", inline=True, inputStyle=dict(marginLeft="8px"),
         style=dict(fontSize="12px", paddingBottom="8px", whiteSpace="nowrap")), "auto"),
     control("Also show", dcc.Checklist(
         [{"label": f" {METRICS[m]['label']}", "value": m} for m in METRICS],
         DEFAULT_QUBIT_METRICS, id="qubit-metrics", inline=True,
         inputStyle=dict(marginLeft="10px"), style=dict(fontSize="12px", paddingBottom="8px")),
         "auto")],
    html.Div(style=dict(display="flex", flexWrap="wrap", gap="14px"), children=[
        card("Time series", "This qubit vs. the chip median. Dashed = expected value (what the qubit "
                            "would be without a glitch). ▲▼ = spike (back to normal within 2 days), "
                            "arrow with bar = level shift (stays away longer; the bar shows how "
                            "long). Red = worse, green = better. Shaded = stale data (gray) / "
                            "chip-wide shift of the selected metric (amber).",
             graph("qubit-fig"), style=dict(flex="3 1 600px", minWidth="0")),
        card("Glitch events", None, html.Div(id="glitch-table"),
             style=dict(flex="1 1 300px", minWidth="0")),
    ]),
)

app.layout = html.Div(style=dict(fontFamily=FONT, background=PAGE, color=INK, minHeight="100vh",
                                 padding="20px 28px"), children=[
    html.H1("IBM Quantum Calibration Explorer", style=dict(margin="0", fontSize="22px")),
    html.P("Daily calibration of 156 qubits on three IBM Heron chips (ibm_fez, ibm_kingston, "
           "ibm_marrakesh), 31 Mar – 27 Sep 2026. Each value is the daily median of the 6-hourly "
           "calibration snapshots.",
           style=dict(color=INK_2, fontSize="13px", margin="4px 0 0 0", maxWidth="1000px")),
    top_bar,
    page_overview,
    page_backend,
    page_qubit,
    dcc.Store(id="view", data="overview"),
    dcc.Store(id="range", data=[DATES[0], DATES[-1]]),   # date range as 'YYYY-MM-DD' strings
    dcc.Store(id="chip-mode", data="period"),
    dcc.Store(id="worst-q"),
    dcc.Store(id="worst-list-data"),
    html.P("Data: IBM Quantum backend properties, sampled every 6 h. "
           "Source files: dashboard_data/ (built by prepare_dashboard_data.py).",
           style=dict(fontSize="11px", color=MUTED, marginTop="16px")),
])


# ----------------------------- callbacks: navigation -------------------------
@app.callback(Output("view", "data"), Output("backend", "value"), Output("qubit", "value"),
              Input("nav-overview", "n_clicks"), Input("nav-backend", "n_clicks"),
              Input("nav-qubit", "n_clicks"),
              *[Input(f"fleet-{b}", "n_clicks") for b in BACKENDS],
              Input({"type": "worst-row", "idx": ALL}, "n_clicks"),
              Input("chip", "clickData"), Input("heatmap", "clickData"),
              Input("bk-worst", "n_clicks"),
              State("worst-list-data", "data"), State("worst-q", "data"),
              prevent_initial_call=True)
def navigate(*args):
    """Every click that moves between views: breadcrumb buttons, backend cards,
    the fleet worst-qubit list, chip map / heatmap clicks, the worst-qubit tile."""
    worst_list, worst_q = args[-2], args[-1]
    trig = ctx.triggered_id
    if trig is None or not ctx.triggered[0]["value"]:      # e.g. rows re-rendered with 0 clicks
        return no_update, no_update, no_update
    if isinstance(trig, dict):                             # fleet worst-qubit row
        b, q = worst_list[trig["idx"]]
        return "qubit", b, q
    if trig.startswith("nav-"):
        return trig.removeprefix("nav-"), no_update, no_update
    if trig.startswith("fleet-"):
        return "backend", trig.removeprefix("fleet-"), no_update
    if trig == "chip":
        cd = ctx.triggered[0]["value"]["points"][0].get("customdata")
        return ("qubit", no_update, int(cd)) if cd is not None else (no_update,) * 3
    if trig == "heatmap":
        return "qubit", no_update, int(ctx.triggered[0]["value"]["points"][0]["y"])
    if trig == "bk-worst" and worst_q is not None:
        return "qubit", no_update, worst_q
    return no_update, no_update, no_update


@app.callback(*[Output(f"page-{v}", "style") for v in VIEWS],
              *[Output(f"nav-{v}", "style") for v in VIEWS],
              Output("nav-backend", "children"), Output("nav-qubit", "children"),
              Input("view", "data"), Input("backend", "value"), Input("qubit", "value"))
def show_view(view, backend, q):
    pages = [dict(display="block" if v == view else "none") for v in VIEWS]
    navs = [NAV_ON if v == view else NAV for v in VIEWS]
    return (*pages, *navs, f"Backend: {backend}", f"Qubit {q} on {backend}")


# ----------------------------- callbacks: controls ---------------------------
@app.callback(Output("range", "data"), Input("dates", "start_date"), Input("dates", "end_date"))
def on_dates(start, end):
    """Single place that reads the date picker: every other callback uses the
    'range' store, so the date strings are cut to 'YYYY-MM-DD' only here."""
    return [start[:10], end[:10]]


@app.callback(Output("scale", "value"), Output("metric-desc", "children"),
              Output("qubit-metrics", "value"),
              Input("metric", "value"), State("qubit-metrics", "value"))
def on_metric(metric, shown):
    """Default scale for the metric, and make sure the qubit view shows it."""
    shown = list(shown or [])
    if metric not in shown:
        shown = [metric] + shown
    return ("log" if METRICS[metric]["log"] else "lin"), METRICS[metric]["desc"], shown


@app.callback(Output("tick", "disabled"), Output("play", "children"),
              Input("play", "n_clicks"), Input("median-btn", "n_clicks"), Input("view", "data"),
              State("tick", "disabled"), prevent_initial_call=True)
def toggle_play(_, __, view, disabled):
    if ctx.triggered_id in ("median-btn", "view"):        # stop playing when leaving the page
        return True, "▶ Play"
    playing = disabled          # was stopped -> start
    return (not playing), ("❚❚ Pause" if playing else "▶ Play")


@app.callback(Output("day", "value"), Output("day", "min"), Output("day", "max"),
              Output("day", "marks"), Output("chip-mode", "data"),
              Input("range", "data"), Input("day", "value"),
              Input("median-btn", "n_clicks"), Input("tick", "n_intervals"),
              prevent_initial_call=True)
def day_controller(rng, day, _, __):
    """Single owner of the day slider and the chip map mode:
    - date range change -> slider limited to that range (mode unchanged)
    - dragging the slider or playing -> single-day mode
    - 'Range median' button -> median mode."""
    lo, hi = date_bounds(*rng)
    trig = ctx.triggered_id
    if trig == "range":
        return min(max(day, lo), hi), lo, hi, day_marks(lo, hi), no_update
    if trig == "median-btn":
        return no_update, no_update, no_update, no_update, "period"
    if trig == "tick":
        nxt = lo if day >= hi or day < lo else day + 1
        return nxt, no_update, no_update, no_update, "day"
    return no_update, no_update, no_update, no_update, "day"     # slider moved by user


@app.callback(Output("day-label", "children"), Output("median-btn", "style"),
              Input("day", "value"), Input("chip-mode", "data"),
              Input("range", "data"))
def day_label(i, mode, rng):
    if mode == "day":
        return f"Showing single day {DATES[i]} (also marked on the heatmap)", BTN
    return f"Showing median over {rng[0]} → {rng[1]}. Drag the slider for a single day.", BTN_ON


# ----------------------------- callbacks: overview ---------------------------
# Graphs are only drawn while their view is visible: a Plotly figure drawn into a
# hidden (display:none) container gets the wrong width, and it saves work.
@app.callback([Output(f"fleet-{b}", "children") for b in BACKENDS]
              + [Output(f"fleet-{b}", "style") for b in BACKENDS]
              + [Output("overview-status", "children")],
              Input("metric", "value"), Input("backend", "value"),
              Input("range", "data"))
def fleet_tiles(metric, sel, rng):
    start, end = rng
    bodies, styles = [], []
    for b in BACKENDS:
        median, spread, gm = stats(metric, *filt(b, start, end))
        glitch = (f"{len(gm):,} {METRICS[metric]['label']} glitch events "
                  f"({(gm.kind == 'shift').sum():,} level shifts)" if gm is not None
                  else "glitch detection: T1 / T2 / readout error only")
        name = html.Span([html.Span("● ", style=dict(color=BACKEND_COLORS[b])), b])
        bodies.append(tile_body(name, median, f"P10–P90: {spread}", f"{glitch} · open →"))
        styles.append({**CARD, "cursor": "pointer",
                       "border": f"2px solid {BACKEND_COLORS[b]}" if b == sel else CARD["border"]})
    status = f"Median {mlabel(metric)} per backend · {start} → {end}"
    return bodies + styles + [status]


@app.callback(Output("worst-list", "children"), Output("worst-list-data", "data"),
              Input("metric", "value"), Input("range", "data"))
def fleet_worst(metric, rng, n=10):
    start, end = rng
    d = DAILY[(DAILY.date >= start) & (DAILY.date <= end)]
    per_q = d.groupby(["backend", "qubit"])[metric].median().dropna()
    if per_q.empty or per_q.max() == per_q.min():
        return html.P("All qubits have the same value for this metric.", style=SUB), []
    top = worst_qubits(per_q, metric, n)
    what = WORST_WORD[METRICS[metric]["better"]]
    fleet_med = per_q.median()
    rows, data = [], []
    for i, ((b, q), v) in enumerate(top.items()):
        data.append([b, int(q)])
        rows.append(html.Div(id={"type": "worst-row", "idx": i}, n_clicks=0, style=dict(
            display="flex", alignItems="center", gap="8px", padding="5px 4px", cursor="pointer",
            borderBottom=f"1px solid {GRID}", fontSize="13px"), children=[
            html.Span(f"{i + 1}", style=dict(width="18px", color=MUTED)),
            html.Span("●", style=dict(color=BACKEND_COLORS[b])),
            html.Span(f"{b} · Q{q}", style=dict(flex="1", color=INK)),
            html.Span(fmt(metric, v), style=dict(fontWeight=600, color=INK)),
            html.Span("→", style=dict(color=MUTED)),
        ]))
    head = html.P(f"{what.capitalize()} median {METRICS[metric]['label']} over the date range "
                  f"(fleet median {fmt(metric, fleet_med)}). Click a row to open the qubit.", style=SUB)
    return [head, *rows], data


@app.callback(Output("compare", "figure"),
              Input("view", "data"), Input("metric", "value"), Input("scale", "value"),
              Input("range", "data"), Input("backend", "value"))
def update_compare(view, metric, scale, rng, backend):
    if view != "overview":
        return no_update
    return fig_compare(metric, scale == "log", *rng, backend)


# ----------------------------- callbacks: backend view -----------------------
@app.callback(Output("bk-median", "children"), Output("bk-spread", "children"),
              Output("bk-worst", "children"), Output("bk-glitch", "children"),
              Output("worst-q", "data"), Output("backend-status", "children"),
              Input("backend", "value"), Input("metric", "value"),
              Input("range", "data"))
def backend_tiles(backend, metric, rng):
    start, end = rng
    d, g = filt(backend, start, end)
    med_txt, spread_txt, gm = stats(metric, d, g)
    per_q = d.groupby("qubit")[metric].median().dropna()
    better = METRICS[metric]["better"]
    if per_q.empty or per_q.max() == per_q.min():     # nothing to single out
        worst_q, worst_lbl = None, "Worst qubit"
    else:
        worst_q = int(worst_qubits(per_q, metric).index[0])
        worst_lbl = (f"Worst qubit ({WORST_WORD[better]} median)" if better
                     else "Longest qubit")

    median = tile_body(f"Median {METRICS[metric]['label']}", med_txt,
                       f"{d.qubit.nunique()} qubits · {d.date.nunique()} days")
    spread = tile_body("P10 – P90 across qubits-days", spread_txt)
    if worst_q is None:
        worst = tile_body(worst_lbl, "–", "all qubits have the same median" if len(per_q) else None)
    else:
        worst = tile_body(worst_lbl, f"Qubit {worst_q}", f"median {fmt(metric, per_q[worst_q])}",
                          "click to open")
    if gm is not None:
        glitch = tile_body(f"{METRICS[metric]['label']} glitch events", f"{len(gm):,}",
                           f"{(gm.kind == 'spike').sum():,} spikes · {(gm.kind == 'shift').sum():,} "
                           f"level shifts · on {gm.qubit.nunique()} qubits")
    else:
        glitch = tile_body("Glitch events", "n/a",
                           "glitch detection covers T1 / T2 / readout error only",
                           f"{len(g):,} across those metrics")
    status = f"{mlabel(metric)} on {backend} · {start} → {end}"
    return median, spread, worst, glitch, worst_q, status


@app.callback(Output("chip", "figure"),
              Input("view", "data"), Input("backend", "value"), Input("metric", "value"),
              Input("scale", "value"), Input("range", "data"),
              Input("chip-mode", "data"), Input("day", "value"), Input("qubit", "value"))
def update_chip(view, backend, metric, scale, rng, mode, day, q):
    if view != "backend":
        return no_update
    return fig_chip(backend, metric, scale == "log", *rng, mode, DATES[day], q)


@app.callback(Output("heatmap", "figure"),
              Input("view", "data"), Input("backend", "value"), Input("metric", "value"),
              Input("scale", "value"), Input("range", "data"),
              Input("qubit", "value"), Input("chip-mode", "data"), Input("day", "value"))
def update_heatmap(view, backend, metric, scale, rng, q, mode, day):
    if view != "backend":
        return no_update
    return fig_heatmap(backend, metric, scale == "log", *rng, q, mode, DATES[day])


# ----------------------------- callbacks: qubit view -------------------------
@app.callback(Output("qubit-status", "children"),
              Input("backend", "value"), Input("qubit", "value"),
              Input("range", "data"))
def qubit_status(backend, q, rng):
    return f"Qubit {q} on {backend} · {rng[0]} → {rng[1]}"


@app.callback(Output("qubit-fig", "figure"), Output("glitch-table", "children"),
              Input("view", "data"), Input("backend", "value"), Input("qubit", "value"),
              Input("qubit-metrics", "value"), Input("metric", "value"), Input("scale", "value"),
              Input("range", "data"), Input("resolution", "value"))
def update_qubit(view, backend, q, shown, metric, scale, rng, resolution):
    if view != "qubit":
        return no_update, no_update
    start, end = rng
    # selected metric first, then the rest in the canonical order
    metrics = [metric] + [m for m in METRICS if m in (shown or []) and m != metric]
    fig = fig_qubit(backend, q, metrics, metric, scale == "log", start, end, resolution)

    _, g = filt(backend, start, end)
    g = g[g.qubit == q].sort_values("t", ascending=False)
    if g.empty:
        table = html.P("No glitch events for this qubit in the date range.", style=SUB)
    else:
        th = dict(textAlign="left", padding="4px 6px", borderBottom=f"1px solid {GRID}",
                  color=INK_2, fontWeight=600, position="sticky", top="0", background=SURFACE)
        td = dict(padding="3px 6px", borderBottom=f"1px solid {GRID}")
        rows = [html.Tr([
            html.Td(r.t.strftime("%Y-%m-%d %H:%M"), style=td),
            html.Td(METRICS[r.metric]["label"],
                    style={**td, "fontWeight": 600 if r.metric == metric else 400}),
            html.Td("▲" if r.direction == "up" else "▼",
                    style={**td, "color": WORSE if r.worse else BETTER},
                    title="worse" if r.worse else "better"),
            html.Td(f"{KIND_NAME[r.kind]} · {r.duration_days:.1f} d", style=td),
            html.Td(fmt(r.metric, r.value), style=td),
            html.Td(fmt(r.metric, r.baseline), style={**td, "color": MUTED}),
        ]) for r in g.itertuples()]
        table = html.Div([
            html.P(f"{len(g)} events ({(g.kind == 'spike').sum()} spikes, "
                   f"{(g.kind == 'shift').sum()} level shifts) · newest first · "
                   "red = worse, green = better", style=SUB),
            html.Div(html.Table([
                html.Thead(html.Tr([html.Th(h, style=th)
                                    for h in ("Time", "Metric", "", "Type · lasted", "Value", "Expected")])),
                html.Tbody(rows)], style=dict(borderCollapse="collapse", fontSize="12px",
                                              width="100%")),
                style=dict(maxHeight=f"{fig.layout.height - 40}px", overflowY="auto")),
        ])
    return fig, table


def _free_port(host, preferred, tries=20):
    """Return `preferred` if nothing listens on it, else the next free port.
    An old dashboard left running in the background keeps the port and makes the
    browser show the OLD version, so say so loudly instead of failing quietly."""
    import socket
    for port in range(preferred, preferred + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((host, port)) != 0:
                if port != preferred:
                    print(f"\n  !! Port {preferred} is already in use (probably an older dashboard "
                          f"still running).\n  !! Find it with:  ss -ltnp | grep {preferred}   "
                          f"and stop it with  kill <pid>\n  !! Using port {port} instead.\n")
                return port
    sys.exit(f"No free port in {preferred}-{preferred + tries - 1}.")


if __name__ == "__main__":
    import os
    HOST = "127.0.0.1"
    PORT = _free_port(HOST, int(os.environ.get("PORT", 8050)))
    print(f"  Dashboard: http://{HOST}:{PORT}   (Ctrl+C to stop)")
    app.run(debug=False, host=HOST, port=PORT)
