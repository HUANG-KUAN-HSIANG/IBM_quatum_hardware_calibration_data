"""
Computations behind the visual report and the technical report.

Everything here starts from the cleaned snapshot table written by summarize_ibm.py
(ibm_summary/ibm_calibration_clean.csv) and the coupling map (coupling_map.csv),
so the report can be rebuilt without an IBM account.

The glitch definition is the one used on the main branch (summarize_ibm.py +
prepare_dashboard_data.py there), written in vectorized form so that the
sensitivity analysis (many parameter settings) runs in seconds:
    1. ratio = value / chip median of the same backend and snapshot
       (readout error: log10 of the ratio)
    2. glitch = ratio differs from the rolling median of the previous 14 snapshots
       by robust z > 5 (median / MAD) AND by > 30 % (T1, T2) or a factor > 2 (readout)
    3. flagged snapshots that repeat the same value (the same calibration reported
       again) count as one event
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "ibm_summary" / "ibm_calibration_clean.csv"
COUPLING = ROOT / "coupling_map.csv"

BACKENDS = ["ibm_fez", "ibm_kingston", "ibm_marrakesh"]
METRICS = ["T1", "T2", "readout_error"]
N_QUBITS = 156

# glitch parameters (main branch)
GLITCH = dict(window=14, min_periods=7, z=5.0, rel=0.30, factor=2.0, floor=0.02)
LOG_METRICS = {"readout_error"}          # error rates: compared on the log10 scale

# high-error qubits (Q2, same rule as summarize_ibm.py)
HIGH_ERR_K = 3.0
N_PERM = 10_000


# ----------------------------- loading ----------------------------------------
def load():
    df = pd.read_csv(CLEAN, usecols=["backend", "snapshot_time", "qubit", *METRICS])
    df["snapshot_time"] = pd.to_datetime(df["snapshot_time"], utc=True)
    df["day"] = df["snapshot_time"].dt.floor("D")
    return df.sort_values(["backend", "qubit", "snapshot_time"]).reset_index(drop=True)


def edges(backend, cm=None):
    """Couplers of one backend, each once (q1 < q2)."""
    cm = pd.read_csv(COUPLING) if cm is None else cm
    e = cm.loc[cm.backend == backend, ["q1", "q2"]].values
    return np.unique(np.sort(e, axis=1), axis=0)


def daily(df):
    """Median of each qubit per calendar day (one value per qubit and day)."""
    return df.groupby(["backend", "qubit", "day"])[METRICS].median().reset_index()


# ----------------------------- Q1: stability ----------------------------------
def chip_timeline(d):
    """Per backend and day: median, 10th and 90th percentile across qubits."""
    g = d.groupby(["backend", "day"])
    return pd.concat({"median": g[METRICS].median(), "p10": g[METRICS].quantile(.1),
                      "p90": g[METRICS].quantile(.9)}, axis=1)


def variance_split(d):
    """Share of the variance of log10(daily value) explained by
    which qubit it is (qubit means), which day it is (chip-wide day means), and the
    rest (a qubit changing over time on its own). Shares are computed per backend."""
    rows = []
    for (b, m), x in d.melt(id_vars=["backend", "qubit", "day"], value_vars=METRICS,
                            var_name="metric").groupby(["backend", "metric"]):
        y = np.log10(x["value"].where(x["value"] > 0))
        x = x.assign(y=y).dropna(subset=["y"])
        tot = x.y.var()
        q = x.groupby("qubit").y.transform("mean").var() / tot
        t = x.groupby("day").y.transform("mean").var() / tot
        rows.append(dict(backend=b, metric=m, qubit=q, day=t, rest=1 - q - t))
    return pd.DataFrame(rows)


def rank_persistence(df, lags=(1, 2, 4, 8, 12, 16, 20)):
    """Spearman correlation between the weekly medians of all qubits in week w and
    week w + lag (averaged over w): does a good qubit stay good?"""
    week = (df.snapshot_time - df.snapshot_time.min()).dt.days // 7
    w = df.assign(week=week).groupby(["backend", "qubit", "week"])[METRICS].median()
    rows = []
    for m in METRICS:
        for b, x in w[m].unstack("week").groupby(level=0):
            r = x.rank()                       # rank qubits within each week
            for lag in lags:
                cs = [r.iloc[:, k].corr(r.iloc[:, k + lag]) for k in range(r.shape[1] - lag)
                      if (r.iloc[:, k].notna() & r.iloc[:, k + lag].notna()).sum() > 50]
                rows.append(dict(backend=b, metric=m, lag_weeks=lag, rho=np.mean(cs)))
    return pd.DataFrame(rows)


def cv_by_window(df, windows=(30, 60, 90, 180)):
    """Median over qubits of the coefficient of variation (std / mean of all snapshots)
    in the last 30 / 60 / 90 / 180 days - as in summarize_ibm.py (Q1)."""
    rows = []
    for b, g in df.groupby("backend"):
        end = g.snapshot_time.max()
        for w in windows:
            gw = g[g.snapshot_time > end - pd.Timedelta(days=w)]
            for m in ("T1", "T2"):
                s = gw.groupby("qubit")[m].agg(["mean", "std", "count"])
                s = s[s["count"] >= 3]
                rows.append(dict(backend=b, window=w, metric=m, cv=(s["std"] / s["mean"]).median()))
    return pd.DataFrame(rows)


def day_to_day_change(d):
    """Median absolute relative change of a qubit's daily median from one day to the next."""
    x = d.sort_values(["backend", "qubit", "day"])
    ch = x.groupby(["backend", "qubit"])[METRICS].pct_change().abs()
    return ch.assign(backend=x.backend).groupby("backend").median()


# ----------------------------- Q2: high-error qubits --------------------------
def high_error(df, k=HIGH_ERR_K, log=False):
    """Per-qubit mean readout error and the high-error flag (> median + k * MAD of the
    156 qubits of the backend; log=True applies the rule to log10 values)."""
    m = df.groupby(["backend", "qubit"])["readout_error"].mean().rename("mean_err").reset_index()
    v = np.log10(m.mean_err) if log else m.mean_err
    med = v.groupby(m.backend).transform("median")
    mad = (v - med).abs().groupby(m.backend).transform("median")
    m["high"] = v > med + k * mad
    m["threshold"] = 10 ** (med + k * mad) if log else med + k * mad
    return m


def adjacency_test(flag, e, n=N_PERM, seed=0):
    """Number of couplers whose two qubits are both flagged, and how often random
    placements of the same number of flagged qubits give at least as many."""
    flag = np.asarray(flag, bool)
    obs = int((flag[e[:, 0]] & flag[e[:, 1]]).sum())
    rng = np.random.default_rng(seed)
    perm = np.argsort(rng.random((n, len(flag))), axis=1)      # n random relabelings
    f = flag[perm]
    null = (f[:, e[:, 0]] & f[:, e[:, 1]]).sum(axis=1)
    return dict(n_high=int(flag.sum()), observed=obs, expected=null.mean(),
                p=(np.sum(null >= obs) + 1) / (n + 1), null=null)


def neighbour_correlation(values, e, n=2000, seed=0):
    """Threshold-free check: correlation of log10 mean readout error across couplers,
    against random relabelings."""
    v = np.log10(np.asarray(values, float))
    obs = np.corrcoef(v[e[:, 0]], v[e[:, 1]])[0, 1]
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(p[e[:, 0]], p[e[:, 1]])[0, 1]
                     for p in (rng.permutation(v) for _ in range(n))])
    return dict(r=obs, p=(np.sum(null >= obs) + 1) / (n + 1))


def cross_chip_overlap(he, n=N_PERM, seed=0):
    """Do the same qubit positions tend to be high-error on several chips?
    Statistic: sum over the 3 pairs of chips of |high(A) & high(B)|."""
    sets = [set(he[(he.backend == b) & he.high].qubit) for b in BACKENDS]
    def stat(s):
        return len(s[0] & s[1]) + len(s[0] & s[2]) + len(s[1] & s[2])
    obs = stat(sets)
    rng = np.random.default_rng(seed)
    null = np.array([stat([set(rng.choice(N_QUBITS, len(s), replace=False)) for s in sets])
                     for _ in range(n)])
    return dict(observed=obs, expected=null.mean(), p=(np.sum(null >= obs) + 1) / (n + 1),
                all_three=sorted(sets[0] & sets[1] & sets[2]))


# ----------------------------- Q3: glitches -----------------------------------
def glitch_scores(df, metric, window=GLITCH["window"], min_periods=GLITCH["min_periods"],
                  floor=GLITCH["floor"]):
    """For every snapshot of one metric: chip ratio, baseline (rolling median of the
    previous `window` snapshots of the same qubit), robust z and size of the change."""
    log = metric in LOG_METRICS
    chip = df.groupby(["backend", "snapshot_time"])[metric].transform("median")
    x = df[["backend", "qubit", "snapshot_time", metric]].assign(chip=chip)
    x["s"] = x[metric] / chip.where(chip > 0)
    x = x.dropna(subset=["s"])
    if log:
        x = x[x.s > 0].assign(s=lambda t: np.log10(t.s))
    key = [x.backend, x.qubit]
    prev = x.groupby(["backend", "qubit"]).s.shift(1)
    roll = lambda s: (s.groupby(key).rolling(window, min_periods=min_periods).median()
                       .reset_index(level=[0, 1], drop=True))
    base = roll(prev)
    scale = 1.4826 * roll((prev - base).abs())
    lo = np.log10(1 + floor) if log else floor * base.abs()      # noise floor
    scale = scale.clip(lower=lo).replace(0, np.nan)
    x["z"] = (x.s - base) / scale
    if log:
        x["change"] = 10 ** (x.s - base) - 1                      # value / expected - 1
        x["expected"] = 10 ** base * x.chip
    else:
        x["change"] = (x.s - base) / base.abs()
        x["expected"] = base * x.chip
    return x


def glitches(df, z=GLITCH["z"], rel=GLITCH["rel"], factor=GLITCH["factor"], **kw):
    """Glitch events of T1, T2 and readout error (one row per event)."""
    out = []
    for m in METRICS:
        x = glitch_scores(df, m, **kw)
        if m in LOG_METRICS:
            big = np.abs(np.log10(x.change + 1)) > np.log10(factor)     # x factor or / factor
        else:
            big = x.change.abs() > rel
        hit = x[(x.z.abs() > z) & big]
        out.append(hit.rename(columns={m: "value"})[["backend", "qubit", "snapshot_time", "value",
                                                     "expected", "change", "z"]].assign(metric=m))
    ev = pd.concat(out).sort_values(["backend", "qubit", "metric", "snapshot_time"])
    # the same calibration value flagged again in a later snapshot = the same event
    k = ["backend", "qubit", "metric"]
    same = (ev[k + ["value"]] == ev.groupby(k)[k + ["value"]].shift()).all(axis=1)
    ev = ev[~same].reset_index(drop=True)
    ev["worse"] = np.where(ev.metric == "readout_error", ev.change > 0, ev.change < 0)
    return ev


def glitch_rates(ev, df):
    """Glitches per qubit per 30 days, by backend x metric x direction."""
    span = df.groupby("backend").snapshot_time.agg(lambda t: (t.max() - t.min()).days)
    r = ev.groupby(["backend", "metric", "worse"]).size().rename("n").reset_index()
    r["per_qubit_month"] = r.n / N_QUBITS / r.backend.map(span) * 30
    return r


def qubits_glitching_per_day(ev):
    days = ev.assign(day=ev.snapshot_time.dt.floor("D"))
    return days.groupby(["backend", "day"]).qubit.nunique().rename("n_qubits").reset_index()


# ----------------------------- qubit profiles (PCA + k-means) -----------------
PROFILE_LABELS = {
    "level_T1": "T1 level", "level_T2": "T2 level", "level_readout_error": "readout-error level",
    "var_T1": "T1 variability", "var_T2": "T2 variability",
    "var_readout_error": "readout-error variability", "glitches": "glitch count",
}
PROFILE_K = range(2, 9)


def qubit_profiles(d, ev):
    """One row per qubit, 7 features describing how good and how stable it is:
    level = median of log10(daily value); variability = std of log10(daily value)
    (a relative measure, like the CV); glitches = number of glitch events (Q3).
    Qubits without T1/T2 data are dropped (kingston qubit 146)."""
    logd = d.assign(**{m: np.log10(d[m].where(d[m] > 0)) for m in METRICS})
    g = logd.groupby(["backend", "qubit"])[METRICS]
    f = pd.concat([g.median().add_prefix("level_"), g.std().add_prefix("var_")], axis=1)
    f["glitches"] = ev.groupby(["backend", "qubit"]).size().reindex(f.index).fillna(0)
    return f[list(PROFILE_LABELS)].dropna()


def standardise_within_chip(f):
    """z-score every feature within each backend, so that differences between the
    chips (e.g. the longer T1 of kingston) do not dominate the profiles."""
    return f.groupby(level="backend").transform(lambda c: (c - c.mean()) / c.std())


def profile_pca(z):
    from sklearn.decomposition import PCA
    p = PCA().fit(z.values)
    scores = pd.DataFrame(p.transform(z.values)[:, :2], index=z.index, columns=["PC1", "PC2"])
    loadings = pd.DataFrame(p.components_[:2].T, index=z.columns, columns=["PC1", "PC2"])
    return scores, loadings, p.explained_variance_ratio_


def kmeans_scan(z, ks=PROFILE_K, n_null=20, seed=0):
    """Silhouette score of k-means for every k, on the real profiles and on n_null
    'cluster-free' data sets: Gaussian clouds with the same size and the same
    covariance as the real data. Real clusters would score clearly above the null."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    x = z.values
    rng = np.random.default_rng(seed)
    nulls = [rng.multivariate_normal(np.zeros(x.shape[1]), np.cov(x.T), len(x)) for _ in range(n_null)]
    rows, labels = [], {}
    for k in ks:
        km = KMeans(k, n_init=20, random_state=seed).fit(x)
        labels[k] = pd.Series(km.labels_, index=z.index)
        null = [silhouette_score(n, KMeans(k, n_init=5, random_state=seed).fit(n).labels_) for n in nulls]
        rows.append(dict(k=k, silhouette=silhouette_score(x, km.labels_),
                         null_mean=np.mean(null), null_max=np.max(null),
                         sizes=sorted(np.bincount(km.labels_).tolist(), reverse=True)))
    return pd.DataFrame(rows), labels
