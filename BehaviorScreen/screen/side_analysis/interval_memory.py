"""
What makes successive inter-bout intervals alike (the interval autocorrelation the renewal models miss), from
the bouts alone, in an experiment of every bout (e.g. phototaxis_bouts). Intervals are log, centered per
trial (so neither fish nor trial gains correlate them) and start after SETTLED_S (past the onset transient).
Centering alone makes a memoryless process look slightly anti-correlated, so every statistic is shown next
to the same one for the intervals shuffled within each trial.
Each bout is of a kind: its category and side if of a selected type ("JT ipsi"; "ipsi" and "contra" alone where
the experiment selects one type), or other. Three explanations predict different things:

- the kind sets the pause: the previous bout's kind (recovery) or the next one's (bout choice depending on
  elapsed time) predicts the interval, and with it the previous interval adds little; kinds come in runs;
- a swim tempo drifting over seconds: the previous interval predicts it whatever the kinds, and the
  correlation fades with the time between intervals, not with how many bouts lie between them;
- self-excitation (Hawkes): intervals shorten as short intervals accumulate, and after a long gap
  (excitation decayed) the interval before it no longer matters.

Kinds in runs are checked against the kinds shuffled within each trial (which keeps each fish's and trial's
share of turns and sides), and the side of a turn against the side of the turn before it, by the time between.
Whether a burst of a type's bouts (e.g. J-turns) makes the later ones less likely: the share of the type among the
bouts after the last one, by how long the run it closed was and the time since. A memory of the last one alone
(the models' memory term) gives the same share whatever the run: the test is a share that falls with the run's
length at the same time since. (Away from its bursts the share is below the trial's whenever the type clusters, so
shuffling the kinds is no control here.)

Whether a slow state within the trial (active or quiet, Frailty's active_state) also sets what the bouts are, three
signatures, each also with the kinds shuffled within trial (no state of the kinds, the times kept):
- the local rate and the local mix: in windows of WINDOW_S with more bouts than their trial's mean, each kind's
  share above its trial's; a state of the rate alone leaves the mix as it is;
- the interval after an other bout by the time since a type's last bout: a recovery after that type does not reach
  it, a state does;
- the types' counts in windows of WINDOW_S, correlated within trial at lags of 0 to MAX_WINDOW_LAG windows: one mode
  replacing another gives negative correlations, beyond the shuffled ones (which only follow the rate).
With --simulate <models>/<rung folder> of a fit of the experiment, every statistic also on the bouts simulated from
that rung on the same fish and trials: what it already explains.

    python -m BehaviorScreen.screen.side_analysis.interval_memory prey_capture_bouts -d <data root> [--simulate <models>/<rung folder>] [-o interval_memory.png]
"""
import argparse
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.sided_process import CONTRA, IPSI
from megabouts.utils import bouts_category_name_short
from BehaviorScreen.screen.control_models.model_config import get_model_config
from BehaviorScreen.screen.control_models.tasks import load_fitted_params, rung_folder
from BehaviorScreen.screen.side_analysis.expected_counts import control_dataset

SETTLED_S, MAX_LAG, TIME_BINS_S, MAX_RUN = 2.0, 15, np.arange(0.0, 8.5, 0.5), 5
TURN_GAPS_S = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf]
WINDOW_S, MAX_WINDOW_LAG, EXCESS_BINS = 1.0, 4, [-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf]


def bout_table(dataset: PointProcessDataset) -> pd.DataFrame:
    """Every bout in the trial window, in order within its stream, with its kind (category and side, or other)."""
    side, selected = dataset.marks["laterality"], np.asarray(dataset.marks["selected"], bool)
    category = np.array(bouts_category_name_short)[dataset.marks["category"]]
    side_name = np.where(side == IPSI, "ipsi", np.where(side == CONTRA, "contra", ""))
    kind = np.char.strip(np.char.add(np.char.add(category, " "), side_name))
    if len(np.unique(category[selected])) == 1:
        kind = np.where(side_name == "", "event", side_name)
    kind = np.where(selected, kind, "other")
    bouts = pd.DataFrame({"stream": dataset.event_fish_idx * dataset.num_trials + dataset.event_trials_idx,
                          "t": dataset.event_times, "kind": kind})
    return bouts[(bouts["t"] >= 0) & (bouts["t"] < dataset.duration_s)].sort_values(["stream", "t"]).reset_index(drop=True)


def shuffled_kinds(bouts: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """The kinds in a random order within each trial, the bout times kept."""
    order = bouts.assign(key=rng.random(len(bouts))).sort_values(["stream", "key"]).index
    return bouts.assign(kind=bouts.loc[order, "kind"].to_numpy())


def intervals(bouts: pd.DataFrame) -> pd.DataFrame:
    """One row per interval within a trial: stream, start time, centered log interval, kinds of the bouts before and after it."""
    nxt = bouts.groupby("stream").shift(-1)
    rows = bouts.assign(y=np.log(nxt["t"] - bouts["t"]), next_kind=nxt["kind"]).dropna(subset=["y"])
    rows = rows[rows["t"] >= SETTLED_S].rename(columns={"kind": "prev_kind"})
    rows["y"] -= rows.groupby("stream")["y"].transform("mean")
    rows["n"] = rows.groupby("stream").cumcount()
    return rows[rows.groupby("stream")["y"].transform("size") > 2].reset_index(drop=True)


def lagged(rows: pd.DataFrame, column: str, lag: int) -> pd.Series:
    """column of the interval lag before, within the stream (NaN where there is none)."""
    return rows.groupby("stream")[column].shift(lag)


def acf(rows: pd.DataFrame, column: str = "y") -> np.ndarray:
    """Correlation of a centered column with itself lag intervals before, lag = 1..MAX_LAG."""
    return np.array([rows[column].corr(lagged(rows, column, lag)) for lag in range(1, MAX_LAG + 1)])


def shuffled(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """The intervals in a random order within each trial: no memory, the same centering."""
    order = rows.assign(key=rng.random(len(rows))).sort_values(["stream", "key"]).index
    return rows.assign(y=rows.loc[order, "y"].to_numpy())


def acf_by_time(rows: pd.DataFrame) -> np.ndarray:
    """Correlation of pairs of intervals of a trial by the time between their starts (TIME_BINS_S), pairs up to 4 MAX_LAG apart."""
    pairs = [(rows["y"], lagged(rows, "y", lag), rows["t"] - lagged(rows, "t", lag)) for lag in range(1, 4 * MAX_LAG + 1)]
    y, y_before, dt = (pd.concat(column, ignore_index=True) for column in zip(*pairs))
    keep = y_before.notna()
    bins = np.digitize(dt[keep], TIME_BINS_S) - 1
    return np.array([np.corrcoef(y[keep][bins == b], y_before[keep][bins == b])[0, 1] if (bins == b).sum() > 100 else np.nan
                     for b in range(len(TIME_BINS_S) - 1)])


def regressions(rows: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Least squares of the interval on the two before it and the kinds of the bouts around it, with each part alone;
    the coefficients (SE) and the residuals of the full model.
    """
    data = rows.assign(y1=lagged(rows, "y", 1), y2=lagged(rows, "y", 2)).dropna(subset=["y1", "y2", "next_kind"])
    dummies = lambda column: pd.get_dummies(data[column], prefix=column, dtype=float).drop(columns=f"{column}_other", errors="ignore")
    parts = {"intervals": data[["y1", "y2"]], "kinds": pd.concat([dummies("prev_kind"), dummies("next_kind")], axis=1)}
    designs = {"intervals": parts["intervals"], "kinds": parts["kinds"], "both": pd.concat(parts.values(), axis=1)}
    table, residuals = {}, None
    for name, design in designs.items():
        X = np.column_stack([np.ones(len(design)), design.to_numpy()])
        beta, *_ = np.linalg.lstsq(X, data["y"].to_numpy(), rcond=None)
        resid = data["y"].to_numpy() - X @ beta
        se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * resid.var())
        table[name] = pd.Series([f"{b:+.3f} ({s:.3f})" for b, s in zip(beta[1:], se[1:])], index=design.columns)
        table[name]["R2"] = f"{1 - resid.var() / data['y'].var():.4f}"
        residuals = resid if name == "both" else residuals
    return pd.DataFrame(table).fillna(""), data.assign(resid=residuals)


def after_short_runs(rows: pd.DataFrame) -> pd.Series:
    """Mean interval after a run of k intervals shorter than the trial's median (k = 0..MAX_RUN, the last k or more)."""
    short = (rows["y"] < rows.groupby("stream")["y"].transform("median")).astype(int)
    run = np.zeros(len(rows), dtype=int)
    for lag in range(1, MAX_RUN + 1):
        before = rows.assign(s=short).groupby("stream")["s"].shift(lag).fillna(0).to_numpy(dtype=int)
        run = np.where(run == lag - 1, run + before, run)
    return rows["y"].groupby(np.minimum(run, MAX_RUN)).mean()


def after_long_gap(rows: pd.DataFrame) -> pd.DataFrame:
    """Slope of the interval on the one two before, after a previous interval in the shortest or longest quarter."""
    data = rows.assign(y1=lagged(rows, "y", 1), y2=lagged(rows, "y", 2)).dropna(subset=["y1", "y2"])
    quarter = pd.qcut(data["y1"], 4, labels=["shortest", "2", "3", "longest"])
    slope = lambda d: np.polyfit(d["y2"] - d["y2"].mean(), d["y"] - d["y"].mean(), 1)[0]
    return pd.Series({q: slope(data[quarter == q]) for q in ["shortest", "longest"]}, name="slope on the interval two before")


def kind_runs(bouts: pd.DataFrame) -> pd.DataFrame:
    """P(kind of a bout | kind of the bout before it) after SETTLED_S, and the kind's overall share (independent kinds: every row the same)."""
    prev = bouts.groupby("stream")["kind"].shift(1)
    keep = prev.notna() & (bouts["t"] >= SETTLED_S)
    table = pd.crosstab(prev[keep].rename("prev_kind"), bouts.loc[keep, "kind"].rename("kind"), normalize="index")
    table.loc["overall"] = bouts.loc[keep, "kind"].value_counts(normalize=True)
    return table[sorted(table.columns, key=lambda k: (k != "other", k))]


def category(kind: pd.Series) -> pd.Series:
    """The category of each bout's kind (JT of "JT ipsi"; "selected" where kinds have no category; None for other)."""
    named = kind.str.split(" ").str[0]
    return named.where(kind.str.contains(" "), "selected").where(kind != "other")


def after_runs(bouts: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    Share of the category name among the bouts after SETTLED_S, by the length of the run of its bouts (in a row) that
    the last of them before closed (1 to MAX_RUN or more) and the time since that last one (TURN_GAPS_S); and the pairs.
    """
    of = category(bouts["kind"]) == name
    block = ((of != of.shift()) | (bouts["stream"] != bouts["stream"].shift())).cumsum()
    length = of.groupby(block).cumcount() + 1
    last = pd.DataFrame({"t": bouts["t"].where(of), "run": length.where(of)}).groupby(bouts["stream"]).shift(1).groupby(bouts["stream"]).ffill()
    keep = last["t"].notna() & (bouts["t"] >= SETTLED_S)
    gap = pd.cut((bouts["t"] - last["t"])[keep], TURN_GAPS_S, right=False)
    run = np.minimum(last["run"][keep], MAX_RUN).astype(int).rename(f"run of {name} (last: {MAX_RUN} or more)")
    grouped = of[keep].astype(float).groupby([gap, run], observed=False)
    return pd.concat({"share": grouped.mean().unstack(), "pairs": grouped.size().unstack()}, axis=1)


def since_last(bouts: pd.DataFrame, name: str) -> pd.Series:
    """Time since the stream's last earlier bout of the category name (NaN where there is none)."""
    last = bouts["t"].where(category(bouts["kind"]) == name)
    return bouts["t"] - last.groupby(bouts["stream"]).shift(1).groupby(bouts["stream"]).ffill()


def other_intervals(bouts: pd.DataFrame, name: str) -> pd.DataFrame:
    """Mean interval (log, centered per trial) after an other bout, by the time since the last bout of name before it."""
    rows = intervals(bouts.assign(since=since_last(bouts, name)))
    rows = rows[rows["prev_kind"] == "other"]
    gap = pd.cut(rows["since"], TURN_GAPS_S, right=False).astype(str).where(rows["since"].notna(), "none before")
    return rows["y"].groupby(gap).agg(["mean", "size"]).rename(columns={"size": "intervals"})


def window_counts(bouts: pd.DataFrame, duration_s: float) -> pd.DataFrame:
    """Bouts of each kind per stream and window of WINDOW_S from SETTLED_S (whole windows only), empty windows included."""
    n_windows = int((duration_s - SETTLED_S) // WINDOW_S)
    window = ((bouts["t"] - SETTLED_S) // WINDOW_S).astype(int)
    keep = (bouts["t"] >= SETTLED_S) & (window < n_windows)
    counts = pd.crosstab([bouts["stream"][keep], window[keep]], bouts["kind"][keep])
    full = pd.MultiIndex.from_product([bouts["stream"].unique(), range(n_windows)], names=counts.index.names)
    return counts.reindex(full, fill_value=0)


def local_mix(bouts: pd.DataFrame, duration_s: float) -> pd.DataFrame:
    """
    Each kind's share above its trial's (percentage points) in windows by their bouts above the trial's mean per
    window (EXCESS_BINS), and the bouts in them.
    """
    counts = window_counts(bouts, duration_s)
    n = counts.sum(axis=1)
    stream = counts.index.get_level_values(0)
    trial_share = counts.groupby(stream).transform("sum").div(n.groupby(stream).transform("sum"), axis=0)
    excess = pd.cut(n - n.groupby(stream).transform("mean"), EXCESS_BINS)
    above = (counts - trial_share.mul(n, axis=0)).groupby(excess, observed=False).sum()
    table = 100 * above.div(n.groupby(excess, observed=False).sum(), axis=0)
    return table.assign(bouts=n.groupby(excess, observed=False).sum())


def type_correlations(bouts: pd.DataFrame, duration_s: float) -> pd.DataFrame:
    """Correlation within trial of the counts of two categories (other included) in windows of WINDOW_S, the second lag windows later."""
    kinds = window_counts(bouts, duration_s)
    counts = kinds.T.groupby(category(kinds.columns.to_series()).fillna("other").to_numpy()).sum().T
    centered = counts - counts.groupby(level=0).transform("mean")
    names = list(counts.columns)
    rows = {}
    for i, a in enumerate(names):
        for b in names[i:]:
            later = lambda lag: centered[b].groupby(level=0).shift(-lag)
            rows[f"{a} / {b}"] = [centered[a].corr(later(lag)) for lag in range(MAX_WINDOW_LAG + 1)]
    return pd.DataFrame(rows, index=[f"{lag * WINDOW_S:g} s" for lag in range(MAX_WINDOW_LAG + 1)]).T


def side_chains(bouts: pd.DataFrame) -> pd.DataFrame:
    """P(a turn after SETTLED_S is to the side of the turn before it in the trial, whatever their types), by the time between them (TURN_GAPS_S)."""
    turns = bouts[bouts["kind"].str.endswith(("ipsi", "contra"))].assign(side=lambda b: b["kind"].str.endswith("ipsi"))
    before = turns.groupby("stream")[["t", "side"]].shift(1)
    keep = before["t"].notna() & (turns["t"] >= SETTLED_S)
    same = (turns["side"] == before["side"])[keep]
    gap = pd.cut(turns["t"][keep] - before["t"][keep], TURN_GAPS_S, right=False)
    return same.groupby(gap, observed=False).agg(["mean", "size"]).rename(columns={"mean": "same side", "size": "pairs"})


def simulated(dataset: PointProcessDataset, experiment: str, rung_dir: Path) -> PointProcessDataset:
    """dataset's design simulated from the fitted rung of experiment in rung_dir (<models>/<rung folder>)."""
    index, models = int(rung_dir.name[:2]), get_model_config()[experiment]["models"]
    model = models[index]
    if rung_folder(index, model) != rung_dir.name:
        raise SystemExit(f"{rung_dir.name} is not rung {index} of {experiment} any more ({rung_folder(index, model)}): refit or pick another")
    model.set_params(load_fitted_params(rung_dir.parent, model.name))
    return model.simulate_dataset(dataset, np.random.default_rng(0))


def main(experiment: str, data_root: Path, out: Path, simulate: Optional[Path] = None) -> None:
    dataset = control_dataset(data_root, get_model_config()[experiment])
    rng = np.random.default_rng(0)
    bouts = bout_table(dataset)
    sets = {"observed": bouts, "shuffled": shuffled_kinds(bouts, rng)}
    if simulate is not None:
        sets["simulated"] = bout_table(simulated(dataset, experiment, simulate))
    rows = {key: intervals(b) for key, b in sets.items()}
    rows["shuffled"] = shuffled(rows["observed"], rng)  # for the intervals: their order shuffled, not the kinds

    def show(title: str, statistic: Callable[[pd.DataFrame], pd.DataFrame], of: Dict[str, pd.DataFrame], keys: Optional[List[str]] = None) -> None:
        print(f"\n{title}")
        print(pd.concat({key: pd.DataFrame(statistic(of[key])) for key in keys or of}, axis=1).round(3).to_string())

    names = category(bouts["kind"]).dropna().unique()
    print(f"{len(rows['observed']):,} intervals starting after {SETTLED_S} s in {rows['observed']['stream'].nunique():,} trials"
          + (f"; simulated from {simulate.name}" if simulate else ""))
    show("Interval (log, centered per trial) regressed on the two before it (y1, y2) and the kinds of the bouts around it (vs other):",
         lambda r: regressions(r)[0], rows)
    show("Kind of a bout given the kind of the one before:", kind_runs, sets)
    if bouts["kind"].str.endswith(("ipsi", "contra")).any():
        show("P(a turn is to the side of the turn before it), by the time between them:", side_chains, sets)
    for name in names:
        show(f"Share of {name} among the bouts after its last one (all bouts after {SETTLED_S} s: "
             f"{(category(bouts.loc[bouts['t'] >= SETTLED_S, 'kind']) == name).mean():.3f}), by the run that one closed and the time since:",
             lambda b: after_runs(b, name)["share"], sets, [k for k in sets if k != "shuffled"])
        show(f"Interval (log, centered per trial) after an other bout, by the time since the last {name}:", lambda b: other_intervals(b, name), sets)
    show(f"Each kind's share above its trial's (percentage points), in windows of {WINDOW_S:g} s by their bouts above the trial's mean:",
         lambda b: local_mix(b, dataset.duration_s), sets)
    show(f"Correlation within trial of the categories' counts in windows of {WINDOW_S:g} s, the second that much later:",
         lambda b: type_correlations(b, dataset.duration_s), sets)
    show("Mean interval after a run of k short intervals:", after_short_runs, rows)
    show("Slope of the interval on the one two before, by the interval between them:", after_long_gap, rows)

    null = np.array([acf(shuffled(rows["observed"], rng)) for _ in range(5)])
    lags, centers = np.arange(1, MAX_LAG + 1), (TIME_BINS_S[:-1] + TIME_BINS_S[1:]) / 2
    styles = {"observed": dict(color="C0"), "shuffled": dict(color="0.6"), "simulated": dict(color="C3")}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    axes[0].fill_between(lags, null.min(axis=0), null.max(axis=0), color="0.8", label="shuffled within trial")
    for key, r in rows.items():
        label = "shuffled within trial" if key == "shuffled" else key
        if key != "shuffled":
            axes[0].plot(lags, acf(r), "o-", label=label, **styles[key])
        axes[1].plot(centers, acf_by_time(r), "o-", label=label, **styles[key])
        runs = after_short_runs(r)
        axes[2].plot(runs.index, runs.to_numpy(), "o-", label=label, **styles[key])
    axes[0].set(xlabel="Lag (intervals)", ylabel="Autocorrelation", title="By lag")
    axes[1].set(xlabel="Time between the intervals' starts (s)", ylabel="Correlation", title="By time")
    axes[2].set(xlabel=f"Short intervals just before (last: {MAX_RUN} or more)", ylabel="Mean interval (log, centered)", title="After a run of short intervals")
    for ax in axes[:2]:
        ax.axhline(0, color="k", lw=0.5)
    for ax in axes:
        ax.legend()
    fig.suptitle(f"{experiment}: what makes successive intervals alike")
    fig.savefig(out, dpi=150)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment of model_config of every bout, e.g. phototaxis_bouts, prey_capture_bouts, omr_lateral_types.")
    parser.add_argument("-d", "--data-root", type=Path, required=True, help="Folder of bouts_all.csv, valid_trials_all.csv and qc_all.csv.")
    parser.add_argument("--simulate", type=Path, help="A rung folder of a fit of the experiment (<models>/<rung folder>): its bouts simulated alongside.")
    parser.add_argument("-o", "--out", type=Path, default=Path("interval_memory.png"))
    args = parser.parse_args()
    main(args.experiment, args.data_root, args.out, args.simulate)
