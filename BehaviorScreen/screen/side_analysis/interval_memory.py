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

    python -m BehaviorScreen.screen.side_analysis.interval_memory phototaxis_bouts -d <data root> -o interval_memory.png
"""
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from BehaviorScreen.point_process.dataset import PointProcessDataset
from BehaviorScreen.point_process.sided_process import CONTRA, IPSI
from megabouts.utils import bouts_category_name_short
from BehaviorScreen.screen.control_models.model_config import get_model_config
from BehaviorScreen.screen.side_analysis.expected_counts import control_dataset

SETTLED_S, MAX_LAG, TIME_BINS_S, MAX_RUN = 2.0, 15, np.arange(0.0, 8.5, 0.5), 5
TURN_GAPS_S = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf]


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


def side_chains(bouts: pd.DataFrame) -> pd.DataFrame:
    """P(a turn after SETTLED_S is to the side of the turn before it in the trial, whatever their types), by the time between them (TURN_GAPS_S)."""
    turns = bouts[bouts["kind"].str.endswith(("ipsi", "contra"))].assign(side=lambda b: b["kind"].str.endswith("ipsi"))
    before = turns.groupby("stream")[["t", "side"]].shift(1)
    keep = before["t"].notna() & (turns["t"] >= SETTLED_S)
    same = (turns["side"] == before["side"])[keep]
    gap = pd.cut(turns["t"][keep] - before["t"][keep], TURN_GAPS_S, right=False)
    return same.groupby(gap, observed=False).agg(["mean", "size"]).rename(columns={"mean": "same side", "size": "pairs"})


def main(experiment: str, data_root: Path, out: Path) -> None:
    bouts = bout_table(control_dataset(data_root, get_model_config()[experiment]))
    rows = intervals(bouts)
    table, fitted = regressions(rows)
    rng = np.random.default_rng(0)
    null_rows = shuffled(rows, rng)
    null = np.array([acf(shuffled(rows, rng)) for _ in range(5)])
    lags = np.arange(1, MAX_LAG + 1)
    side_by_side = lambda f: pd.DataFrame({"observed": f(rows), "shuffled": f(null_rows)}).round(3).to_string()

    print(f"{len(rows):,} intervals starting after {SETTLED_S} s in {rows['stream'].nunique():,} trials")
    print("\nInterval (log, centered per trial) regressed on the two before it (y1, y2) and the kinds of the bouts around it (vs other):")
    print(table.to_string())
    print("Shuffled within trial:")
    print(regressions(null_rows)[0].to_string())
    null_bouts = shuffled_kinds(bouts, rng)
    print("\nKind of a bout given the kind of the one before, observed and with the kinds shuffled within trial:")
    print(pd.concat({"observed": kind_runs(bouts), "shuffled": kind_runs(null_bouts)}, axis=1).round(3).to_string())
    if bouts["kind"].str.endswith(("ipsi", "contra")).any():
        print("\nP(a turn is to the side of the turn before it), by the time between them:")
        observed = side_chains(bouts)
        print(observed.assign(shuffled=side_chains(null_bouts)["same side"]).round(3).to_string())
    for name in category(bouts["kind"]).dropna().unique():
        print(f"\nShare of {name} among the bouts after its last one (all bouts after {SETTLED_S} s: "
              f"{(category(bouts.loc[bouts['t'] >= SETTLED_S, 'kind']) == name).mean():.3f}), by the run that one closed and the time since:")
        print(after_runs(bouts, name).round(3).to_string())
    print("\nMean interval after a run of k short intervals:")
    print(side_by_side(after_short_runs))
    print("\nSlope of the interval on the one two before, by the interval between them:")
    print(side_by_side(after_long_gap))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    axes[0].plot(lags, acf(rows), "o-", label="observed")
    axes[0].plot(lags, acf(fitted, "resid"), "s-", label="residual of intervals + kinds")
    axes[0].fill_between(lags, null.min(axis=0), null.max(axis=0), color="0.8", label="shuffled within trial")
    axes[0].set(xlabel="Lag (intervals)", ylabel="Autocorrelation", title="By lag")
    centers = (TIME_BINS_S[:-1] + TIME_BINS_S[1:]) / 2
    axes[1].plot(centers, acf_by_time(rows), "o-", label="observed")
    axes[1].plot(centers, acf_by_time(null_rows), "o-", color="0.6", label="shuffled within trial")
    axes[1].set(xlabel="Time between the intervals' starts (s)", ylabel="Correlation", title="By time")
    runs = after_short_runs(rows)
    axes[2].plot(runs.index, runs.to_numpy(), "o-", label="observed")
    null_runs = after_short_runs(null_rows)
    axes[2].plot(null_runs.index, null_runs.to_numpy(), "o-", color="0.6", label="shuffled within trial")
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
    parser.add_argument("-o", "--out", type=Path, default=Path("interval_memory.png"))
    args = parser.parse_args()
    main(args.experiment, args.data_root, args.out)
