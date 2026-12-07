"""
One Tier 1 hit, vehicle against ronidazole: the response over time in the trial (mean over trials and fish; data solid,
the arm's Tier 1 model dashed), ipsi and contra apart for a sided model; and each free amplitude per arm with its 95%
fish-bootstrap interval (each arm's fish resampled and refitted, as arm_absolute). The models are the contrast's Tier 1
fits of VARIANT.

Everything drawn is saved next to the figure (<output>_cache.json) and reused while the event tables, the control fit
and N_BOOT are the same: a run that only changes the plot reads no data and fits nothing.

python hit_showcase.py <line folder> <behavior> <output.svg> [--rebin N] [--max-time S] [--rung R]
e.g.   python hit_showcase.py opn4b phototaxis opn4b_phototaxis.svg --rebin 20
       python hit_showcase.py <line> prey_capture_ipsi prey.svg --max-time 10
       python hit_showcase.py opn4b phototaxis opn4b_rung3.svg --rung 3   (that rung of the ladder, not VARIANT's)
"""

import argparse
import json
import zlib
from pathlib import Path
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from BehaviorScreen.jobs import this_machine
from BehaviorScreen.point_process.parallel import limit_workers
from BehaviorScreen.point_process.point_process import PointProcess
from BehaviorScreen.point_process.sided_process import SIDE_NAMES, sided_base
from BehaviorScreen.screen.control_models.model_config import EVENT_TABLES, get_model_config
from BehaviorScreen.screen.control_models.tasks import load_fit_records
from BehaviorScreen.screen.line_names import line_name
from BehaviorScreen.screen.line_tests.arm_absolute import bootstrap_arm
from BehaviorScreen.screen.line_tests.dataset_utils import Arms, ntr_contrast
from BehaviorScreen.screen.line_tests.screen_setup import EVENTS_CSV
from BehaviorScreen.screen.line_tests.tier1_config import MAP_COLUMNS, PinnedArchitecture, tier1_behaviors
from BehaviorScreen.screen.line_tests.tier1_omnibus import (
    PARAMETER_LABELS, _weighted_marginals, display_surfaces, plain_log_ticks, rate_label,
)
from BehaviorScreen.screen.loader import BehavioralDataLoader
from BehaviorScreen.screen.paths import CONTROL_FITS, data_root, line_tests_dir

VARIANT = "best-poisson"  # the Tier 1 map the hits come from
N_BOOT = 200
N_WORKERS = 4  # bootstrap processes where machines.yaml gives this machine no workers (each holds an arm)
COLORS = {"vehicle": "#4d4d4d", "ronidazole": "#b2182b"}
UNIT_IN, TIME_UNITS, HEIGHT_IN = 1.5, 2.5, 4.5  # width of an estimate panel, of a time course in those, the height (inches, printed at 100%)
plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 16, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 14, "figure.titlesize": 20, "svg.fonttype": "none"})
UNITS = {"B": "Hz", "A": "Hz at onset", "A_peak": "turns per trial", "H": "per s", "D": "ipsi / contra"}  # estimate axes
SHORT_ARMS = {"vehicle": "veh.", "ronidazole": "RON"}


def tables(events: str) -> list:
    root = data_root(None)
    return [root / EVENTS_CSV[events], root / "valid_trials_all.csv", root / "qc_all.csv"]


def behavior_config(behavior: str, rung: Optional[int]) -> dict:
    """The behavior's Tier 1 model of VARIANT, or the given rung of its ladder pinned to its control fit as Tier 1 pins."""
    if rung is None:
        return tier1_behaviors(CONTROL_FITS, VARIANT)[behavior]
    config = get_model_config()[behavior]
    model = config["models"][rung]
    model.set_params(np.asarray(load_fit_records(CONTROL_FITS / behavior / "models")[model.name]["params"], dtype=float))
    return {"events": config["events"], "dataset": config["dataset"], "architecture": PinnedArchitecture(model)}


def cache_key(line: str, behavior: str, config: dict) -> dict:
    """What the cache rests on, known without reading the data: the cell, the tables' size and date, the control fit, N_BOOT."""
    return {"line": line, "behavior": behavior, "model": config["architecture"].fitted.name, "n_boot": N_BOOT,
            "control": [float(v) for v in config["architecture"].fitted.params_],
            "tables": {str(path): [path.stat().st_size, path.stat().st_mtime] for path in tables(config["events"])}}


def compute(line: str, behavior: str, config: dict) -> dict:
    """The cell's arms, from its event table only, fitted and summarized."""
    events = config["events"]
    loader = BehavioralDataLoader(*tables(events)[:1], tables(events)[1:2], tables(events)[2:], **EVENT_TABLES[events])
    arms = Arms({events: loader}, {behavior: events}, {behavior: config["dataset"]}, {behavior: config["architecture"]}, [ntr_contrast(line)])
    arms.refit_store = line_tests_dir(VARIANT) / "control_refits"
    return summarize(arms.models(line, behavior), arms.datasets(line, behavior), arms.process_factory(line, behavior), f"{line}/{behavior}")


def summarize(models: tuple, datasets: tuple, factory: Callable[[], PointProcess], seed: str) -> dict:
    """Each arm's time courses (dataset bins) and bootstrapped estimates, as the figure needs them (JSON-ready)."""
    sides = list(SIDE_NAMES) if sided_base(models[0]) is not None else [None]
    summary = {"model": models[0].name, "rate_label": rate_label(models[0]), "sides": [SIDE_NAMES.get(s, "") for s in sides], "arms": {}}
    for name, model, dataset in zip(COLORS, models, datasets):
        courses = {}
        for side in sides:
            edges, data, expected = display_surfaces(model, dataset, **({} if side is None else {"side": side}))
            courses[SIDE_NAMES.get(side, "")] = {"data": _weighted_marginals(data, dataset)[0].tolist(),
                                                  "model": _weighted_marginals(expected, dataset)[0].tolist()}
        estimates = bootstrap_arm(factory, model, dataset, N_BOOT, zlib.crc32(f"{seed}/{name}".encode()), desc=name)
        summary["arms"][name] = {"n_fish": int(dataset.num_fish), "edges": edges.tolist(), "courses": courses,
                                 "estimates": estimates.to_dict("records")}
    return summary


def plot_time_courses(axes: list, summary: dict, rebin: int, max_time: Optional[float]) -> None:
    """Per side, each arm's rate in bins of rebin dataset bins up to max_time; one y range for all."""
    for ax, side in zip(axes, summary["sides"]):
        for name, arm in summary["arms"].items():
            edges = np.asarray(arm["edges"])
            n = (len(edges) - 1) // rebin * rebin
            merge = lambda rate: np.nanmean(np.asarray(rate, dtype=float)[:n].reshape(-1, rebin), axis=1)
            t = merge((edges[:-1] + edges[1:]) / 2)
            shown = t <= (max_time or np.inf)
            course = arm["courses"][side]
            ax.plot(t[shown], merge(course["data"])[shown], color=COLORS[name], lw=1.8, label=f"{name} ({arm['n_fish']} fish)")
            ax.plot(t[shown], merge(course["model"])[shown], color=COLORS[name], lw=2.2, ls="--")
        ax.set(xlim=(0, max_time or t[-1]), xlabel="Time in trial (s)", title=side)
    top = max(line.get_ydata().max() for ax in axes for line in ax.get_lines())
    for ax in axes:
        ax.set_ylim(0, 1.05 * top)
    axes[0].set_ylabel(summary["rate_label"])
    axes[0].plot([], [], color="black", lw=2.2, ls="--", label="model")


def plot_estimates(axes: list, summary: dict) -> None:
    """Per free parameter: each arm's estimate and 95% bootstrap interval (hollow: on a bound of its parameter)."""
    estimates = {name: pd.DataFrame(arm["estimates"]).set_index("parameter") for name, arm in summary["arms"].items()}
    for ax, parameter in zip(axes, estimates["vehicle"].index):
        rows = {name: table.loc[parameter] for name, table in estimates.items()}
        for x, (name, row) in enumerate(rows.items()):
            ax.errorbar(x, row["value"], yerr=[[row["value"] - row["ci_lo"]], [row["ci_hi"] - row["value"]]], fmt="o",
                        color=COLORS[name], mfc="white" if row["at_bound"] else COLORS[name], ms=10, capsize=5, lw=2)
        if all(row[["value", "ci_lo", "ci_hi"]].gt(0).all() for row in rows.values()):
            ax.set_yscale("log")
            plain_log_ticks(ax.yaxis)
        ax.set(xlim=(-0.6, 1.6), title=PARAMETER_LABELS.get(parameter, parameter), ylabel=UNITS.get(parameter, parameter))
        ax.set_xticks([0, 1], [SHORT_ARMS[name] for name in rows])


def figure(title: str, summary: dict, rebin: int, max_time: Optional[float]) -> plt.Figure:
    """The time courses on the left, the estimates on the right, the legend below."""
    n_sides, n_parameters = len(summary["sides"]), len(summary["arms"]["vehicle"]["estimates"])
    fig = plt.figure(figsize=(UNIT_IN * (TIME_UNITS * n_sides + n_parameters) + 0.5, HEIGHT_IN), layout="constrained")
    grid = fig.add_gridspec(1, n_sides + n_parameters, width_ratios=[TIME_UNITS] * n_sides + [1] * n_parameters)
    time_axes = [fig.add_subplot(grid[0, i]) for i in range(n_sides)]
    plot_time_courses(time_axes, summary, rebin, max_time)
    plot_estimates([fig.add_subplot(grid[0, n_sides + i]) for i in range(n_parameters)], summary)
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.legend(*time_axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    return fig


def main(line: str, behavior: str, output: Path, rebin: int, max_time: Optional[float], rung: Optional[int]) -> None:
    config = behavior_config(behavior, rung)
    print(f"Model: {config['architecture'].fitted.name}")
    cache, key = output.with_name(f"{output.stem}_cache.json"), cache_key(line, behavior, config)
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    if saved.get("key") == key:
        summary = saved["summary"]
        print(f"From {cache}")
    else:
        limit_workers(this_machine().workers or N_WORKERS)
        summary = compute(line, behavior, config)
        cache.write_text(json.dumps({"key": key, "summary": summary}))
    fig = figure(f"{line_name(line)} · {MAP_COLUMNS.get(behavior, behavior)}", summary, rebin, max_time)
    fig.savefig(output, bbox_inches="tight")
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One Tier 1 hit: time course and amplitudes, vehicle against ronidazole.")
    parser.add_argument("line")
    parser.add_argument("behavior")
    parser.add_argument("output", type=Path)
    parser.add_argument("--rebin", type=int, default=4, help="Dataset bins merged per time-course bin (default 4).")
    parser.add_argument("--max-time", type=float, help="End of the time courses (s; default: the whole trial).")
    parser.add_argument("--rung", type=int, help=f"Rung of the behavior's ladder to use (default: the {VARIANT} model).")
    args = parser.parse_args()
    main(args.line, args.behavior, args.output, args.rebin, args.max_time, args.rung)
