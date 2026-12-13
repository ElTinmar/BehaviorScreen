"""
A rung's goodness of fit with its other bouts simulated with the events (competing.py) instead of kept from the
data, next to its saved one: <rung>/parametric_gof_summary_competing.csv, its replicates in gof_replicates_competing/
(resumed if interrupted), the other bouts' model in other_bouts/ (plot_competing). Submitted as one job (Slurm or here, as
BehaviorScreen/machines.yaml says), with the resources of the experiment's fits (fit-controls):

    python -m BehaviorScreen.screen.side_analysis.gof_competing control_fits/phototaxis/models/05_... [-n 100] [--local]
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy.optimize import OptimizeResult

from BehaviorScreen.jobs import Jobs, add_local_argument
from BehaviorScreen.point_process.competing import CompetingBouts
from BehaviorScreen.point_process.io import save_csv
from BehaviorScreen.screen.control_models.submit import HEAVY, LIGHT, MEMORY
from BehaviorScreen.screen.control_models.tasks import plot_competing
from BehaviorScreen.screen.side_analysis.expected_counts import control_dataset, load_rung


def main(data_root: Path, rung_dir: Path, n_boot: int, n_jobs: int) -> None:
    config, model = load_rung(rung_dir)
    if not model.uses_history:
        raise ValueError(f"{rung_dir.name} has no bout history: its simulation has no other bouts to draw")
    dataset = control_dataset(data_root, config)
    model.fit_result = OptimizeResult(x=model.params_, fun=model.nll(list(model.params_), dataset), success=True)
    model.competing = CompetingBouts.fit(dataset)
    plot_competing(dataset, model.competing, rung_dir / "other_bouts")
    gof = model.parametric_gof_bootstrap(dataset, n_boot=n_boot, n_jobs=n_jobs, store=rung_dir / "gof_replicates_competing")
    save_csv(gof["summary"], rung_dir, "parametric_gof_summary_competing")
    saved = pd.read_csv(rung_dir / "parametric_gof_summary.csv").set_index("statistic")
    table = gof["summary"].set_index("statistic")[["observed", "bootstrap_median", "p_value"]].join(
        saved[["bootstrap_median", "p_value"]], rsuffix=" (bouts kept)")
    names = {"bootstrap_median": "simulated", "p_value": "p"}
    print(table.rename(columns={**names, **{f"{k} (bouts kept)": f"{v} (bouts kept)" for k, v in names.items()}}).round(4).to_string())


def submit(rung_dir: Path, n_boot: int, local: bool) -> None:
    """One job running main on rung_dir, with the GPUs, cores and memory fit-controls gives its experiment."""
    experiment = rung_dir.parent.parent.name
    gpus = 4 if experiment in HEAVY else 1 if experiment in LIGHT else 2
    jobs = Jobs(local)
    jobs.submit(["python", "-m", "BehaviorScreen.screen.side_analysis.gof_competing", str(rung_dir.resolve()), "-n", str(n_boot), "--run",
                 "--data-root", str(jobs.data_root), "--n-jobs", str(jobs.workers(18 * gpus))],
                f"gof_competing_{experiment}_{rung_dir.name[:2]}",
                ["--constraint=gpu", f"--gres=gpu:a100:{gpus}", f"--cpus-per-task={18 * gpus}", f"--mem={MEMORY[gpus]}"], one_thread=True)
    jobs.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rung_dir", type=Path, help="The rung's folder: control_fits/<experiment>/models/<rung>_..., with parameters.csv.")
    parser.add_argument("-n", "--n-boot", type=int, default=100, help="Simulate-and-refit replicates.")
    add_local_argument(parser)
    parser.add_argument("--run", action="store_true", help=argparse.SUPPRESS)  # the job itself
    parser.add_argument("--data-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--n-jobs", type=int, default=-1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run:
        main(args.data_root, args.rung_dir, args.n_boot, args.n_jobs)
    else:
        submit(args.rung_dir, args.n_boot, args.local)
