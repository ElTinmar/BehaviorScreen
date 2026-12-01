from pathlib import Path

import pandas as pd
import pytest

from BehaviorScreen.point_process.poisson_process import PoissonProcess, RateKernelFactory
from BehaviorScreen.point_process.tests.conftest import reference_dataset
from BehaviorScreen.screen.control_models import tasks


def test_a_refitted_rung_whose_check_fails_keeps_no_dashboard_of_an_earlier_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = PoissonProcess(RateKernelFactory.homogeneous_poisson())
    out_dir = tmp_path / "flat" / "models" / tasks.rung_folder(0, model)
    out_dir.mkdir(parents=True)
    for name in ("diagnose.png", "parametric_gof_summary.csv", "parametric_gof_replicates.csv"):
        (out_dir / name).write_text("earlier fit")
    monkeypatch.setattr(tasks, "plot_rung", lambda *args, **kwargs: None)
    monkeypatch.setattr(tasks, "save_best_model", lambda *args: None)
    monkeypatch.setattr(tasks.ModelPlotter, "plot_model_fits", lambda **kwargs: (None, None))
    monkeypatch.setattr(tasks, "save_fig", lambda *args: None)
    monkeypatch.setattr(PoissonProcess, "bootstrap", lambda *args, **kwargs: pd.DataFrame())
    tasks.run_fit_task("flat", {"models": [model]}, reference_dataset(num_fish=4, num_trials=2), tmp_path, n_jobs=1)
    assert not list(out_dir.glob("diagnose.png")) and not list(out_dir.glob("parametric_gof_*.csv"))
