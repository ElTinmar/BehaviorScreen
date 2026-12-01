from pathlib import Path

import numpy as np
import pytest

from BehaviorScreen.point_process.sided_process import IPSI, SideView, SidedPoissonProcess, SidedSurvivalProcess
from BehaviorScreen.point_process.poisson_process import RateKernelFactory
from BehaviorScreen.point_process.survival_process import SurvivalKernelFactory
from BehaviorScreen.point_process.tests.conftest import reference_dataset
from BehaviorScreen.screen.control_models.tasks import plot_sides


@pytest.mark.parametrize("model", [
    SidedPoissonProcess(RateKernelFactory.homogeneous_poisson(), RateKernelFactory.homogeneous_poisson()),
    SidedSurvivalProcess(SurvivalKernelFactory.constant_hazard()),
])
def test_both_sides_are_plotted(model, tmp_path: Path) -> None:
    model.set_params(np.array(model.initial_guesses, float))
    plot_sides(reference_dataset(num_fish=6, num_trials=3), model, tmp_path)
    assert {p.stem for p in tmp_path.glob("*.png")} >= {"histogram_surface_ipsi", "histogram_surface_contra"}


def test_an_escape_side_shows_the_first_escapes_that_fell_on_it() -> None:
    dataset = reference_dataset(num_fish=6, num_trials=3)
    view = SideView(SidedSurvivalProcess(SurvivalKernelFactory.constant_hazard()), IPSI, dataset)
    first = dataset.first_events()
    assert len(view.described(dataset).event_times) == np.sum(first.marks["laterality"] == IPSI) < len(first.event_times)
    assert np.all(view.described(dataset).marks["laterality"] == IPSI)
