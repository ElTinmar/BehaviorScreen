"""Arm surface grids: a sided model's arms are drawn side by side, with their fish and side calibration."""
import matplotlib
import numpy as np

matplotlib.use("Agg")

from BehaviorScreen.point_process.tests.conftest import make_scaffold_dataset
from BehaviorScreen.screen.control_models.model_config import flat, sided_models
from BehaviorScreen.screen.line_tests.tier1_config import PinnedArchitecture
from BehaviorScreen.screen.line_tests.tier1_omnibus import plot_sided_arm_surface_grid


def test_sided_grid_has_both_sides_and_their_calibration_per_arm() -> None:
    rng = np.random.default_rng(0)
    control = sided_models(flat, flat)[2]  # a fish gain with a side preference, no bout history
    control.set_params(np.array(control.initial_guesses, float))
    datasets = [control.simulate_dataset(make_scaffold_dataset(n, 4, 6.0), rng) for n in (12, 9)]
    architecture = PinnedArchitecture(control.fit(datasets[0]))
    models = [architecture().fit(ds) for ds in datasets]
    fig = plot_sided_arm_surface_grid(*datasets, *models, title="L1 / okr")
    titles = [ax.get_title(loc="left") or ax.get_title() for ax in fig.axes]
    assert [t for t in titles if ": " in t] == ["Reference (12 fish): ipsi", "Reference (12 fish): contra", "Test (9 fish): ipsi", "Test (9 fish): contra"]
    assert titles.count("Side calibration by time") == titles.count("Side calibration by trial") == 2


def test_the_predictive_range_holds_data_simulated_from_the_model() -> None:
    from BehaviorScreen.screen.line_tests.tier1_omnibus import count_bins, count_shares, fish_rates, predictive
    model = sided_models(flat, flat)[2]
    model.set_params(np.array(model.initial_guesses, float))
    data = model.simulate_dataset(make_scaffold_dataset(30, 6, 6.0), np.random.default_rng(1))
    model.fit_result = object()
    pred = predictive(model, data, count_bins(data), sides=[None])
    inside = lambda value, band: np.mean((band[0] <= value) & (value <= band[1]))
    assert inside(np.sort(fish_rates(data)), pred["fish"]) > 0.8 and inside(count_shares(data, *pred["bins"]), pred["counts"]) > 0.8
    assert inside(np.mean(data.time_trial_histogram_hz, axis=1), pred[None]["trial"]) > 0.6


def test_a_cell_summary_gives_the_test_and_each_parameter() -> None:
    import pandas as pd
    from BehaviorScreen.screen.line_tests.tier1_omnibus import cell_summary
    params = pd.DataFrame({"parameter": ["H", "D"], "value_reference": [1.6, 0.8], "value_test": [0.001, 0.9],
                           "se_reference": [0.3, 0.1], "se_test": [np.nan, 0.12], "delta": [-3.0, 0.4]})
    text = cell_summary(pd.Series({"p_value": 0.002, "q_value": 0.013, "significant": True}), params,
                        pd.DataFrame({"parameter": ["H", "D"], "significant": [True, False]}))
    assert text.startswith("p = 0.002, q = 0.013 (significant)")
    assert "escape (H *): 1.6 ± 0.3 → 0.001, Δ = -3.00 SD" in text and "direction (D): 0.8 ± 0.1 → 0.9 ± 0.12" in text


def test_count_bins_widen_for_busy_behaviors() -> None:
    from types import SimpleNamespace
    from BehaviorScreen.screen.line_tests.tier1_omnibus import count_bins, count_labels, count_shares
    busy = SimpleNamespace(stream_event_counts=np.arange(60))
    width, k = count_bins(busy)
    assert width == 6 and k == 10 and count_labels(width, k)[:3] == ["0", "1–6", "7–12"] and count_labels(width, k)[-1] == "55+"
    assert count_shares(busy, width, k)[:2].tolist() == [1 / 60, 6 / 60] and count_labels(1, 4) == ["0", "1", "2", "3", "4+"]
    assert np.isclose(count_shares(busy, width, k).sum(), 1) and count_bins(SimpleNamespace(stream_event_counts=np.array([0, 1, 3])))[0] == 1


def test_intervals_run_from_the_previous_bout_of_any_kind() -> None:
    from BehaviorScreen.point_process.tests.conftest import reference_dataset
    from BehaviorScreen.screen.line_tests.tier1_omnibus import bout_intervals, interval_edges, interval_shares
    data = reference_dataset(num_fish=4, num_trials=2, duration_s=6.0)
    intervals = bout_intervals(data)
    assert intervals.min() >= 0.075 and len(intervals) <= len(data.event_times)  # the fixture's refractory gap, measured from any bout
    edges = interval_edges(data)
    assert edges[0] < intervals.min() and np.isclose(interval_shares(data, edges).sum(), 1)


def test_a_fish_fano_factor_is_its_count_variance_over_mean_across_trials() -> None:
    from BehaviorScreen.point_process.gof import fish_fano_factors
    from BehaviorScreen.point_process.tests.conftest import make_scaffold_dataset
    from dataclasses import replace
    scaffold = make_scaffold_dataset(3, 4, 6.0)  # fish 0: 0, 2, 0, 2 events; fish 1: 1 each trial; fish 2: none
    trials, fish = np.array([1, 1, 3, 3, 0, 1, 2, 3]), np.array([0, 0, 0, 0, 1, 1, 1, 1])
    data = replace(scaffold, event_times=np.linspace(0.1, 5, 8), event_trials_idx=trials, event_fish_idx=fish)
    assert np.allclose(fish_fano_factors(data), [0.0, 4 / 3])
