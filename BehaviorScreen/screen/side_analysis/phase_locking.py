"""
Whether the bouts of an experiment with an oscillating stimulus (prey moving back and forth) follow its cycle:
every bout of the whole cycles from SETTLED_S on (past the onset response; whole, or the phases would not be
equally covered) folded on the stimulus period, by kind as in
onset_bout_types (e.g. JT ipsi, JT contra, RT ipsi, RT contra, other). Per kind, its rate over the cycle
relative to its mean, the modulation depth (first and second harmonics: the prey passes each place twice per
cycle) and its p against a uniform phase; per sided category, its ipsi fraction over the cycle.

    python -m BehaviorScreen.screen.side_analysis.phase_locking prey_capture_bouts -d <data root> -o phase_locking.png
"""
import argparse
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from BehaviorScreen.screen.control_models.model_config import PREY_STIM_FREQ, get_model_config
from BehaviorScreen.screen.side_analysis.expected_counts import control_dataset
from BehaviorScreen.screen.side_analysis.onset_bout_types import COLORS, bout_times

SETTLED_S, N_BINS = 2.0, 24
PERIOD_S = 1.0 / PREY_STIM_FREQ


def phases(times: Dict[str, np.ndarray], duration_s: float) -> Dict[str, np.ndarray]:
    """Each kind's bouts in the whole stimulus cycles from SETTLED_S to duration_s, as their phase in the cycle (0 to 1)."""
    start, stop = np.ceil(SETTLED_S / PERIOD_S) * PERIOD_S, np.floor(duration_s / PERIOD_S) * PERIOD_S
    return {kind: (t[(t >= start) & (t < stop)] / PERIOD_S) % 1.0 for kind, t in times.items()}


def modulation(phase: np.ndarray) -> pd.Series:
    """Depth of the first and second harmonics (amplitude over the mean rate) and the p of both together against a uniform phase."""
    n = len(phase)
    z = [np.exp(2j * np.pi * h * phase).sum() for h in (1, 2)]
    statistic = sum(2 * abs(c) ** 2 / n for c in z)  # Rayleigh-type, chi2 with 4 degrees of freedom
    return pd.Series({"bouts": n, "depth 1st": 2 * abs(z[0]) / n, "depth 2nd": 2 * abs(z[1]) / n,
                      "peak phase 1st": (np.angle(z[0]) / (2 * np.pi)) % 1.0, "p": stats.chi2.sf(statistic, 4)})


def main(experiment: str, data_root: Path, out: Path) -> None:
    dataset = control_dataset(data_root, get_model_config()[experiment])
    times = phases(bout_times(dataset), dataset.duration_s)
    print(f"Stimulus period {PERIOD_S:.3f} s; bouts of its whole cycles from {SETTLED_S} s on, folded on it.\n")
    print(pd.DataFrame({kind: modulation(p) for kind, p in times.items()}).T.round(4).to_string())

    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    counts = {kind: np.histogram(p, edges)[0] for kind, p in times.items()}
    categories = sorted({kind.rsplit(" ", 1)[0] for kind in times if kind.endswith(" ipsi")})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    kinds = list(dict.fromkeys(kind.rsplit(" ", 1)[0] for kind in times))
    for kind, n in counts.items():
        color = COLORS.get(kind, f"C{kinds.index(kind.rsplit(' ', 1)[0]) + 1}")
        axes[0].plot(centers * PERIOD_S, n / n.mean(), color=color, ls="--" if kind.endswith(" contra") else "-", label=kind)
    for i, category in enumerate(categories):
        ipsi, contra = counts[f"{category} ipsi"], counts[f"{category} contra"]
        fraction = ipsi / np.maximum(ipsi + contra, 1)
        se = np.sqrt(fraction * (1 - fraction) / np.maximum(ipsi + contra, 1))
        color = f"C{kinds.index(category) + 1}"
        axes[1].plot(centers * PERIOD_S, fraction, color=color, label=category)
        axes[1].fill_between(centers * PERIOD_S, fraction - 2 * se, fraction + 2 * se, color=color, alpha=0.2, lw=0)
    axes[0].axhline(1.0, color="black", ls=":", lw=1)
    axes[0].set(xlabel="Time in the stimulus cycle (s)", ylabel="Rate / its mean", title="Rate over the cycle")
    axes[1].set(xlabel="Time in the stimulus cycle (s)", ylabel="ipsi fraction (±2 SE)", title="Side over the cycle")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{experiment}: bouts from {SETTLED_S:g} s on, folded on the stimulus period ({PERIOD_S:.2f} s)")
    fig.savefig(out, dpi=150)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", help="An experiment of model_config with the oscillating prey, e.g. prey_capture_bouts.")
    parser.add_argument("-d", "--data-root", type=Path, required=True, help="Folder of bouts_all.csv, valid_trials_all.csv and qc_all.csv.")
    parser.add_argument("-o", "--out", type=Path, default=Path("phase_locking.png"))
    args = parser.parse_args()
    main(args.experiment, args.data_root, args.out)
