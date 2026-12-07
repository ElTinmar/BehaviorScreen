"""
Timeline of the ablation experiments: crossing, screening, ronidazole (or vehicle) overnight, recovery, behavior,
fixation in PFA overnight, confocal imaging. The
days in between (1-3 dpf) are left out with a break in the axis.

python ablation_timeline.py <output.svg>
"""

import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

DAYS = [{0: "Thu"}, {4: "Mon", 5: "Tue", 6: "Wed", 7: "Thu", 8: "Fri"}]  # dpf: weekday, per stretch of the broken axis
LIGHTS_H = (8, 22)  # lights on, off (h): nights shaded
TREATMENT_H = (5 + 18 / 24, 6 + 10 / 24)  # ronidazole or vehicle, from the evening of 5 dpf to the morning of 6 dpf (dpf)
LANES = {"Ronidazole": "#c0392b", "Vehicle (Danieau + DMSO)": "#7f8c8d"}  # both: NTR⁺ larvae
day = lambda dpf: dpf + sum(LIGHTS_H) / 48  # the middle of a day's light period (dpf)
night = lambda dpf: dpf + (LIGHTS_H[1] + 24 + LIGHTS_H[0]) / 48  # the middle of the night after it (dpf)
STEPS = {"Crossing": day(0), "Screening": day(4), "Ablation": night(5), "Recovery": day(6), "Behavior": day(7),
         "PFA": night(7), "Confocal": day(8)}  # label: where (dpf)
FIGSIZE = (19.3, 2.0)  # inches: about 386 x 64 mm printed with its labels (A0 poster, imported at 100%)
plt.rcParams.update({"svg.fonttype": "none", "font.size": 14})


def main(path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True, width_ratios=[len(days) for days in DAYS],
                             gridspec_kw={"wspace": 0.04})
    for ax, days in zip(axes, DAYS):
        start, stop = min(days), max(days) + 1
        for day in days:  # nights
            for low, high in ((day, day + LIGHTS_H[0] / 24), (day + LIGHTS_H[1] / 24, day + 1)):
                ax.axvspan(low, high, color="0.9", lw=0, zorder=0)
        for label, x in STEPS.items():
            if start <= x < stop:
                ax.text(x, 0.45, label, ha="center", va="bottom", fontweight="bold")
        ax.set(xlim=(start, stop), ylim=(-0.7, 0.85), yticks=[])
        ax.set_xticks([day + 0.5 for day in days], [f"{day} dpf\n{weekday}" for day, weekday in days.items()])
        ax.set_xticks(range(start, stop + 1), minor=True)
        ax.tick_params(axis="x", which="major", length=0)
        ax.tick_params(axis="x", which="minor", length=6)
        ax.spines[["top", "right", "left"]].set_visible(False)
    for lane, (label, color) in enumerate(LANES.items()):
        y = -lane * 0.45
        axes[1].add_patch(Rectangle((TREATMENT_H[0], y - 0.17), TREATMENT_H[1] - TREATMENT_H[0], 0.34, color=color, lw=0))
        axes[1].text(TREATMENT_H[0] - 0.05, y, label, ha="right", va="center", color=color)
    for ax, x in ((axes[0], 1), (axes[1], 0)):  # the break: // on the axis
        ax.plot([x], [0], transform=ax.transAxes, marker=[(-1, -2), (1, 2)], markersize=14, color="black", clip_on=False)
    fig.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
