"""
The Tier 1 map in Glass's delta (as tier1_map), restricted to the ablations (ronidazole against vehicle: the NTR lines
and WT, no mutants) and to the cells with enough fish to reach significance ('testable'); a line without such a cell is
left out, the others' other cells are drawn as not tested (and the legend's "too few fish" entry dropped). Glass's delta keeps the screen's scale: each column's SD of
control fish over every reference arm. Rows in the variant's map order, without its dendrogram or fish counts.
Sized for the A0 poster: FONT_PT text, CELL_MM cells, the legend under the color bar.

python tier1_map_ronidazole.py <line_tests variant folder, e.g. line_tests/best> <output.svg>
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import to_hex
from matplotlib.text import Text

from BehaviorScreen.screen.line_tests.fdr import ALPHA
from BehaviorScreen.screen.line_tests.tier1_config import MAP_COLUMNS
from BehaviorScreen.screen.line_tests.tier1_omnibus import EFFECT_LABEL, EFFECT_VMAX, MISSING, ROW_ORDER, plot_tier1_map, standardized_effects

FONT_PT, LABEL_PT = 14, 16  # printed sizes on the A0 poster (imported at 100%): every text, the color bar's label
CELL_MM = 8.0  # printed side of a map cell (the repo draws 0.32 in, 8.1 mm)
BOUND_PT, DOT_PT = 8, 6  # the cells' "0" (an arm at a bound) and post hoc dots, inside a cell
LEGEND_LABELS = {  # the legend's entries (repo label: poster label), under the color bar
    f"significant (q < {ALPHA:g})": f"significant\n(q < {ALPHA:g})",
    f"parameter significant (post hoc, adjusted p < {ALPHA:g})": "parameter\nsignificant\n(post hoc)",
    "no estimate": "no estimate",
    "an arm at a bound of its parameter (no standard error)": "arm at a\nbound",
}
plt.rcParams["svg.fonttype"] = "none"  # SVG text stays editable text
PROTOCOL_ORDER = [  # map columns in the protocol's order (protocol.py), as the stimulus heatmaps
    "prey_capture_ipsi", "prey_capture_convergent_saccade", "prey_capture_divergent_saccade", "phototaxis", "spont_dark",
    "dark_flash", "omr_lateral", "omr_forward", "spont_bright", "okr", "okr_conjugate_saccades", "looming",
    "looming_divergent_saccade", "after_looming",
]
LEFT_OUT = ("tbr1b", "pth2")  # lines not shown (screen_lines.csv folders; tbr1b: its failed run, tbr1b_run3 is kept)


def main(folder: Path, output: Path) -> None:
    read = lambda name: pd.read_csv(folder / f"{name}.csv", dtype={"line": str})
    tier1, params, posthoc = read("tier1_results"), read("tier1_parameters"), read("parameter_tests")
    effects = standardized_effects(params, tier1)
    kept = tier1[(tier1["family"] == "ntr") & (tier1["status"] == "ok") & (tier1["testable"] == True) & ~tier1["line"].isin(LEFT_OUT)]
    rows = [row for row in json.loads((folder / ROW_ORDER).read_text())["rows"] if row in set(kept["line"])]
    behaviors = [behavior for behavior in PROTOCOL_ORDER if behavior in set(kept["behavior"])]
    fig, _ = plot_tier1_map(effects[effects["line"].isin(rows)], kept.drop(columns=["n_fish_ref", "n_fish_test"]), behaviors, rows, vmax=EFFECT_VMAX, se_half_size=None,
                            colorbar_label=EFFECT_LABEL, column_labels=MAP_COLUMNS, posthoc=posthoc,
                            frame_label=f"significant (q < {ALPHA:g})")
    legend = fig.legends[0]  # rebuilt right of the color bar, in one column, without "too few fish" (left out here) and "not tested"
    entries = [(h, t.get_text()) for h, t in zip(legend.legend_handles, legend.get_texts()) if not t.get_text().startswith(("too few fish", "not tested"))]
    legend.remove()
    missing = [patch for patch in fig.axes[0].patches if to_hex(patch.get_facecolor()) == MISSING]
    if not missing:  # the repo lists "no estimate" whether or not a cell lacks one
        entries = [(h, label) for h, label in entries if label != "no estimate"]
    for patch in [*missing, *(h for h, label in entries if label == "no estimate")]:  # no estimate: hatched
        patch.set(facecolor="white", edgecolor=MISSING, hatch="////", linewidth=0)
    for text in fig.findobj(Text):
        text.set_fontsize(FONT_PT)
    for text in fig.axes[0].texts:  # the "0" of an arm at a bound, in its cell's corner
        text.set_fontsize(BOUND_PT)
    for line in [*fig.axes[0].lines, *(h for h, _ in entries)]:  # the post hoc dots, legible on the poster
        if line.get_marker() == "o":
            line.set(markersize=DOT_PT, markeredgewidth=1)
    colorbar = fig.axes[-1]
    colorbar.set_ylabel("Glass's Δ\n(SDs of control fish)", fontsize=LABEL_PT)
    fig.set_size_inches(fig.get_size_inches() * CELL_MM / (0.32 * 25.4))  # every position scaled, the fonts kept
    box = colorbar.get_position()
    fig.legend(*zip(*[(h, LEGEND_LABELS.get(label, label)) for h, label in entries]), loc="upper left",
               bbox_to_anchor=(box.x0, box.y0 - 0.03), frameon=False, fontsize=FONT_PT, handlelength=1.2)
    fig.savefig(output, bbox_inches="tight")
    print(f"{len(rows)} lines, {len(kept)} cells: {output}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
