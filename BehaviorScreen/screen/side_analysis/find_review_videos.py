"""
Full paths of the videos of the fish in fish_to_review.csv, found under a data root: the results video
(<experiment>/results/<fish>.mp4, as select_frames finds it) and the labeled video (any <fish>*labeled*.mp4
in the same experiment folder). Names are matched without their seconds ("..._18h19min08sec_fish_3" matches
"..._18h19min07sec_fish_3"). One-off: not part of the repo.

    python find_review_videos.py /media/martin/DATA_18TB/Screen fish_to_review.csv -o fish_to_review_paths.csv
"""
import argparse
import os
import re
from pathlib import Path

import pandas as pd

SECONDS = re.compile(r"min\d{2}sec")


def key(name: str) -> str:
    """A fish's name without its recording's seconds."""
    return SECONDS.sub("min", name)


def experiment_folders(root: Path) -> list[Path]:
    """Folders under root holding a results folder (an experiment's own folders hold no further experiments)."""
    found = []
    for folder, subfolders, _ in os.walk(root):
        if "results" in subfolders:
            found.append(Path(folder))
            subfolders.clear()
    return found


def main(root: Path, review: Path, out: Path) -> None:
    fish = pd.read_csv(review)
    wanted = {key(f): f for f in fish["file"]}
    experiments = experiment_folders(root)
    results = list(p for e in experiments for p in (e / "results").glob("*.mp4"))
    labeled = list(p for e in experiments for p in e.rglob("*labeled*.mp4"))
    print(f"{len(experiments)} experiment folders, {len(results)} results videos, {len(labeled)} labeled videos under {root}")
    found = lambda videos: {wanted[k]: v for v in videos for k in wanted if key(v.stem).startswith(k)}
    fish.insert(fish.columns.get_loc("file") + 1, "results_video", fish["file"].map(found(results)))
    fish.insert(fish.columns.get_loc("results_video") + 1, "labeled_video", fish["file"].map(found(labeled)))
    fish.to_csv(out, index=False)
    missing = fish[fish[["results_video", "labeled_video"]].isna().any(axis=1)]
    print(f"{len(fish) - len(missing)} of {len(fish)} fish with both videos -> {out}")
    if len(missing):
        print("Not found:\n" + missing[["file", "results_video", "labeled_video"]].to_string(index=False))
        print("Example names found: " + ", ".join(p.name for p in (results[:2] + labeled[:2])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="Folder searched for experiments (folders with a results folder).")
    parser.add_argument("review", type=Path, help="fish_to_review.csv")
    parser.add_argument("-o", "--out", type=Path, default=Path("fish_to_review_paths.csv"))
    args = parser.parse_args()
    main(args.root, args.review, args.out)
