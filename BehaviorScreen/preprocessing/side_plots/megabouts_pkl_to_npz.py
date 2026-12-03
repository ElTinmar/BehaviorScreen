"""
One-off: convert every saved Megabouts result (<recording>.pkl next to its metadata) into the .npz the pipeline now
reads, then delete the .pkl once the .npz loads back identical. Works whatever module the pickle names for
MegaboutResults (BehaviorScreen.megabouts or BehaviorScreen.preprocessing.bouts) and whatever its fields were: the
parts are recognised by their Megabouts class. Everything they hold is kept (see MegaboutResults). The .npz keeps the
.pkl's modification time.

    python megabouts_pkl_to_npz.py <screen root>
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from BehaviorScreen.preprocessing.megabout_results import MegaboutResults, flat


class Saved(tuple):
    """Any old MegaboutResults: its values in their saved order."""

    def __new__(cls, *values: object) -> "Saved":
        return tuple.__new__(cls, values)


class Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> type:
        return Saved if name == "MegaboutResults" else super().find_class(module, name)


def megabouts_pickle(path: Path) -> bool:
    with path.open("rb") as f:
        return b"MegaboutResults" in f.read(4096)


def convert(path: Path) -> Path:
    with path.open("rb") as f:
        saved = Unpickler(f).load()
    by_class = {type(value).__name__: value for value in saved}
    segments = by_class.get("SegmentationResult") or by_class["EthogramFullTracking"].segments
    timestamp = next(v for v in saved if isinstance(v, np.ndarray))
    result = MegaboutResults.from_megabouts(timestamp, by_class["TailBouts"], segments, by_class["TailPreprocessingResult"], by_class["TrajPreprocessingResult"])
    target = path.with_suffix(".npz")
    partial = target.with_name(target.name + ".partial")
    result.save(partial)
    expected, loaded = flat(result), flat(MegaboutResults.load(partial))
    for key, values in expected.items():
        np.testing.assert_array_equal(loaded[key], values)
    os.replace(partial, target)
    stat = path.stat()
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    path.unlink()
    return target


if __name__ == "__main__":
    paths = [p for p in tqdm(sorted(Path(sys.argv[1]).rglob("*.pkl")), desc="Finding Megabouts pickles") if megabouts_pickle(p)]
    failed = []
    for path in tqdm(paths, desc="Converting"):
        try:
            convert(path)
        except Exception as error:  # left as .pkl: listed below
            failed.append(f"{path}: {error!r}")
    print(f"Converted {len(paths) - len(failed)} of {len(paths)}.")
    if failed:
        print("Not converted (kept as .pkl; rerun their bout detection):", *failed, sep="\n")
