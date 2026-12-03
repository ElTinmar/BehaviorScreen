"""
Temporary: prey_sequence with the megabouts pickles saved under the old module name readable, until they are converted.

    python prey_sequence_tmp.py <screen root> <bouts.csv> <saccades.csv>
"""
import runpy
import sys

from BehaviorScreen.preprocessing import bouts

sys.modules["BehaviorScreen.megabouts"] = bouts
runpy.run_module("BehaviorScreen.preprocessing.side_plots.prey_sequence", run_name="__main__")
