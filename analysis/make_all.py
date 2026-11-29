"""
Build every figure and table from whatever results exist so far.
    python analysis/make_all.py
Safe to run at any time: experiments without results are skipped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import (make_ablation, plot_b0, plot_e1, plot_e2, plot_e3, plot_e4,  # noqa: E402
                      plot_e5, plot_e6, plot_e6b, plot_precision_gain, plot_e1_energy)

for name, mod in [("B0 baseline", plot_b0), ("E1", plot_e1), ("E1 FP8 vs BF16", plot_precision_gain), ("E1 energy", plot_e1_energy), ("E2", plot_e2), ("E3", plot_e3), ("E4", plot_e4),
                  ("E5", plot_e5), ("E6b", plot_e6b), ("E6", plot_e6), ("Ablation + hypotheses", make_ablation)]:
    print(f"== {name} ==")
    try:
        mod.main()
    except FileNotFoundError as e:
        print(f"  skipped: {e}")
