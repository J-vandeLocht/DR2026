"""Pre-processing experiments for the Paxos2025 pipeline (seg + cls).

Mirrors cropping/ + informative_frames/ (same split CSVs, same anti-leakage
val-fold protocol, same albumentations transforms and smp models as the old
defaults) with a small configurable experiment grid for cost/performance
trade-offs, plus the lens-swap augmentation (special mode, the default).

The two callable entry points are run_seg_grid.py and run_cls_grid.py; every
other module only assists them. Nothing outside this package is modified.
"""

from .configs import PreprocConfig, SEG_GRID, CLS_GRID

__all__ = ["PreprocConfig", "SEG_GRID", "CLS_GRID"]
