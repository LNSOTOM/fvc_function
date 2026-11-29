"""Compatibility imports for site-specific training."""

from pathlib import Path
import sys

repo_root = str(Path(__file__).resolve().parents[3])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from hyperFVC.segmentation.losses import (
    _zero_loss_like,
    DiceLoss,
    FocalLoss,
    CombinedDiceFocalLoss,
    IoULoss,
    WeightedCrossEntropyLoss,
    calculate_class_weights,
    save_class_weights_to_file,
    SenescenceAwareLoss,
)
