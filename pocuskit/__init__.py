"""POCUSKit: 117K-parameter task heads for ultrasound segmentation."""
from pathlib import Path

from .infer import (
                    binarize,
                    letterbox,
                    predict_probs,
                    predict_probs_letterbox,
                    restore,
                    restore_letterbox,
                    upsample_to,
)
from .model import POCUSKit, load_checkpoint, num_params, remap_state_dict
from .tasks import TASKS, StrictCheckError, list_tasks, run_task

__version__ = "0.1.0"
__all__ = [
    "POCUSKit",
    "load_checkpoint",
    "num_params",
    "remap_state_dict",
    "predict_probs",
    "predict_probs_letterbox",
    "letterbox",
    "restore_letterbox",
    "binarize",
    "restore",
    "upsample_to",
    "run_task",
    "list_tasks",
    "TASKS",
    "StrictCheckError",
    "WEIGHTS_DIR",
]

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
