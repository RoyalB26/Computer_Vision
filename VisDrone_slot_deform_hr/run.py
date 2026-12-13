"""Training launcher for VisDrone_slot_deform_hr (Proposed / Baseline / SAHI).

Examples:
  python VisDrone_slot_deform_hr/run.py --config VisDrone_slot_deform_hr/config_proposed.yaml
  python VisDrone_slot_deform_hr/run.py --config VisDrone_slot_deform_hr/config_baseline.yaml
  python VisDrone_slot_deform_hr/run.py --config VisDrone_slot_deform_hr/config_sahi.yaml
"""
import os
import sys

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import VisDrone_slot_deform_hr.model           # noqa: F401
import VisDrone_slot_deform_hr.competitors     # noqa: F401
import VisDrone_slot_deform_hr.evaluator       # noqa: F401
import VisDrone_slot_deform_hr.dataset_kaggle  # noqa: F401
import VisDrone_deformable_slot.dataset        # noqa: F401
import VisDrone_yolov11.loss              # noqa: F401
import VisDrone_yolov11.metrics           # noqa: F401

from BaseModel.scripts.train import main as train_main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        default_cfg = os.path.join(os.path.dirname(__file__), "config_proposed.yaml")
        sys.argv.extend(["--config", default_cfg])
    train_main()
