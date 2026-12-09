"""YOLOv10x: registers person detector "YOLOv10x" (its module and file: models/shared/pose_checkpoint.py).

Wan's preprocess (preprocess_data.py) and Kijai's node run YOLOv10m; this pack has run YOLOv10x
since its pose nodes were added, and why is not recorded."""
from ..common import registry
from ..shared.pose_checkpoint import YOLOV10X
from .wrapper import Yolo

registry.register("person_detector", "YOLOv10x", Yolo, file=YOLOV10X)
