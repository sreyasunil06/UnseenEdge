import cv2
import numpy as np
from typing import Dict, List
from ultralytics import YOLO

COCO_TO_LABEL = {
    0: "person",
    2: "car",
    5: "bus",
    7: "truck",
}
