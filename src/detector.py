import cv2
import numpy as np
from ultralytics import YOLO

# Detection parameters
CONFIDENCE_THRESHOLD = 0.6
MIN_STEM_AREA = 50

# HSV thresholds for green stems
LOWER_GREEN = np.array([30, 50, 0])
UPPER_GREEN = np.array([90, 255, 245])


class TomatoStemDetector:
    """Detect tomatoes using YOLO and identify stems using HSV segmentation."""

    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def detect(self, frame):
        """Run YOLO on a frame."""
        return self.model(frame, conf=CONFIDENCE_THRESHOLD)

    def detect_stems(self, tomato_crop):
        """Detect stem contours inside a cropped tomato image."""

        if tomato_crop.size == 0:
            return []

        hsv = cv2.cvtColor(tomato_crop, cv2.COLOR_BGR2HSV)

        mask = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        return [
            contour
            for contour in contours
            if cv2.contourArea(contour) > MIN_STEM_AREA
        ]
