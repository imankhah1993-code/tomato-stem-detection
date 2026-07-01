import cv2


def draw_stems(frame, contours, offset_x, offset_y):
    """Draw detected stem bounding boxes."""

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            frame,
            (offset_x + x, offset_y + y),
            (offset_x + x + w, offset_y + y + h),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            "Stem",
            (offset_x + x, offset_y + y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )
