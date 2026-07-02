import cv2

from src.detector import TomatoStemDetector
from src.vision import draw_stems

MODEL_PATH = "models/best.pt"


def process_frame(detector, frame):
    """
    Detect tomatoes and stems in a frame.

    Returns:
        Annotated frame.
    """

    results = detector.detect(frame)

    annotated_frame = results[0].plot()

    for box in results[0].boxes.xyxy:

        left, top, right, bottom = map(int, box)

        tomato_crop = frame[top:bottom, left:right]

        contours = detector.detect_stems(tomato_crop)

        draw_stems(
            annotated_frame,
            contours,
            left,
            top,
        )

    return annotated_frame


def main():

    detector = TomatoStemDetector(MODEL_PATH)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    print("Press 'q' to quit.")

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame.")
            break

        output = process_frame(detector, frame)

        cv2.imshow("Tomato + Stem Detection", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
