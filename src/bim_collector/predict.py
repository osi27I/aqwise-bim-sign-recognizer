"""Recognise the letters A, B and L live from the webcam.

Train first, then run from the project root:
    python src/bim_collector/train.py
    python src/bim_collector/predict.py

Press Q to quit.
"""

from pathlib import Path

import cv2
import joblib
import mediapipe as mp

from mediapipe_path import fix_mediapipe_path
from preprocess import make_features

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "bim_model.joblib"

WINDOW_NAME = "BIM predictor - Q to quit"
CAPTURE_WIDTH, CAPTURE_HEIGHT = 640, 480
DISPLAY_WIDTH, DISPLAY_HEIGHT = 1040, 780

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def predict_letter(model, hand_landmarks):
    """Return the most likely letter and its confidence from 0 to 1."""
    row = [value for lm in hand_landmarks.landmark for value in (lm.x, lm.y, lm.z)]
    chances = model.predict_proba(make_features([row]))[0]
    best = chances.argmax()
    return model.classes_[best], chances[best]


def main():
    fix_mediapipe_path()
    if not MODEL_PATH.exists():
        raise SystemExit("No model found. Run src/bim_collector/train.py first.")
    model = joblib.load(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)  # resizable
        cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)
        with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Could not read a frame from the webcam.")
                    break

                frame = cv2.flip(frame, 1)
                results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                #mediaPipe is done, so enlarge the picture for display only
                frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

                text, color = "No hand", (0, 0, 255)
                if results.multi_hand_landmarks:
                    hand = results.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    letter, confidence = predict_letter(model, hand)
                    text, color = f"{letter}  {confidence:.0%}", (0, 255, 0)

                scale = frame.shape[0] / 480
                cv2.putText(frame, text, (round(10 * scale), round(60 * scale)),
                            cv2.FONT_HERSHEY_SIMPLEX, 2 * scale, color,
                            max(1, round(4 * scale)))
                cv2.imshow(WINDOW_NAME, frame)

                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
