"""Collect hand-landmark samples from the webcam.

Run from the project root:
    python src/bim_collector/collect.py

Keys:
    A, B, L  save the current hand's 21 landmarks to data/raw/<letter>/samples.csv
    Q        quit
"""

import csv
from pathlib import Path

import cv2
import mediapipe as mp

from mediapipe_path import fix_mediapipe_path

LETTERS = ["A", "B", "L"]

WINDOW_NAME = "BIM collector"

CAPTURE_WIDTH, CAPTURE_HEIGHT = 640, 480
#only the picture shown on screen is enlarged
DISPLAY_WIDTH, DISPLAY_HEIGHT = 1040, 780


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

HEADER = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def csv_path(letter):
    return RAW_DIR / letter / "samples.csv"


def count_rows(letter):
    """How many samples are already saved for this letter (not counting the header)."""
    path = csv_path(letter)
    if not path.exists():
        return 0
    with path.open(newline="") as f:
        return max(sum(1 for _ in f) - 1, 0)


def save_sample(letter, hand_landmarks):
    """Append one row of 63 numbers to the letter's CSV, writing the header first if new."""
    path = csv_path(letter)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()

    row = []
    for lm in hand_landmarks.landmark:
        row.extend([lm.x, lm.y, lm.z])

    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(HEADER)
        writer.writerow(row)


def draw_counts(frame, counts, hand_found, message):
    """Draw the per-letter counts and a status line on the frame."""
    #sizes below suit a 480-pixel-high image; scale them to the real height
    scale = frame.shape[0] / 480
    thick = max(1, round(2 * scale))
    x, line = round(10 * scale), round(30 * scale)

    y = line
    for letter in LETTERS:
        cv2.putText(frame, f"{letter}: {counts[letter]}", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (0, 255, 0), thick)
        y += line

    status = "Hand: yes" if hand_found else "Hand: no"
    color = (0, 255, 0) if hand_found else (0, 0, 255)
    cv2.putText(frame, status, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, color, thick)

    if message:
        cv2.putText(frame, message, (x, frame.shape[0] - round(15 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (255, 255, 0), thick)


def main():
    fix_mediapipe_path()
    counts = {letter: count_rows(letter) for letter in LETTERS}
    message = "Press A, B or L to save, Q to quit"

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)  # resizable
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    with mp_hands.Hands(
        static_image_mode=False,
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

            #mediaPipe wants RGB; OpenCV gives BGR
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

            hand = None
            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

            draw_counts(frame, counts, hand is not None, message)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 255:  # no key pressed
                continue
            char = chr(key).upper()

            if char == "Q":
                break
            if char in LETTERS:
                if hand is None:
                    message = f"No hand found - {char} not saved"
                else:
                    save_sample(char, hand)
                    counts[char] += 1
                    message = f"Saved {char} (#{counts[char]})"

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
