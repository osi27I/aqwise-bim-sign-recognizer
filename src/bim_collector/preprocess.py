"""Turn raw hand landmarks into features for training and, later, live prediction.

Use the same functions in both places, so the model always sees hands prepared
the same way.
"""

import numpy as np

WRIST, INDEX_BASE, MIDDLE_BASE, PINKY_BASE = 0, 5, 9, 17


def is_left_hand(points):
    """True for each left hand in an array of shape (n, 21, 3).

    Assumes the palm faces the camera and the image is mirrored, as collect.py
    does. Landmarks alone can't tell a left palm from the back of a right hand,
    but both need the same flip, so the features come out right either way.
    """
    index = points[:, INDEX_BASE] - points[:, WRIST]
    pinky = points[:, PINKY_BASE] - points[:, WRIST]
    # The sign says which way round the index and pinky sit about the wrist,
    # so it still works when the hand is tilted.
    return index[:, 0] * pinky[:, 1] - index[:, 1] * pinky[:, 0] < 0


def make_features(rows):
    """Convert raw rows of 63 numbers into features of shape (n, 63).

    1. Measure every point from the wrist, so screen position doesn't matter.
    2. Divide by palm length, so distance from the camera doesn't matter.
    3. Flip left hands, so every sample faces the same way.
    """
    points = np.asarray(rows, dtype=float).reshape(-1, 21, 3)
    left = is_left_hand(points)

    points = points - points[:, [WRIST]]
    palm = np.linalg.norm(points[:, MIDDLE_BASE, :2], axis=1)
    points = points / np.maximum(palm, 1e-6)[:, None, None]
    points[left, :, 0] *= -1

    return points.reshape(-1, 63)
