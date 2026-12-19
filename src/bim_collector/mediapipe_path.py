"""Let MediaPipe load its model files from a folder path with non-English letters.

MediaPipe 0.10.21 on Windows can't open files whose path has, for example, Arabic
letters. Windows usually keeps a second, short name for each folder that uses
only plain characters (like FOLDER~1), so we give MediaPipe that one instead.
"""

import ctypes
import sys

from mediapipe.python import solution_base


def fix_mediapipe_path():
    """Call once before creating mp.solutions.hands.Hands."""
    path = solution_base.__file__
    if sys.platform != "win32" or path.isascii():
        return

    buffer = ctypes.create_unicode_buffer(32768)
    ctypes.windll.kernel32.GetShortPathNameW(path, buffer, len(buffer))
    if not buffer.value or not buffer.value.isascii():
        raise SystemExit(
            "MediaPipe can't load from this folder because its path has "
            f"non-English letters:\n  {path}\n"
            "Create the Python environment in a folder with only English letters."
        )
    # MediaPipe works out where its model files are from this value.
    solution_base.__file__ = buffer.value
