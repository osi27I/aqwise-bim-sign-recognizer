"""Compare classifiers on data/raw and save the best one to models/bim_model.joblib.

Run from the project root:
    python src/bim_collector/train.py

The CSV files are only read. Left hands are flipped in memory by make_features.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import PredefinedSplit, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocess import is_left_hand, make_features

LETTERS = ["A", "B", "L"]
FOLDS = 5
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_PATH = PROJECT_ROOT / "models" / "bim_model.joblib"


def load_data():
    """Return raw rows, their letters, and a time-block number for each row."""
    rows, labels, blocks = [], [], []
    for letter in LETTERS:
        path = RAW_DIR / letter / "samples.csv"
        data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        rows.append(data)
        labels += [letter] * len(data)
        #split each letter into consecutive chunks. Neighbouring samples are
        # nearly identical, so keeping them together makes a fairer test
        blocks += [i * FOLDS // len(data) for i in range(len(data))]
    return np.vstack(rows), np.array(labels), np.array(blocks)


def main():
    rows, labels, blocks = load_data()
    left = is_left_hand(rows.reshape(-1, 21, 3))
    for letter in LETTERS:
        mask = labels == letter
        print(f"{letter}: {mask.sum()} samples, {left[mask].sum()} left hands flipped")

    features = make_features(rows)
    models = {
        "Random forest": RandomForestClassifier(200, random_state=0),
        "3-nearest": KNeighborsClassifier(3),
        "SVM": CalibratedClassifierCV(
            make_pipeline(StandardScaler(), SVC(C=10)), ensemble=False
        ),
    }
    tests = {
        "Time blocks (harder)": PredefinedSplit(blocks),
        "Shuffled": StratifiedKFold(FOLDS, shuffle=True, random_state=0),
    }
    scores = {name: [] for name in models}
    for test_name, split in tests.items():
        print(f"\n{test_name}")
        for model_name, model in models.items():
            predicted = cross_val_predict(model, features, labels, cv=split)
            correct = (predicted == labels).sum()
            scores[model_name].append(correct)
            print(f"  {model_name}: {correct}/{len(labels)} = {correct / len(labels):.1%}")
            if correct < len(labels):
                print(f"    rows = true {LETTERS}, columns = predicted")
                print(f"    {confusion_matrix(labels, predicted, labels=LETTERS).tolist()}")

    best = max(models, key=lambda name: scores[name])
    model = models[best].fit(features, labels)  # final fit uses every sample
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved {best} to {MODEL_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
